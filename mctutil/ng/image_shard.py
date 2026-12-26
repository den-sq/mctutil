"""Single-pass assembly for local raw image rechunking."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from mctutil.shared.cloudpaths import local_layer_path


def assemble_shard(spec, payloads) -> bytes:
	"""Join encoded chunks and both uint64_sharded_v1 indexes exactly once.

	CloudVolume has no separate index builder. Its synthesize_shard also
	compresses the input and materializes each minishard before joining.
	Here the caller supplies final payloads, including any data compression.
	"""
	from cloudvolume import compression

	groups = defaultdict(list)
	for label in payloads:
		groups[spec.compute_shard_location(label).minishard_number].append(int(label))

	parts = []
	indexes = {}
	offset = 0
	for number, labels in groups.items():
		labels.sort()
		index = np.zeros((3, len(labels)), dtype="<u8")
		# The first offset is absolute within the body. Subsequent chunks
		# immediately follow the preceding chunk, so all later deltas are 0.
		index[1, 0] = offset
		previous = 0
		for column, label in enumerate(labels):
			part = payloads[label]
			index[0, column] = label - previous
			index[2, column] = len(part)
			previous = label
			parts.append(part)
			offset += len(part)
		data = index.tobytes()
		if spec.minishard_index_encoding != "raw":
			data = compression.compress(data, method=spec.minishard_index_encoding)
		indexes[number] = data

	fixed = np.zeros(spec.index_length() // 8, dtype="<u8").reshape(-1, 2)
	for number, data in indexes.items():
		fixed[number] = offset, offset + len(data)
		offset += len(data)
	return b"".join((fixed.tobytes(), *parts, *indexes.values()))


def _cpu_payloads(image, pixels, bounds, mip, spec):
	from cloudvolume import compression

	payloads = image.make_shard_chunks(pixels, bounds, mip=mip, spec=spec)
	for label, chunk in payloads.items():
		payloads[label] = compression.compress(chunk, method=spec.data_encoding)
	return payloads


def _local_transfer(task):
	"""Recognize only the untransformed tasks issued by ng shard."""
	from igneous.tasks.image.image import ImageShardTransferTask
	from taskqueue.queueablefns import FunctionTask

	if not isinstance(task, FunctionTask):
		return None
	call = task.tofunc()
	if call.func is not ImageShardTransferTask or len(call.args) != 2:
		return None
	if any(local_layer_path(path) is None for path in call.args):
		return None
	options = call.keywords
	if options.keys() - {
		"shape", "offset", "mip", "fill_missing", "translate", "agglomerate",
		"timestamp", "stop_layer", "use_https_for_source",
	}:
		return None
	if any(options.get("translate", ())) or options.get("agglomerate") or options.get("use_https_for_source"):
		return None
	if options.get("timestamp") is not None or options.get("stop_layer") is not None:
		return None
	return call


def execute_shard_task(task, *, encoder=None):
	"""Use the queued Igneous plan, leaving other transfer modes to Igneous."""
	from cloudfiles import CloudFile
	from cloudvolume import CloudVolume
	from cloudvolume.lib import Bbox, Vec

	def original_transfer():
		if encoder is not None:
			encoder.skip("the transfer does not require local raw image rechunking")
		return task.execute()

	call = _local_transfer(task)
	if call is None:
		return original_transfer()
	src_path, dst_path = call.args
	options = call.keywords
	mip = options.get("mip", 0)
	fill = options.get("fill_missing", False)
	dst = CloudVolume(dst_path, mip=mip, fill_missing=fill, compress=None)
	if dst.layer_type != "image" or dst.encoding != "raw" or not dst.image.is_sharded(mip):
		return original_transfer()
	reader = dst.image.shard_reader(mip)
	spec = reader.spec
	if spec.data_encoding != "gzip":
		return original_transfer()
	src = CloudVolume(src_path, mip=mip, fill_missing=fill, bounded=False)
	if np.array_equal(src.chunk_size, dst.chunk_size) or src.bounds != dst.bounds:
		return original_transfer()

	start = Vec(*options["offset"])
	bounds = Bbox.clamp(Bbox(start, start + Vec(*options["shape"])), dst.bounds)
	pixels = src.download(bounds)
	payloads = encoder.encode(dst.image, pixels, bounds, mip, spec) if encoder is not None else None
	if payloads is None:
		payloads = _cpu_payloads(dst.image, pixels, bounds, mip, spec)
	del pixels
	filename = reader.get_filename(next(iter(payloads)))
	shard = assemble_shard(spec, payloads)
	del payloads
	CloudFile(dst.meta.join(dst.cloudpath, dst.meta.key(mip), filename)).put(shard)
