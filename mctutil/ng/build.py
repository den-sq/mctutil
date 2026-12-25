"""Local gzip chunks for ng build. The generated Neuroglancer info owns the pyramid."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise, product
from math import prod

import imagecodecs
import numpy as np
from neuroglancer_scripts.accessor import get_accessor_for_url
from neuroglancer_scripts.data_types import get_chunk_dtype_transformer
from neuroglancer_scripts.downscaling import get_downscaler
from neuroglancer_scripts.precomputed_io import get_IO_for_existing_dataset
from neuroglancer_scripts.volume_reader import volume_to_precomputed
from skimage import io

from mctutil.ng.resource_planning import system_resources
from mctutil.shared.log import log


class _GzipChunks:
	"""Adapt FileAccessor's flat file layout to single-member, whole-chunk gzip."""

	def __init__(self, location):
		self.files = get_accessor_for_url(location, {"flat": True, "gzip": False})

	def fetch_file(self, name):
		return self.files.fetch_file(name)

	def _name(self, key, coords):
		path = self.files._chunk_path(key, coords).relative_to(self.files.base_path)
		return path.with_name(path.name + ".gz")

	def store_chunk(self, buf, key, chunk_coords, mime_type, overwrite=True):
		self.files.store_file(
			self._name(key, chunk_coords), imagecodecs.gzip_encode(buf, level=6),
			mime_type=mime_type, overwrite=overwrite,
		)

	def fetch_chunk(self, key, chunk_coords):
		return imagecodecs.gzip_decode(self.files.fetch_file(self._name(key, chunk_coords)))


class _TiffVolume:
	"""Expose XYZ(C) slices to volume_to_precomputed, which visits one Z slab at a time."""

	def __init__(self, paths, info):
		self.paths = paths
		self.shape = (*info["scales"][0]["size"], info["num_channels"])
		self._z = None
		self._slab = None

	def __getitem__(self, index):
		x, y, z, channels = index
		if z != self._z:
			# Drop the previous slab before collecting the next one.
			self._slab = None
			stack = io.concatenate_images(io.imread(str(path)) for path in self.paths[z])
			if stack.ndim == 3:
				stack = stack[..., None]
			self._slab = stack.swapaxes(0, 2)
			if self._slab.shape != (*self.shape[:2], z.stop - z.start, self.shape[3]):
				raise ValueError(f"TIFF dimensions or channel count disagree with info: {stack.shape}")
			self._z = z
		return self._slab[x, y, :, channels]


class _ChunkWriter:
	"""Queue independent chunks and observe all write failures before reading a level."""

	def __init__(self, dataset, pool, workers):
		self.dataset = dataset
		self.pool = pool
		self.limit = 2 * workers
		self.pending = deque()

	@property
	def info(self):
		return self.dataset.info

	def write_chunk(self, chunk, scale_key, chunk_coords):
		# The library passes an owned array per write, never a view into the TIFF slab.
		self.submit(self.dataset.write_chunk, chunk, scale_key, chunk_coords)

	def submit(self, operation, *args):
		if len(self.pending) >= self.limit:
			self.pending.popleft().result()
		self.pending.append(self.pool.submit(operation, *args))

	def finish(self):
		while self.pending:
			self.pending.popleft().result()


def write_full_resolution(writer, paths):
	volume = _TiffVolume(paths, writer.info)
	dtype = np.dtype(writer.info["data_type"]).newbyteorder("<")

	def convert(chunk, preserve_input):
		return get_chunk_dtype_transformer(chunk.dtype, dtype)(chunk, preserve_input=preserve_input)

	volume_to_precomputed(writer, volume, chunk_transformer=convert)
	writer.finish()


def _chunk_axes(scale, region=None):
	"""Partition a chunk-aligned XYZ region, clipping the final chunk at each edge."""
	def intervals(size, step, bounds):
		stop = min(bounds.stop, size)
		return tuple(slice(i, min(i + step, stop)) for i in range(bounds.start, stop, step))

	if region is None:
		region = (slice(0, n) for n in scale["size"])
	return tuple(
		intervals(size, step, bounds)
		for size, step, bounds in zip(scale["size"], scale["chunk_sizes"][0], region)
	)


def _coordinates(box):
	"""Adapt XYZ slices to PrecomputedIO's flat half-open coordinates."""
	return tuple(value for axis in box for value in (axis.start, axis.stop))


def _reduce_chunk(dataset, downscaler, source, target, factors, box):
	# Reduce each source chunk separately, preserving the upstream edge and rounding rules.
	region = tuple(slice(axis.start * f, axis.stop * f) for axis, f in zip(box, factors))
	shape = tuple(axis.stop - axis.start for axis in reversed(box))
	result = np.empty((dataset.info["num_channels"], *shape), dtype=dataset.info["data_type"])
	for part in product(*_chunk_axes(source, region)):
		chunk = dataset.read_chunk(source["key"], _coordinates(part))
		reduced = downscaler.downscale(chunk, factors)
		offset = (src.start // f - dst.start for src, f, dst in zip(part, factors, box))
		x, y, z = (slice(start, start + n) for start, n in zip(offset, reversed(reduced.shape[1:])))
		result[:, z, y, x] = reduced
	dataset.write_chunk(result, target["key"], _coordinates(box))


def write_pyramid(writer):
	method = "majority" if writer.info["type"] == "segmentation" else "average"
	downscaler = get_downscaler(method, writer.info)
	for source, target in pairwise(writer.info["scales"]):
		factors = tuple(1 if a == b else 2 for a, b in zip(source["size"], target["size"]))
		axes = _chunk_axes(target)
		with log.progress(f"Scale {target['key']}", product(*axes), length=prod(map(len, axes))) as chunks:
			for box in chunks:
				writer.submit(_reduce_chunk, writer.dataset, downscaler, source, target, factors, box)
			writer.finish()


def write_scales(location, paths, workers):
	dataset = get_IO_for_existing_dataset(_GzipChunks(location))
	_, cpu_count = system_resources()
	workers = min(workers, cpu_count)
	with ThreadPoolExecutor(max_workers=workers) as pool:
		writer = _ChunkWriter(dataset, pool, workers)
		write_full_resolution(writer, paths)
		write_pyramid(writer)
