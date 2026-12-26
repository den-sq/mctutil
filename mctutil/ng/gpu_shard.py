"""Stage-scoped bindings to the optional nvCOMP image chunk encoder."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from functools import partial

import click
import numpy as np

from mctutil.ng.image_shard import execute_shard_task
from mctutil.ng.resource_planning import GIB
from mctutil.shared.log import log, LOG


_LIMIT = 2 * GIB
gpu_sharding_option = click.option(
	"--gpu-sharding",
	is_flag=True,
	help="Use one shard worker and optional CUDA gzip for local uint16 images. Falls back to CPU.",
)


def _library():
	lib = ct.CDLL("libmctutil_ng_gpu.so")
	ptr, size = ct.c_void_p, ct.c_size_t
	lib.mct_gzip_create.argtypes = []
	lib.mct_gzip_create.restype = ptr
	lib.mct_gzip_destroy.argtypes = [ptr]
	lib.mct_gzip_destroy.restype = None
	lib.mct_gzip_encode.argtypes = [
		ptr, ptr, size, size, size, ptr, size, size,
		ptr, ct.POINTER(ptr), ct.c_char_p, size,
	]
	lib.mct_gzip_encode.restype = ct.c_int
	return lib


class GpuEncoder:
	"""Own one CUDA stream and its borrowed output until the queue drains."""

	def __init__(self):
		self.library = _library()
		self.handle = None
		self.fallbacks = Counter()
		self.encoded = 0

	def close(self):
		if self.handle:
			self.library.mct_gzip_destroy(self.handle)
			self.handle = None

	def skip(self, reason):
		self.fallbacks[reason] += 1
		return None

	def encode(self, image, pixels, bounds, mip, spec):
		"""Return read-only views for immediate assembly, or None for CPU."""
		if pixels.dtype != np.dtype("<u2") or pixels.shape[3:] != (1,) or not pixels.flags.f_contiguous:
			return self.skip("expected an X-contiguous single-channel uint16 image")
		if pixels.nbytes > _LIMIT:
			return self.skip("input exceeds 2 GiB")
		if image.delete_black_uploads:
			return self.skip("background filtering enabled")

		if not self.handle:
			self.handle = self.library.mct_gzip_create()
			if not self.handle:
				return self.skip("cannot allocate nvCOMP encoder")
		points, codes = image.morton_codes(bounds, mip=mip, spec=spec)
		chunk = image.meta.chunk_size(mip)
		# Grid points are relative to the scale, including for nonzero voxel offsets.
		starts = (np.asarray(points, dtype=np.int64) - points[0]) * chunk
		sizes = np.minimum(chunk, np.asarray(pixels.shape[:3]) - starts)
		layout = np.ascontiguousarray(np.column_stack((starts, sizes)), dtype=np.int32)
		lengths = np.empty(len(codes), dtype=np.uintp)
		host = ct.c_void_p()
		error = ct.create_string_buffer(512)
		status = self.library.mct_gzip_encode(
			self.handle, pixels.ctypes.data, *pixels.shape[:3], layout.ctypes.data,
			len(codes), _LIMIT, lengths.ctypes.data, ct.byref(host), error, len(error),
		)
		if status == 1:
			# Free any partial allocation before retrying on CPU. A later
			# smaller shard can initialize a fresh encoder.
			self.close()
			return self.skip(error.value.decode())
		if status:
			raise RuntimeError(error.value.decode())

		self.encoded += 1
		buffer = (ct.c_ubyte * int(lengths.sum())).from_address(host.value)
		view = memoryview(buffer).cast("B").toreadonly()
		payloads = {}
		start = 0
		for code, length in zip(codes, lengths):
			end = start + int(length)
			payloads[code] = view[start:end]
			start = end
		return payloads


@contextmanager
def shard_executor(resources):
	"""Keep device state out of the durable queue and spawned CPU workers."""
	if not resources.gpu_sharding:
		yield execute_shard_task
		return
	try:
		encoder = GpuEncoder()
	except (OSError, AttributeError) as exc:
		log.write("Shard", f"GPU encoder unavailable ({exc}). Using CPU.", log_level=LOG.WARN)
		yield execute_shard_task
		return
	try:
		yield partial(execute_shard_task, encoder=encoder)
	finally:
		encoder.close()
		# The queue captures worker stdout and stderr. Report outside that scope.
		log.write("Shard", f"GPU encoded {encoder.encoded} shard(s).", log_level=LOG.STATUS)
		for reason, count in encoder.fallbacks.items():
			log.write("Shard", f"Used CPU for {count} shard(s) because {reason}.", log_level=LOG.WARN)
