"""Local gzip chunks for ng build. The generated Neuroglancer info owns the pyramid."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import imagecodecs
import numpy as np
from neuroglancer_scripts.accessor import get_accessor_for_url
from neuroglancer_scripts.data_types import get_chunk_dtype_transformer
from neuroglancer_scripts.downscaling import get_downscaler
from neuroglancer_scripts.dyadic_pyramid import compute_dyadic_downscaling
from neuroglancer_scripts.precomputed_io import get_IO_for_existing_dataset
from neuroglancer_scripts.volume_reader import volume_to_precomputed
from skimage import io

from mctutil.ng.resource_planning import system_resources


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
		if len(self.pending) >= self.limit:
			self.pending.popleft().result()
		self.pending.append(self.pool.submit(self.dataset.write_chunk, chunk, scale_key, chunk_coords))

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


def write_pyramid(writer):
	method = "majority" if writer.info["type"] == "segmentation" else "average"
	downscaler = get_downscaler(method, writer.info)
	for index in range(len(writer.info["scales"]) - 1):
		compute_dyadic_downscaling(writer.info, index, downscaler, writer.dataset, writer)
		writer.finish()


def write_scales(location, paths, workers):
	dataset = get_IO_for_existing_dataset(_GzipChunks(location))
	_, cpu_count = system_resources()
	workers = min(workers, cpu_count)
	with ThreadPoolExecutor(max_workers=workers) as pool:
		writer = _ChunkWriter(dataset, pool, workers)
		write_full_resolution(writer, paths)
		write_pyramid(writer)
