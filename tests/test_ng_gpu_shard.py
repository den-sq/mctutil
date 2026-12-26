from __future__ import annotations

import ctypes as ct
import gzip
from types import SimpleNamespace

import numpy as np
import pytest

from mctutil.ng import gpu_shard
from mctutil.ng.image_shard import execute_shard_task
from mctutil.ng.resource_planning import GIB, plan_resources
from mctutil.ng.shard import shard_configuration


def plan(gpu):
	return plan_resources(
		{"data_type": "uint16", "scales": [{"size": [2560, 2560, 2160]}]},
		(0,), 8, memory_capacity=64 * GIB, cpu_limit=8, gpu_sharding=gpu,
	)


def test_gpu_worker_limit_preserves_cpu_stages_and_resume():
	cpu, gpu = plan(False), plan(True)
	assert (cpu.shard_workers, gpu.shard_workers) == (8, 1)
	assert cpu.downsample_workers == gpu.downsample_workers == 8
	assert shard_configuration("src", "dst", cpu, "raw") == shard_configuration("src", "dst", gpu, "raw")


def test_missing_runtime_warns_only_on_explicit_request(monkeypatch):
	def missing():
		raise OSError("no GPU runtime")

	messages = []
	monkeypatch.setattr(gpu_shard, "_library", missing)
	monkeypatch.setattr(gpu_shard.log, "write", lambda _, msg, **kwargs: messages.append(msg))
	with gpu_shard.shard_executor(plan(False)) as execute:
		assert execute is execute_shard_task
	assert not messages
	with gpu_shard.shard_executor(plan(True)) as execute:
		assert execute is execute_shard_task
	assert len(messages) == 1 and "no GPU runtime" in messages[0]


def test_stage_releases_encoder_on_error_and_skips_unsupported_inputs(monkeypatch):
	closed = []
	library = SimpleNamespace(mct_gzip_create=lambda: 123, mct_gzip_destroy=closed.append)
	monkeypatch.setattr(gpu_shard, "_library", lambda: library)
	with pytest.raises(RuntimeError, match="compression failed"):
		with gpu_shard.shard_executor(plan(True)) as execute:
			encoder = execute.keywords["encoder"]
			for pixels in (np.zeros((3, 4, 5, 1), dtype="u2"), np.zeros((3, 4, 5, 1), dtype="u1", order="F")):
				assert encoder.encode(None, pixels, None, 0, None) is None
			assert sum(encoder.fallbacks.values()) == 2
			assert encoder.handle is None
			image = SimpleNamespace(
				delete_black_uploads=False,
				morton_codes=lambda *a, **kw: ([[0, 0, 0]], [0]),
				meta=SimpleNamespace(chunk_size=lambda mip: (3, 4, 5)),
			)

			def fail(*args):
				args[-2].value = b"compression failed"
				return 2

			library.mct_gzip_encode = fail
			encoder.encode(image, np.zeros((3, 4, 5, 1), dtype="u2", order="F"), None, 0, None)
	assert closed == [123]


def test_nvcomp_roundtrip_and_pinned_output_reuse(tmp_path):
	"""Run on a GPU host with the optional library on the loader path."""
	CloudVolume = pytest.importorskip("cloudvolume").CloudVolume
	try:
		ct.CDLL("libmctutil_ng_gpu.so")
	except OSError as exc:
		pytest.skip(str(exc))
	info = CloudVolume.create_new_info(
		num_channels=1, layer_type="image", data_type="uint16", encoding="raw",
		resolution=[1, 1, 1], voxel_offset=[7, 8, 9], chunk_size=[16, 16, 16], volume_size=[29, 25, 22],
	)
	info["scales"][0]["sharding"] = {
		"@type": "neuroglancer_uint64_sharded_v1", "hash": "identity",
		"preshift_bits": 3, "minishard_bits": 0, "shard_bits": 0,
		"data_encoding": "gzip", "minishard_index_encoding": "gzip",
	}
	vol = CloudVolume(tmp_path.as_uri(), info=info)
	spec = vol.image.shard_spec(0)
	encoder = gpu_shard.GpuEncoder()
	try:
		addresses = []
		for seed in (1, 2):
			pixels = np.asfortranarray(np.random.default_rng(seed).integers(65536, size=(29, 25, 22, 1), dtype="u2"))
			chunks = vol.image.make_shard_chunks(pixels, vol.bounds, 0)
			payloads = encoder.encode(vol.image, pixels, vol.bounds, 0, spec)
			assert payloads is not None, encoder.fallbacks
			assert {key: gzip.decompress(value) for key, value in payloads.items()} == chunks
			view = next(iter(payloads.values()))
			assert view.readonly
			addresses.append(ct.addressof(view.obj))
			del view, payloads
		assert addresses[0] == addresses[1]
	finally:
		encoder.close()
