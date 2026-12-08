"""device='cuda' for retrieve_phase, fbp and harvest_material_table.

The CUDA tests compare against the CPU path on small synthetic inputs and are skipped without CuPy and a
CUDA device. The device-validation and pass-through tests need neither."""
import numpy as np
import pytest
from scipy import ndimage

import mctutil.phase.phase_tomo as pt

E = 20.0
PIX = 1e-6
ZS = [0.02, 0.05, 0.1]


@pytest.fixture(scope="module")
def cuda():
	cupy = pytest.importorskip("cupy")
	try:
		if cupy.cuda.runtime.getDeviceCount() < 1:
			pytest.skip("no CUDA device")
	except cupy.cuda.runtime.CUDARuntimeError:
		pytest.skip("no CUDA device")
	return cupy


def _intensities(shape, seed=0):
	rng = np.random.default_rng(seed)
	field = ndimage.gaussian_filter(rng.standard_normal(shape), (0,) * (len(shape) - 2) + (2, 3))
	return np.exp(-0.05 * field)


def _rel(a, b):
	return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_unknown_device_is_rejected():
	with pytest.raises(ValueError, match="device"):
		pt.retrieve_phase(np.ones((8, 16), np.float32), E, PIX, 0.01, method="single", slope=1e-9, device="gpu")
	with pytest.raises(ValueError, match="device"):
		pt.fbp(np.zeros((4, 8)), np.arange(4) * 45.0, PIX, device="gpu")
	with pytest.raises(ValueError, match="device"):
		pt.harvest_material_table(np.ones((2, 4, 8, 16)), E, PIX, ZS[:2], np.arange(4) * 45.0, 1,
									slope=1e-9, device="gpu")


def test_harvest_passes_device_to_retrieval_and_fbp(monkeypatch):
	seen = []
	real_retrieve, real_fbp = pt.retrieve_phase, pt.fbp

	def retrieve(*args, device="cpu", **kwargs):
		seen.append(("retrieve_phase", device))
		return real_retrieve(*args, **kwargs)

	def fbp(sinogram, angles_deg, pixel_m, device="cpu"):
		seen.append(("fbp", device))
		return real_fbp(sinogram, angles_deg, pixel_m)

	def points(*_args, **_kwargs):
		raise RuntimeError("stop after the reconstruction")

	monkeypatch.setattr(pt, "retrieve_phase", retrieve)
	monkeypatch.setattr(pt, "fbp", fbp)
	monkeypatch.setattr(pt, "extract_material_points", points)
	angles = np.arange(6) * 30.0
	with pytest.raises(RuntimeError, match="stop after"):
		pt.harvest_material_table(_intensities((2, 6, 8, 32)), E, PIX, ZS[:2], angles, 1, rows=[3],
									slope=1e-9, device="cuda")
	assert seen == [("retrieve_phase", "cuda"), ("fbp", "cuda"), ("fbp", "cuda")]


@pytest.mark.parametrize("dtype, tol", [(np.float32, 1e-5), (np.float64, 1e-11)])
@pytest.mark.parametrize("method, slope, air_ratio", [
	("ctf", 2e-9, None),            # defect correction and prior blend
	("ctf", None, 0.1),             # prior-free CTF, air offset
	("ctf_homogeneous", 2e-9, None),
])
def test_ctf_retrieval_matches_cpu(cuda, method, slope, air_ratio, dtype, tol):
	P = _intensities((3, 5, 24, 64))
	kw = dict(method=method, slope=slope, air_ratio=air_ratio, reg_phi=(1e-3, 1e-10), reg_B=0.1, chunk=2,
				dtype=dtype)
	cpu = pt.retrieve_phase(P, E, PIX, ZS, **kw)
	gpu = pt.retrieve_phase(P, E, PIX, ZS, device="cuda", **kw)
	for key in ("B", "phi", "mu_proj", "delta_proj"):
		assert isinstance(gpu[key], np.ndarray) and gpu[key].dtype == cpu[key].dtype
		assert gpu[key].shape == cpu[key].shape == (5, 24, 64)
		assert _rel(gpu[key], cpu[key]) < tol, key


@pytest.mark.parametrize("alpha", [0.0, 2e-8])
def test_single_distance_retrieval_matches_cpu(cuda, alpha):
	P = _intensities((5, 24, 64))
	envelope = np.full(P.shape, 3e-4) if alpha else None
	kw = dict(method="single", slope=2e-9, alpha=alpha, envelope=envelope, chunk=2, dtype=np.float64)
	cpu = pt.retrieve_phase(P, E, PIX, 0.05, **kw)
	gpu = pt.retrieve_phase(P, E, PIX, 0.05, device="cuda", **kw)
	for key in ("B", "phi"):
		assert _rel(gpu[key], cpu[key]) < 1e-11, key


def test_fbp_matches_cpu(cuda):
	n = 96
	yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
	image = (xx ** 2 + yy ** 2 < (0.35 * n) ** 2) * 50.0 + ((xx - 12) ** 2 + (yy + 5) ** 2 < 64) * 30.0
	angles = np.arange(60) * 3.0          # includes 0 deg: samples land exactly on the last detector bin
	sino = pt.forward_project(image, angles, PIX)
	cpu = pt.fbp(sino, angles, PIX)
	gpu = pt.fbp(sino, angles, PIX, device="cuda")
	assert gpu.shape == cpu.shape == (n, n) and gpu.dtype == np.float64
	assert np.max(np.abs(gpu - cpu)) < 1e-10 * np.max(np.abs(cpu))


def test_cuda_calls_return_cached_device_memory(cuda):
	pool = cuda.get_default_memory_pool()
	pt.retrieve_phase(_intensities((3, 4, 24, 64)), E, PIX, ZS, method="ctf", slope=2e-9, chunk=2, device="cuda")
	assert pool.total_bytes() == 0
	pt.fbp(np.ones((8, 32)), np.arange(8) * 22.5, PIX, device="cuda")
	assert pool.total_bytes() == 0
