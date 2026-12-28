"""Array backends for phase_tomo's projection-sized work: NumPy/SciPy on the CPU, CuPy on a CUDA device.

Only the per-chunk FFT work of ``retrieve_phase`` and the backprojection loop of ``fbp`` run on the device.
Filters, padding plans and frequency grids are still built on the host with NumPy/SciPy, so both devices
use identical padded sizes and filter values; inputs and results stay NumPy arrays on the host.

CuPy is imported only when ``device="cuda"`` is requested. It is not part of the pip extras because the wheel
must match the installed CUDA driver (``cupy-cuda12x`` or ``cupy-cuda13x``); see DEPENDENCIES.md.
"""
from __future__ import annotations

import functools
import inspect
import types

import numpy as np
from scipy import fft as sfft

DEVICES = ("cpu", "cuda")


def _check(device):
	if device not in DEVICES:
		raise ValueError(f"device must be one of {DEVICES}, got {device!r}")


def _cupy():
	try:
		import cupy
		import cupyx.scipy.fft as cfft
	except ImportError as error:
		raise ImportError(
			"device='cuda' needs CuPy built for the local CUDA driver (the cupy-cuda12x or "
			"cupy-cuda13x wheel); see DEPENDENCIES.md") from error
	return cupy, cfft


def backend(device, workers=-1):
	"""Return (xp, fft, to_device, to_host) for ``device``.

	``fft`` provides rfft2, irfft2, fft2 and ifft2 with SciPy's signatures (CPU calls use ``workers``
	threads). ``to_device`` and ``to_host`` are identities on the CPU, and do not copy arrays already
	in the right place."""
	_check(device)
	if device == "cpu":
		fft = types.SimpleNamespace(**{name: functools.partial(getattr(sfft, name), workers=workers)
										for name in ("rfft2", "irfft2", "fft2", "ifft2")})
		return np, fft, np.asarray, np.asarray
	cupy, cfft = _cupy()
	fft = types.SimpleNamespace(**{name: getattr(cfft, name) for name in ("rfft2", "irfft2", "fft2", "ifft2")})
	return cupy, fft, cupy.asarray, cupy.asnumpy


def release(device):
	"""Return CuPy's cached device blocks to the driver after a call.

	The default memory pool otherwise keeps a call's peak allocation for the life of the process. Under
	WSL2 that held memory counts against the device, and allocations past it spill into system memory
	(slowly) rather than failing."""
	if device == "cuda":
		cupy, _ = _cupy()
		cupy.get_default_memory_pool().free_all_blocks()
		cupy.get_default_pinned_memory_pool().free_all_blocks()


def releasing(fn):
	"""Decorate a function with a ``device`` parameter: release CuPy's cached blocks after it returns.

	Releasing inside the function would miss the device arrays its locals still hold; after return they
	are back in the pool and can be freed."""
	signature = inspect.signature(fn)

	@functools.wraps(fn)
	def wrapper(*args, **kwargs):
		device = signature.bind_partial(*args, **kwargs).arguments.get("device", "cpu")
		try:
			return fn(*args, **kwargs)
		finally:
			release(device)
	return wrapper


_BACKPROJECT_SOURCE = r"""
extern "C" __global__ void backproject(const double* q, const double* cos_t, const double* sin_t,
										const int n_ang, const int nx, double* rec)
{
	// One output pixel per thread; sums np.interp(u, xs, q[a], left=0, right=0) over angles a, with
	// u = x cos + y sin on the fbp() grid xs = (k - nx/2 + 0.5) * pixel, in pixel units.
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	const int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i >= nx || j >= nx) return;
	const double half = nx / 2.0 - 0.5;
	const double x = j - half, y = i - half;
	double acc = 0.0;
	for (int a = 0; a < n_ang; ++a) {
		const double t = x * cos_t[a] + y * sin_t[a] + half;      // fractional index into xs
		if (t < 0.0 || t > nx - 1) continue;                     // left=0, right=0
		int k = (int)floor(t);
		if (k > nx - 2) k = nx - 2;                              // t == nx-1 exactly: weight 1 on the last bin
		const double w = t - k;
		const double* row = q + (size_t)a * nx;
		acc += row[k] + w * (row[k + 1] - row[k]);
	}
	rec[(size_t)i * nx + j] = acc;
}
"""


@functools.cache
def _backproject_kernel():
	cupy, _ = _cupy()
	return cupy.RawKernel(_BACKPROJECT_SOURCE, "backproject")


def backproject_cuda(q, angles_deg):
	"""Unweighted pixel-driven backprojection of filtered rows ``q`` (n_ang, nx) onto the fbp() grid.

	Float64 throughout, matching the CPU loop to rounding. Returns a host (nx, nx) float64 array."""
	cupy, _ = _cupy()
	q = np.ascontiguousarray(q, np.float64)
	n_ang, nx = q.shape
	if nx < 2:
		raise ValueError("backproject_cuda needs at least 2 detector columns")
	th = np.deg2rad(np.asarray(angles_deg, float))
	rec = cupy.empty((nx, nx), cupy.float64)
	block = (16, 16)
	grid = ((nx + block[0] - 1) // block[0], (nx + block[1] - 1) // block[1])
	_backproject_kernel()(grid, block, (cupy.asarray(q), cupy.asarray(np.cos(th)), cupy.asarray(np.sin(th)),
										np.int32(n_ang), np.int32(nx), rec))
	out = cupy.asnumpy(rec)
	del rec
	release("cuda")
	return out
