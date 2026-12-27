"""Shared stack access, option parsing, tiling, and checkpoint helpers for the denoise commands.

PyTorch is optional and never imported at module level: call ``torch()`` inside a command. Everything
else here is plain NumPy so the planning helpers can be used and tested without it.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
from pathlib import Path
import zipfile

import click
import numpy as np

from mctutil.shared.deps import require
from mctutil.shared.stack_apply import discover_slices


CHECKPOINT_FORMAT = "mctutil.denoise.n2i"
CHECKPOINT_VERSION = 1
FLOAT16_MAX = 65504.0
UINT16_MAX = 65535
_UINT16_CHUNK = 1 << 22


def torch():
	"""Import PyTorch, or explain that the denoise commands need it."""
	try:
		return importlib.import_module("torch")
	except ImportError as exc:
		raise click.ClickException(
			"PyTorch is required for the denoise commands but is not installed in this environment; install the "
			"torch build that matches this machine's CUDA driver (or the CPU build), see "
			"https://pytorch.org/get-started/locally/"
		) from exc
	except OSError as exc:
		raise click.ClickException(
			f"PyTorch is installed but failed to load ({exc}); its build probably does not match this machine's "
			"CUDA libraries or driver, see https://pytorch.org/get-started/locally/"
		) from exc


def tifffile():
	return require(
		"tifffile",
		"denoise",
		purpose="tifffile is required for denoise slice stacks",
		error_type=click.ClickException,
	)


def stack_paths(source) -> tuple[Path, ...]:
	"""Naturally ordered TIFF slices of a directory, reporting invalid stacks through Click."""
	try:
		return discover_slices(Path(source))
	except ValueError as exc:
		raise click.ClickException(str(exc)) from exc


class NumberList(click.ParamType):
	"""Comma-separated numbers, e.g. ``0,100,0,200``; exactly ``count`` of them unless ``count`` is None."""

	def __init__(self, kind, count: int | None = None):
		self.kind = kind
		self.count = count
		self.name = f"{kind.__name__} list"

	def convert(self, value, param, ctx):
		if isinstance(value, tuple):
			return value
		try:
			items = tuple(self.kind(item) for item in str(value).split(","))
		except ValueError:
			self.fail(f"{value!r} is not a comma-separated list of {self.kind.__name__} values", param, ctx)
		if self.count is not None and len(items) != self.count:
			self.fail(f"{value!r} needs exactly {self.count} comma-separated values", param, ctx)
		return items


class SliceSpan(click.ParamType):
	"""``A:B`` positions in the stack listing, B exclusive; either end may be omitted."""

	name = "A:B"

	def convert(self, value, param, ctx):
		if isinstance(value, tuple):
			return value
		parts = str(value).split(":")
		if len(parts) != 2:
			self.fail(f"{value!r} is not of the form A:B", param, ctx)
		try:
			return tuple(int(part) if part.strip() else None for part in parts)
		except ValueError:
			self.fail(f"{value!r} must hold integer slice positions", param, ctx)


def resolve_span(span, count: int) -> tuple[int, int]:
	"""Concrete ``(start, stop)`` of an optional ``A:B`` span over ``count`` slices."""
	start, stop = (None, None) if span is None else span
	start = 0 if start is None else start
	stop = count if stop is None else stop
	if not 0 <= start < stop <= count:
		raise click.BadParameter(f"{start}:{stop} is not a non-empty range within the {count} slices",
									param_hint="--z-range")
	return start, stop


def resolve_box(box, shape) -> tuple[int, int, int, int]:
	"""Concrete ``(y0, y1, x0, x1)`` of an optional crop inside a slice of ``shape``."""
	height, width = shape
	if box is None:
		return 0, height, 0, width
	y0, y1, x0, x1 = box
	if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
		raise click.BadParameter(f"{y0},{y1},{x0},{x1} is not a non-empty box inside the {height} x {width} slices",
									param_hint="--crop")
	return y0, y1, x0, x1


def context_indices(z: int, ctx: int, count: int) -> list[int]:
	"""Slices ``z - ctx .. z + ctx`` of a stack of ``count``, replicating the first and last slice past the ends."""
	return [min(max(z + offset, 0), count - 1) for offset in range(-ctx, ctx + 1)]


def pool_multiple(features) -> int:
	"""Pooling factor of a U-Net with ``len(features)`` levels: tile sizes and offsets that keep its grid."""
	return 2 ** (len(features) - 1)


def context_radius(features) -> int:
	"""Pixels on each side that can influence one output pixel of the U-Net (its receptive-field radius).

	Two 3x3 convolutions per block at every level on the way down and back up, plus the 2x2 max-pool
	windows, give ``7 * 2 ** (levels - 1) - 5``: 51 px for the default four levels.
	"""
	return 7 * pool_multiple(features) - 5


def axis_plan(size: int, tile: int, overlap: int, multiple: int = 1) -> list[tuple[int, int, int, int]]:
	"""Tiles along one axis as ``(read_start, read_stop, write_start, write_stop)``.

	Tiles start at multiples of ``multiple`` (the network's pooling factor), so each tile is pooled on the same
	grid as the whole slice and, given enough overlap, predicts exactly what the whole slice would. Every tile
	reads ``min(tile, size)`` pixels except the last, which starts at the last such multiple that leaves room
	for a full tile and reads on to ``size`` (at most ``multiple - 1`` pixels more). Consecutive tiles overlap
	by at least ``2 * overlap``. The write ranges partition ``[0, size)``, cutting each overlap in the middle,
	so every written pixel has at least ``overlap`` pixels of context on any side that is not the edge of the
	image.
	"""
	step = (tile - 2 * overlap) // multiple * multiple
	if step < multiple:
		raise click.BadParameter(f"{tile} must exceed twice --overlap ({overlap}) by at least {multiple} px "
									"(the network's pooling factor)", param_hint="--tile")
	length = min(tile, size)
	last = (size - length) // multiple * multiple
	starts = [*range(0, last, step), last]
	stops = [start + length for start in starts[:-1]] + [size]
	cuts = [0] + [(stop + start) // 2 for stop, start in zip(stops, starts[1:])] + [size]
	return [(start, stop, cuts[k], cuts[k + 1]) for k, (start, stop) in enumerate(zip(starts, stops))]


def window_to_uint16(values, low: float, high: float) -> np.ndarray:
	"""Global linear window: ``round(clip((v - LO) / (HI - LO), 0, 1) * 65535)``, so LO -> 0 and HI -> 65535.

	Computed in float64 over bounded chunks; NaN maps to 0 and infinities clip to 0 or 65535.
	"""
	if not high > low:
		raise click.BadParameter("HI must be greater than LO", param_hint="--window")
	values = np.asarray(values)
	result = np.empty(values.shape, np.uint16)
	source, target = values.reshape(-1), result.reshape(-1)
	for start in range(0, source.size, _UINT16_CHUNK):
		chunk = (source[start:start + _UINT16_CHUNK].astype(np.float64) - low) / (high - low) * UINT16_MAX
		np.nan_to_num(chunk, copy=False, nan=0.0)
		np.clip(chunk, 0, UINT16_MAX, out=chunk)
		target[start:start + _UINT16_CHUNK] = np.rint(chunk)
	return result


def plane_shape(tiff, path: Path) -> tuple[int, int]:
	"""2-D shape of one slice without reading its pixels."""
	with tiff.TiffFile(path) as handle:
		shape = tuple(handle.series[0].shape)
	if len(shape) != 2:
		shape = tuple(size for size in shape if size != 1)
	if len(shape) != 2:
		raise click.ClickException(f"{path} is not a single 2-D slice")
	return shape


def read_plane(tiff, path: Path) -> tuple[np.ndarray, int]:
	"""One slice as float32 with non-finite values set to 0, and how many were replaced."""
	image = np.asarray(tiff.imread(path), np.float32)
	if image.ndim != 2:
		image = np.squeeze(image)
	if image.ndim != 2:
		raise click.ClickException(f"{path} is not a single 2-D slice (shape {image.shape})")
	bad = ~np.isfinite(image)
	count = int(bad.sum())
	if count:
		image[bad] = 0
	return image, count


def scaled_half(image: np.ndarray, scale: float) -> np.ndarray:
	"""``image / scale`` as float16, clipped to the float16 range."""
	scaled = image * np.float32(1 / scale)
	np.clip(scaled, -FLOAT16_MAX, FLOAT16_MAX, out=scaled)
	return scaled.astype(np.float16)


def write_slice(tiff, target: Path, image: np.ndarray) -> None:
	"""Write one uncompressed TIFF slice atomically (a hidden ``.part`` file renamed into place)."""
	partial = target.with_name(f".{target.name}.part")
	tiff.imwrite(partial, image, compression=None)
	os.replace(partial, target)


def select_device(torch_module, name: str):
	"""``auto`` picks CUDA when available; otherwise any torch device string (``cpu``, ``cuda``, ``cuda:1``)."""
	if name == "auto":
		return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
	try:
		device = torch_module.device(name)
	except (RuntimeError, ValueError) as exc:
		raise click.BadParameter(f"{name!r} is not a torch device", param_hint="--device") from exc
	if device.type == "cuda" and not torch_module.cuda.is_available():
		raise click.ClickException("--device requests CUDA but torch.cuda.is_available() is False")
	if device.type == "cuda" and device.index is not None and device.index >= torch_module.cuda.device_count():
		raise click.BadParameter(f"{name!r} is not available: {torch_module.cuda.device_count()} CUDA device(s) "
									"visible", param_hint="--device")
	return device


def autocast(torch_module, device):
	"""bf16 autocast on GPUs that support it; full precision elsewhere."""
	if device.type == "cuda" and torch_module.cuda.is_bf16_supported():
		return torch_module.autocast("cuda", dtype=torch_module.bfloat16)
	return contextlib.nullcontext()


def inference_autocast(torch_module, device):
	"""fp16 autocast for inference on CUDA; full precision elsewhere.

	Tensor cores run fp16 at the bf16 rate, and its three extra mantissa bits bring the output about nine
	times closer to a float32 pass (AAA588, 2026-12-08: median 2.7 against 24 uint16 steps). Its narrower
	range is guarded in ``n2i.denoise_planes``: a tile with a non-finite prediction is redone in float32.
	"""
	if device.type == "cuda":
		return torch_module.autocast("cuda", dtype=torch_module.float16)
	return contextlib.nullcontext()


def _usable_record(checkpoint) -> bool:
	"""Whether a checkpoint dictionary carries what ``n2i-apply`` reads before building the network."""
	try:
		features = [int(width) for width in checkpoint["arch"]["features"]]
		scale = float(checkpoint["scale"])
		return (bool(features) and min(features) > 0 and int(checkpoint["ctx"]) >= 0
				and math.isfinite(scale) and scale > 0 and isinstance(checkpoint["state_dict"], dict))
	except (KeyError, TypeError, ValueError):
		return False


def load_checkpoint(torch_module, path: Path) -> dict:
	"""Read and validate an ``n2i-train`` checkpoint on the CPU."""
	if not zipfile.is_zipfile(path):
		raise click.ClickException(f"{path} is not an n2i-train checkpoint")
	try:
		checkpoint = torch_module.load(path, map_location="cpu", weights_only=True)
	except Exception as exc:
		reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
		raise click.ClickException(f"cannot read the N2I checkpoint {path}: {reason}") from exc
	if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
		raise click.ClickException(f"{path} is not an n2i-train checkpoint")
	version = checkpoint.get("version", 0)
	if not isinstance(version, int):
		raise click.ClickException(f"{path} has an invalid checkpoint version {version!r}")
	if version > CHECKPOINT_VERSION:
		raise click.ClickException(f"{path} was written by a newer mctutil (checkpoint version "
									f"{version} > {CHECKPOINT_VERSION})")
	if not _usable_record(checkpoint):
		raise click.ClickException(f"{path} is an incomplete n2i-train checkpoint (needs arch features, ctx, "
									"a positive scale and a state_dict)")
	return checkpoint
