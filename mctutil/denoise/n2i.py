"""PyTorch engine for Noise2Inverse training and tiled, streamed inference.

Imports PyTorch at module level; the commands import this module only after ``common.torch()`` succeeds.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import click
import numpy as np
import torch
from torch.nn import functional as F

from mctutil.denoise import common, unet
from mctutil.shared.log import LOG, log


VAL_BATCHES = 8
WEIGHT_DECAY = 1e-4
WARMUP_FRACTION = 0.05


def load_split(tiff, paths, shape, box, scale: float, device) -> tuple[torch.Tensor, int]:
	"""Crop and scale slices into one float16 ``(n, h, w)`` tensor on ``device``; also the non-finite count."""
	y0, y1, x0, x1 = box
	volume = torch.empty((len(paths), y1 - y0, x1 - x0), dtype=torch.float16, device=device)
	replaced = 0
	for position, path in enumerate(paths):
		image, bad = common.read_plane(tiff, path)
		if image.shape != shape:
			raise click.ClickException(f"{path} is {image.shape[0]} x {image.shape[1]}, expected {shape[0]} x {shape[1]}")
		replaced += bad
		volume[position] = torch.from_numpy(common.scaled_half(image[y0:y1, x0:x1], scale))
	return volume, replaced


class PatchSampler:
	"""Random N2I pairs: a context patch of one split as input, the centre slice of the other as target.

	A pick is ``(z, y, x, source, flip_y, flip_x)`` arrays; ``source`` 0 maps even -> odd and 1 odd -> even.
	"""

	def __init__(self, even: torch.Tensor, odd: torch.Tensor, ctx: int, patch: int):
		self.splits = (even, odd)
		self.ctx, self.patch = ctx, patch
		_, self.height, self.width = even.shape

	def draw(self, rng, targets, count: int):
		return (rng.choice(targets, count), rng.integers(0, self.height - self.patch + 1, count),
				rng.integers(0, self.width - self.patch + 1, count), rng.integers(0, 2, count),
				rng.random(count) < 0.5, rng.random(count) < 0.5)

	def batch(self, picks) -> tuple[torch.Tensor, torch.Tensor]:
		inputs, targets = [], []
		for z, y, x, source, flip_y, flip_x in zip(*picks):
			rows, columns = slice(y, y + self.patch), slice(x, x + self.patch)
			given = self.splits[source][z - self.ctx:z + self.ctx + 1, rows, columns]
			wanted = self.splits[1 - source][z:z + 1, rows, columns]
			dims = [dim for dim, flip in ((-2, flip_y), (-1, flip_x)) if flip]
			if dims:
				given, wanted = given.flip(dims), wanted.flip(dims)
			inputs.append(given)
			targets.append(wanted)
		return torch.stack(inputs).float(), torch.stack(targets).float()


@torch.no_grad()
def validation_loss(net, sampler: PatchSampler, picks, device) -> float | None:
	"""Mean MSE over fixed validation batches, or None without validation slices."""
	if not picks:
		return None
	net.eval()
	try:
		losses = []
		for pick in picks:
			inputs, targets = sampler.batch(pick)
			with common.autocast(torch, device):
				losses.append(F.mse_loss(net(inputs), targets).item())
	finally:
		net.train()
	return float(np.mean(losses))


def _log_entry(entry: dict, iters: int) -> None:
	parts = [f"iter {entry['iter']}/{iters}"]
	if entry["train_loss"] is not None:
		parts.append(f"train {entry['train_loss']:.5g}")
	if entry["val_loss"] is not None:
		parts.append(f"val {entry['val_loss']:.5g}")
	parts.append(f"lr {entry['lr']:.3g}")
	parts.append(f"{entry['seconds']:.0f}s")
	log.write("N2I Train", " ".join(parts), log_level=LOG.STATUS)


def warmup_fraction(iters: int) -> float:
	"""OneCycle ``pct_start`` for ``iters`` steps: ``WARMUP_FRACTION``, or two steps where that would be exactly one.

	``OneCycleLR`` divides by ``pct_start * total_steps - 1``, which is zero for a one-step warm-up
	(``--iters 20`` at 5%).
	"""
	if WARMUP_FRACTION * iters == 1:
		return 2 / iters
	return WARMUP_FRACTION


def train(even: torch.Tensor, odd: torch.Tensor, settings: dict, device) -> tuple[unet.UNet, list[dict]]:
	"""Train both directions with AdamW + OneCycle; return the network and its log.

	The log starts with the untrained validation loss (iteration 0) and adds one entry per ``val_every``
	iterations and at the end, each carrying the mean training loss since the previous entry.
	"""
	torch.manual_seed(settings["seed"])
	rng = np.random.default_rng(settings["seed"])
	net = unet.UNet(2 * settings["ctx"] + 1, settings["features"]).to(device)
	if device.type == "cuda":
		net = net.to(memory_format=torch.channels_last)
	iters, lr = settings["iters"], settings["lr"]
	optimizer = torch.optim.AdamW(net.parameters(), lr, weight_decay=WEIGHT_DECAY)
	warmup = warmup_fraction(iters)
	schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=iters, pct_start=warmup)
	sampler = PatchSampler(even, odd, settings["ctx"], settings["patch"])
	val_rng = np.random.default_rng(settings["seed"] + 1)
	val_targets = settings["val_targets"]
	val_picks = [sampler.draw(val_rng, val_targets, settings["batch"]) for _ in range(VAL_BATCHES)] \
		if len(val_targets) else []
	started = time.monotonic()
	history = [{"iter": 0, "train_loss": None, "val_loss": validation_loss(net, sampler, val_picks, device),
				"lr": schedule.get_last_lr()[0], "seconds": 0.0}]
	_log_entry(history[-1], iters)
	running, steps = torch.zeros((), device=device), 0
	for step in range(1, iters + 1):
		inputs, targets = sampler.batch(sampler.draw(rng, settings["train_targets"], settings["batch"]))
		with common.autocast(torch, device):
			loss = F.mse_loss(net(inputs), targets)
		optimizer.zero_grad(set_to_none=True)
		loss.backward()
		optimizer.step()
		schedule.step()
		running += loss.detach()
		steps += 1
		if step % settings["val_every"] == 0 or step == iters:
			history.append({"iter": step, "train_loss": float(running) / steps,
							"val_loss": validation_loss(net, sampler, val_picks, device),
							"lr": schedule.get_last_lr()[0], "seconds": time.monotonic() - started})
			_log_entry(history[-1], iters)
			running, steps = torch.zeros((), device=device), 0
	return net, history


def save_checkpoint(path: Path, net: unet.UNet, record: dict) -> None:
	"""Write ``record`` plus the CPU state dict atomically (a hidden ``.part`` file renamed into place)."""
	checkpoint = {**record, "state_dict": {key: value.detach().cpu().contiguous()
											for key, value in net.state_dict().items()}}
	path.parent.mkdir(parents=True, exist_ok=True)
	partial = path.with_name(f".{path.name}.part")
	torch.save(checkpoint, partial)
	os.replace(partial, path)


class InferenceNetwork:
	"""A checkpoint's network for inference: BatchNorm folded, and on request compiled with ``torch.compile``.

	Compilation happens on the first call. If it fails (Inductor needs a C compiler and Triton), the failure
	is logged once and the uncompiled network serves every call, so a missing compiler costs speed, not the
	run. ``eager`` is the uncompiled network; ``multiple`` is its pooling factor.
	"""

	def __init__(self, net: unet.UNet, compile_network: bool):
		self.eager = net
		self.multiple = net.multiple
		self.compiled = torch.compile(net) if compile_network else None

	def __call__(self, tile: torch.Tensor) -> torch.Tensor:
		if self.compiled is not None:
			try:
				return self.compiled(tile)
			except Exception as exc:  # any compile failure falls back to the same network
				reason = str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__
				log.write("N2I Apply", f"torch.compile failed ({reason[:200]}); continuing uncompiled",
							log_level=LOG.WARN)
				self.compiled = None
		return self.eager(tile)


def load_network(checkpoint: dict, device) -> InferenceNetwork:
	"""The checkpoint's network on ``device`` for inference; compiled on CUDA (see ``InferenceNetwork``)."""
	try:
		net = unet.build(checkpoint["arch"])
		net.load_state_dict(checkpoint["state_dict"])
	except (KeyError, RuntimeError, ValueError) as exc:
		raise click.ClickException(f"the checkpoint does not describe a usable network: {exc}") from exc
	net = unet.fold_batchnorm(net.eval()).to(device)
	if device.type == "cuda":
		net = net.to(memory_format=torch.channels_last)
	return InferenceNetwork(net, compile_network=device.type == "cuda")


def pad_to_multiple(tile: torch.Tensor, multiple: int) -> torch.Tensor:
	"""Pad the bottom and right of an NCHW tile to multiples of ``multiple`` (reflect, or replicate if too small)."""
	height, width = tile.shape[-2:]
	pad_y, pad_x = -height % multiple, -width % multiple
	if not (pad_y or pad_x):
		return tile
	mode = "reflect" if pad_y < height and pad_x < width else "replicate"
	return F.pad(tile, (0, pad_x, 0, pad_y), mode=mode)


@torch.no_grad()
def denoise_planes(net, planes, plans, scale: float, device) -> np.ndarray:
	"""Denoised centre slice, in input units, from ``2 * ctx + 1`` scaled float16 planes on the device.

	``plans`` are the ``axis_plan`` tiles for y and x; each tile's prediction is cropped to its write range.
	Tiles run under ``common.inference_autocast``; a tile whose prediction is not finite (fp16 overflow) is
	redone in float32 on the uncompiled network.
	"""
	plan_y, plan_x = plans
	result = np.empty(planes[0].shape, np.float32)
	for read_y0, read_y1, write_y0, write_y1 in plan_y:
		for read_x0, read_x1, write_x0, write_x1 in plan_x:
			tile = pad_to_multiple(
				torch.stack([plane[read_y0:read_y1, read_x0:read_x1] for plane in planes])[None].float(), net.multiple)
			with common.inference_autocast(torch, device):
				prediction = net(tile)
			core = prediction[0, 0, write_y0 - read_y0:write_y1 - read_y0, write_x0 - read_x0:write_x1 - read_x0]
			if not bool(torch.isfinite(core).all()):
				log.write("N2I Apply", f"non-finite reduced-precision tile at y {write_y0}:{write_y1}, x {write_x0}:"
							f"{write_x1}; redone in float32", log_level=LOG.WARN)
				prediction = getattr(net, "eager", net)(tile)
				core = prediction[0, 0, write_y0 - read_y0:write_y1 - read_y0, write_x0 - read_x0:write_x1 - read_x0]
			result[write_y0:write_y1, write_x0:write_x1] = (core * scale).cpu().numpy()
	return result


class SliceSource:
	"""Rolling buffer of scaled float16 slices on the device, read ahead on one background thread."""

	def __init__(self, tiff, paths, shape, scale: float, device):
		self.tiff, self.paths, self.shape, self.scale, self.device = tiff, paths, shape, scale, device
		self.resident = {}
		self.pending = {}
		self.replaced = 0
		self.reader = ThreadPoolExecutor(max_workers=1)

	def _read(self, index: int):
		image, bad = common.read_plane(self.tiff, self.paths[index])
		if image.shape != self.shape:
			raise click.ClickException(f"{self.paths[index]} is {image.shape[0]} x {image.shape[1]}, "
										f"expected {self.shape[0]} x {self.shape[1]}")
		return common.scaled_half(image, self.scale), bad

	def prefetch(self, indices) -> None:
		for index in dict.fromkeys(indices):
			if index not in self.resident and index not in self.pending:
				self.pending[index] = self.reader.submit(self._read, index)

	def planes(self, indices) -> list[torch.Tensor]:
		"""Device planes for ``indices``; slices not among them are released first."""
		needed = set(indices)
		for index in [index for index in self.resident if index not in needed]:
			del self.resident[index]
		for index in [index for index in self.pending if index < min(needed)]:
			self.pending.pop(index).cancel()
		self.prefetch(indices)
		for index in dict.fromkeys(indices):
			if index not in self.resident:
				array, bad = self.pending.pop(index).result()
				self.replaced += bad
				self.resident[index] = torch.from_numpy(array).to(self.device)
		return [self.resident[index] for index in indices]

	def close(self) -> None:
		self.reader.shutdown(wait=True, cancel_futures=True)
		self.resident.clear()
		self.pending.clear()


class SliceWriter:
	"""Encodes and writes one slice at a time on a background thread."""

	def __init__(self, tiff, encode):
		self.tiff, self.encode = tiff, encode
		self.writer = ThreadPoolExecutor(max_workers=1)
		self.pending = None

	def _write(self, target: Path, image: np.ndarray) -> None:
		common.write_slice(self.tiff, target, self.encode(image))

	def submit(self, target: Path, image: np.ndarray) -> None:
		self.wait()
		self.pending = self.writer.submit(self._write, target, image)

	def wait(self) -> None:
		if self.pending is not None:
			pending, self.pending = self.pending, None
			pending.result()

	def close(self) -> None:
		try:
			self.wait()
		finally:
			self.writer.shutdown(wait=True)


def apply_stack(net: unet.UNet, tiff, paths, jobs, options: dict, device) -> int:
	"""Denoise each ``(position, target)`` job of ``paths`` in order; return the non-finite input count.

	``options`` carries ``ctx``, ``scale``, ``shape``, ``plans`` (y and x tile plans), and ``encode``.
	"""
	ctx, scale = options["ctx"], options["scale"]
	source = SliceSource(tiff, paths, options["shape"], scale, device)
	writer = SliceWriter(tiff, options["encode"])
	try:
		for done, (position, target) in enumerate(jobs, start=1):
			planes = source.planes(common.context_indices(position, ctx, len(paths)))
			if done < len(jobs):
				source.prefetch(common.context_indices(jobs[done][0], ctx, len(paths)))
			writer.submit(target, denoise_planes(net, planes, options["plans"], scale, device))
			log.write("N2I Slice", f"{target.name} ({done}/{len(jobs)})", log_level=LOG.INFO)
		writer.wait()
	finally:
		try:
			writer.close()
		finally:
			source.close()
	return source.replaced
