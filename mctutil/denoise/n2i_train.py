"""Noise2Inverse training (Hendriksen et al. 2020) on even / odd angle-split reconstructions.

EVEN and ODD are slice stacks of the same volume reconstructed from the even and the odd projection angles,
so their noise is independent while the signal is shared. A 2.5D U-Net sees ``2 * ctx + 1`` neighbouring
slices of one split and predicts the centre slice of the other; trained on both directions, its MSE
minimiser is the noise-free slice.

Slices are cropped, divided by one global scale (the standard deviation of a central sample) and held on the
device as float16. The last ``--val-slices`` slices of the range are held out: no training input reaches
them, and their loss on fixed patches is logged every ``--val-every`` iterations.
"""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np

from mctutil.denoise.common import (
	CHECKPOINT_FORMAT,
	CHECKPOINT_VERSION,
	NumberList,
	SliceSpan,
	plane_shape,
	pool_multiple,
	read_plane,
	resolve_box,
	resolve_span,
	select_device,
	stack_paths,
	tifffile,
	torch,
)
from mctutil.shared.log import LOG, log


DEFAULT_FEATURES = "48,96,192,384"


def paired_stacks(even: Path, odd: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
	"""Even and odd slice listings, which must be different directories with the same filenames in the same order."""
	if even.resolve() == odd.resolve():
		raise click.BadParameter("must be a different directory from --even: identical noise in input and target "
									"teaches the network the identity", param_hint="--odd")
	even_paths, odd_paths = stack_paths(even), stack_paths(odd)
	if [path.name for path in even_paths] != [path.name for path in odd_paths]:
		raise click.ClickException(f"{even} and {odd} must hold the same slice filenames "
									f"({len(even_paths)} and {len(odd_paths)} slices found)")
	return even_paths, odd_paths


def split_targets(count: int, ctx: int, val_slices: int) -> tuple[np.ndarray, np.ndarray]:
	"""Training and validation target positions in a range of ``count`` slices.

	Validation targets come from the last ``val_slices`` slices; ``ctx`` slices at each end of both parts
	are never targets, so no training input overlaps a validation input.
	"""
	if val_slices and val_slices <= 2 * ctx:
		raise click.BadParameter(f"must be 0 or more than 2 * --ctx = {2 * ctx}", param_hint="--val-slices")
	train = np.arange(ctx, count - val_slices - ctx)
	if train.size == 0:
		raise click.ClickException(f"{count} slice(s) leave no training targets with --ctx {ctx} and "
									f"--val-slices {val_slices}")
	validation = np.arange(count - val_slices + ctx, count - ctx) if val_slices else np.arange(0)
	return train, validation


def check_shapes(tiff, splits, shape) -> None:
	"""Both splits start with slices of ``shape`` (every slice is checked again when it is loaded)."""
	for paths in splits:
		found = plane_shape(tiff, paths[0])
		if found != shape:
			raise click.ClickException(f"{paths[0]} is {found[0]} x {found[1]}, expected {shape[0]} x {shape[1]}")


def central_scale(tiff, splits, position: int, box, shape) -> float:
	"""Standard deviation of the central half (in y and x) of the training region of slice ``position``."""
	y0, y1, x0, x1 = box
	height, width = y1 - y0, x1 - x0
	rows = slice(y0 + height // 4, y0 + height // 4 + max(height // 2, 1))
	columns = slice(x0 + width // 4, x0 + width // 4 + max(width // 2, 1))
	samples = []
	for paths in splits:
		image = read_plane(tiff, paths[position])[0]
		if image.shape != shape:
			raise click.ClickException(f"{paths[position]} is {image.shape[0]} x {image.shape[1]}, expected "
										f"{shape[0]} x {shape[1]}")
		samples.append(image[rows, columns].ravel())
	sample = np.concatenate(samples)
	scale = float(np.std(sample, dtype=np.float64))
	if not np.isfinite(scale) or scale <= 0:
		raise click.ClickException(f"the central sample of slice {splits[0][position].name} has no spread "
									f"(std {scale}); choose another --z-range or --crop")
	return scale


def check_patch(patch: int, features, box) -> None:
	multiple = pool_multiple(features)
	if patch % multiple:
		raise click.BadParameter(f"must be a multiple of {multiple} for a {len(features)}-level U-Net",
									param_hint="--patch")
	height, width = box[1] - box[0], box[3] - box[2]
	if patch > min(height, width):
		raise click.BadParameter(f"{patch} exceeds the {height} x {width} training region", param_hint="--patch")


def check_device_memory(torch_module, device, nbytes: int) -> None:
	if device.type != "cuda":
		return
	free, _total = torch_module.cuda.mem_get_info(device)
	if nbytes > free:
		raise click.ClickException(f"the float16 even and odd stacks need {nbytes / 2 ** 30:.1f} GiB but the GPU has "
									f"{free / 2 ** 30:.1f} GiB free; reduce --crop or --z-range")


def prepare_output(output: Path) -> None:
	"""Create the checkpoint's directory and prove it is writable before training starts."""
	probe = output.with_name(f".{output.name}.part")
	try:
		output.parent.mkdir(parents=True, exist_ok=True)
		with open(probe, "wb"):
			pass
		probe.unlink()
	except OSError as exc:
		raise click.ClickException(f"cannot write the checkpoint {output}: {exc}") from exc


def fit(torch_module, tiff, plan: dict, settings: dict, device_name: str):
	"""Load both splits to the device, train, and return the network and its log."""
	from mctutil.denoise import n2i

	device = select_device(torch_module, device_name)
	(start, stop), box = plan["span"], plan["box"]
	check_device_memory(torch_module, device, 2 * 2 * (stop - start) * (box[1] - box[0]) * (box[3] - box[2]))
	splits, replaced = [], 0
	for paths in plan["splits"]:
		volume, bad = n2i.load_split(tiff, paths[start:stop], plan["shape"], box, plan["scale"], device)
		splits.append(volume)
		replaced += bad
	if replaced:
		log.write("N2I Data", f"{replaced} non-finite input value(s) set to 0", log_level=LOG.WARN)
	log.write("N2I Data", f"loaded on {device}", log_level=LOG.STATUS)
	return n2i.train(*splits, settings, device), device


@click.command(name="n2i-train")
@click.option("--even", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
				help="Slice stack reconstructed from the even projection angles (float32 TIFFs).")
@click.option("--odd", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
				help="Slice stack reconstructed from the odd projection angles; same filenames as --even.")
@click.option("--out", "output", required=True, type=click.Path(dir_okay=False, path_type=Path),
				metavar="MODEL.pt", help="Checkpoint to write.")
@click.option("--iters", type=click.IntRange(min=1), default=20000, show_default=True, help="Training iterations.")
@click.option("--ctx", type=click.IntRange(min=0), default=1, show_default=True,
				help="Neighbouring slices on each side given as extra input channels.")
@click.option("--patch", type=click.IntRange(min=1), default=256, show_default=True, help="Training patch size (px).")
@click.option("--batch", type=click.IntRange(min=1), default=16, show_default=True, help="Patches per iteration.")
@click.option("--val-slices", type=click.IntRange(min=0), default=8, show_default=True,
				help="Slices at the end of the range held out for validation (0 disables validation).")
@click.option("--val-every", type=click.IntRange(min=1), default=1000, show_default=True,
				help="Log training and validation loss every N iterations.")
@click.option("--crop", type=NumberList(int, 4), metavar="Y0,Y1,X0,X1",
				help="Train on this region of each slice (default: whole slice).")
@click.option("--z-range", "span", type=SliceSpan(), metavar="A:B",
				help="Train on stack positions A to B-1 (natural filename order; default: all).")
@click.option("--lr", type=click.FloatRange(min=0, min_open=True), default=1e-3, show_default=True,
				help="Peak OneCycle learning rate.")
@click.option("--seed", type=click.IntRange(min=0, max=2 ** 32 - 1), default=0, show_default=True,
				help="Seed for weights, patches and flips.")
@click.option("--features", type=NumberList(int), default=DEFAULT_FEATURES, show_default=True,
				metavar="C1,C2,...", help="U-Net channels per level.")
@click.option("--device", default="auto", show_default=True,
				help="Torch device: auto (CUDA when available), cuda, cuda:N or cpu.")
@click.option("--dry-run", is_flag=True, help="Check the inputs and report the plan without training.")
def n2i_train(even, odd, output, iters, ctx, patch, batch, val_slices, val_every, crop, span, lr, seed, features,
				device, dry_run):
	"""Train a Noise2Inverse 2.5D U-Net on even / odd angle-split reconstructions and write MODEL.pt."""
	if min(features) < 1:
		raise click.BadParameter("channel counts must be positive", param_hint="--features")
	log.start()
	tiff = tifffile()
	splits = paired_stacks(even, odd)
	shape = plane_shape(tiff, splits[0][0])
	check_shapes(tiff, splits, shape)
	start, stop = resolve_span(span, len(splits[0]))
	box = resolve_box(crop, shape)
	check_patch(patch, features, box)
	train_targets, val_targets = split_targets(stop - start, ctx, val_slices)
	scale = central_scale(tiff, splits, start + (stop - start) // 2, box, shape)
	log.write("N2I Plan", f"slices {start}:{stop} of {len(splits[0])}, region y {box[0]}:{box[1]} x {box[2]}:{box[3]}, "
				f"scale {scale:.6g}, {len(train_targets)} training / {len(val_targets)} validation target slice(s)",
				log_level=LOG.STATUS)
	if dry_run:
		return
	torch_module = torch()
	prepare_output(output)
	plan = {"splits": splits, "span": (start, stop), "box": box, "shape": shape, "scale": scale}
	settings = {"ctx": ctx, "patch": patch, "batch": batch, "iters": iters, "lr": lr, "seed": seed,
				"val_every": val_every, "features": features, "train_targets": train_targets,
				"val_targets": val_targets}
	(net, history), used = fit(torch_module, tiff, plan, settings, device)
	from mctutil.denoise import n2i, unet

	n2i.save_checkpoint(output, net, {
		"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION, "arch": unet.architecture(ctx, features),
		"ctx": ctx, "scale": scale, "train_log": history,
		"params": {"even": str(even.resolve()), "odd": str(odd.resolve()), "z_range": [start, stop],
					"first_slice": splits[0][start].name, "last_slice": splits[0][stop - 1].name,
					"crop": list(box), "shape": list(shape), "iters": iters, "patch": patch, "batch": batch,
					"lr": lr, "weight_decay": n2i.WEIGHT_DECAY, "warmup_fraction": n2i.warmup_fraction(iters),
					"val_slices": val_slices, "val_every": val_every, "seed": seed, "device": str(used),
					"torch": str(torch_module.__version__)},
	})
	log.write("N2I Model", f"-> {output}", log_level=LOG.STATUS)
