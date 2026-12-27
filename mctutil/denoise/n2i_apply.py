"""Apply an ``n2i-train`` model to a slice stack, one output TIFF per input slice.

Slices stream through a rolling device buffer of ``2 * ctx + 1`` scaled float16 slices (the first and last
slice of the stack stand in for neighbours past its ends) and are denoised in overlapping tiles, so only
the buffer and one tile's activations occupy the GPU. Outputs are in input units, written uncompressed
under the input filenames. A record of the model, input, dtype and window is kept next to them, so a resumed
run never mixes slices made with different settings.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import click

from mctutil.denoise.common import (
	NumberList,
	SliceSpan,
	axis_plan,
	context_radius,
	load_checkpoint,
	plane_shape,
	pool_multiple,
	resolve_span,
	select_device,
	stack_paths,
	tifffile,
	torch,
)
from mctutil.shared.log import LOG, log


RECORD_NAME = ".n2i-apply.json"


def check_options(source: Path, output: Path, dtype: str, window) -> None:
	if output.resolve() == source.resolve():
		raise click.BadParameter("must differ from --input", param_hint="--output")
	if dtype == "uint16" and window is None:
		raise click.BadParameter("--dtype uint16 needs --window LO,HI", param_hint="--window")
	if dtype == "float32" and window is not None:
		raise click.BadParameter("only applies with --dtype uint16", param_hint="--window")
	if window is not None and not window[1] > window[0]:
		raise click.BadParameter("HI must be greater than LO", param_hint="--window")


def plan_jobs(paths, span, output: Path, overwrite: bool) -> tuple[list[tuple[int, Path]], int]:
	"""``(position, target)`` for the slices to write, and how many existing outputs are kept."""
	start, stop = span
	jobs = [(position, output / paths[position].name) for position in range(start, stop)]
	if overwrite:
		return jobs, 0
	todo = [(position, target) for position, target in jobs if not target.exists()]
	return todo, len(jobs) - len(todo)


def file_sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with open(path, "rb") as handle:
		for block in iter(lambda: handle.read(1 << 24), b""):
			digest.update(block)
	return digest.hexdigest()


def run_record(model_path: Path, source: Path, dtype: str, window) -> dict:
	"""Everything that decides the output values: kept slices must have been written with the same."""
	return {"model_sha256": file_sha256(model_path), "input": str(source.resolve()), "dtype": dtype,
			"window": None if window is None else [float(value) for value in window]}


def check_record(output: Path, record: dict, kept: int, overwrite: bool) -> None:
	"""Refuse to add to an output directory written with another model, input, dtype or window."""
	if overwrite:
		return
	path = output / RECORD_NAME
	advice = "pass --overwrite to rewrite the slices or choose another --output"
	try:
		previous = json.loads(path.read_text(encoding="utf-8"))
	except FileNotFoundError:
		if kept:
			raise click.ClickException(f"{output} already holds {kept} of the requested slice(s) but no {RECORD_NAME} "
										f"saying how they were made; {advice}") from None
		return
	except (OSError, ValueError) as exc:
		raise click.ClickException(f"cannot read {path} ({exc}); {advice}") from exc
	changed = [key for key in record if not isinstance(previous, dict) or previous.get(key) != record[key]]
	if changed:
		raise click.ClickException(f"{output} holds slices written with a different {', '.join(changed)} "
									f"(see {path}); {advice}")


def write_record(output: Path, record: dict) -> None:
	path = output / RECORD_NAME
	partial = path.with_name(f"{path.name}.part")
	partial.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
	os.replace(partial, path)


def tile_plans(shape, tile: int, overlap: int, features, strips: bool = False) -> tuple[list, list]:
	"""y and x tiles aligned to the network's pooling grid; warns when the overlap is below its context.

	With ``strips`` each tile spans the slice's full width, ``tile`` rows high.
	"""
	widths = (tile, shape[1] if strips else tile)
	plans = tuple(axis_plan(size, width, overlap, pool_multiple(features)) for size, width in zip(shape, widths))
	radius = context_radius(features)
	if overlap < radius and max(len(plan) for plan in plans) > 1:
		log.write("N2I Plan", f"--overlap {overlap} is below the {radius} px context radius of this "
					f"{len(features)}-level network; tile seams can differ slightly from a whole-slice pass",
					log_level=LOG.WARN)
	return plans


def describe(checkpoint: dict) -> str:
	arch = checkpoint["arch"]
	return (f"ctx {checkpoint['ctx']}, scale {checkpoint['scale']:.6g}, features "
			f"{','.join(str(width) for width in arch['features'])}")


@click.command(name="n2i-apply")
@click.option("--model", "model_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
				metavar="MODEL.pt", help="Checkpoint written by n2i-train.")
@click.option("--input", "source", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
				help="Slice stack to denoise (same units as the training splits).")
@click.option("--output", required=True, type=click.Path(file_okay=False, path_type=Path),
				help="Directory for the denoised slices (input filenames).")
@click.option("--dtype", type=click.Choice(["float32", "uint16"]), default="float32", show_default=True,
				help="Output sample type.")
@click.option("--window", type=NumberList(float, 2), metavar="LO,HI",
				help="uint16 mapping: round(clip((v - LO) / (HI - LO), 0, 1) * 65535). Required for uint16.")
@click.option("--tile", type=click.IntRange(min=1), default=2048, show_default=True,
				help="Inference tile size (px); lower it if the GPU runs out of memory.")
@click.option("--strips", is_flag=True,
				help="Tile each slice as full-width strips --tile rows high: fewer pixels computed twice where tiles "
					"overlap, for more GPU memory per tile.")
@click.option("--overlap", type=click.IntRange(min=0), default=64, show_default=True,
				help="Minimum context (px) kept around every tile's written region.")
@click.option("--z-range", "span", type=SliceSpan(), metavar="A:B",
				help="Write stack positions A to B-1 only; neighbours outside the range are still read.")
@click.option("--device", default="auto", show_default=True,
				help="Torch device: auto (CUDA when available), cuda, cuda:N or cpu.")
@click.option("--overwrite", is_flag=True,
				help="Rewrite outputs that already exist (default: keep them if made with the same settings).")
@click.option("--dry-run", is_flag=True, help="Check the inputs and report the plan without denoising.")
def n2i_apply(model_path, source, output, dtype, window, tile, strips, overlap, span, device, overwrite, dry_run):
	"""Denoise a slice stack with an n2i-train MODEL.pt.

	Resumable: existing outputs are kept when they were made with the same model, input, dtype and window.
	"""
	check_options(source, output, dtype, window)
	log.start()
	torch_module = torch()
	tiff = tifffile()
	checkpoint = load_checkpoint(torch_module, model_path)
	paths = stack_paths(source)
	shape = plane_shape(tiff, paths[0])
	plans = tile_plans(shape, tile, overlap, checkpoint["arch"]["features"], strips)
	jobs, kept = plan_jobs(paths, resolve_span(span, len(paths)), output, overwrite)
	record = run_record(model_path, source, dtype, window)
	check_record(output, record, kept, overwrite)
	log.write("N2I Plan", f"{describe(checkpoint)}; {len(jobs)} slice(s) to write, {kept} kept; "
				f"{shape[0]} x {shape[1]} px in {len(plans[0])} x {len(plans[1])} tile(s)", log_level=LOG.STATUS)
	if dry_run or not jobs:
		return
	from mctutil.denoise import n2i

	used = select_device(torch_module, device)
	net = n2i.load_network(checkpoint, used)
	output.mkdir(parents=True, exist_ok=True)
	write_record(output, record)
	options = {"ctx": checkpoint["ctx"], "scale": checkpoint["scale"], "shape": shape, "plans": plans,
				"window": window if dtype == "uint16" else None}
	replaced = n2i.apply_stack(net, tiff, paths, jobs, options, used)
	if replaced:
		log.write("N2I Apply", f"{replaced} non-finite input value(s) set to 0", log_level=LOG.WARN)
	if used.type == "cuda":
		peak = torch_module.cuda.max_memory_allocated(used) / 2 ** 30
		log.write("N2I Apply", f"peak GPU memory {peak:.2f} GiB", log_level=LOG.INFO)
	log.write("N2I Apply", f"{len(jobs)} slice(s) -> {output}", log_level=LOG.STATUS)
