from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import click
import numpy as np
import pytest
from click.testing import CliRunner

from mctutil.cli import main
from mctutil.denoise import common
from mctutil.denoise.n2i_apply import RECORD_NAME, n2i_apply
from mctutil.denoise.n2i_train import n2i_train, split_targets

tifffile = pytest.importorskip("tifffile")

SLICES, SIZE, SIGMA = 12, 96, 0.25
FEATURES = "16,32,64,128"
ITERS = 200
# Two 64 px tiles per axis of a 96 px slice, cut at 48 px with 16 px of context.
TILES = ["--tile", 64, "--overlap", 16]
# Receptive-field radius of the four-level test network.
CONTEXT = 51


def phantom(slices=SLICES, size=SIZE):
	"""Smooth blobs on a zero background that drift and change slowly with z."""
	z, y, x = np.meshgrid(np.arange(slices), np.arange(size), np.arange(size), indexing="ij")
	volume = 0.3 * np.sin(2 * np.pi * x / size) * np.cos(2 * np.pi * y / size)
	for cy, cx, radius, value in ((30, 35, 14, 1.2), (65, 60, 18, -0.8), (40, 75, 9, 0.9)):
		distance = np.hypot(y - cy - 0.6 * z, x - cx + 0.4 * z)
		volume = volume + value / (1 + np.exp((distance - radius) / 2.0))
	return volume.astype(np.float32)


def write_stack(path, volume, names=None):
	path.mkdir(parents=True)
	names = names or [f"slice_{position}.tif" for position in range(len(volume))]
	for name, image in zip(names, volume):
		tifffile.imwrite(path / name, np.asarray(image, np.float32))
	return path


def read_stack(path, names):
	return np.stack([tifffile.imread(path / name) for name in names])


def slice_names(path):
	return sorted(item.name for item in path.glob("*.tif"))


def invoke(command, arguments):
	result = CliRunner().invoke(command, [str(item) for item in arguments])
	assert result.exit_code == 0, result.output
	return result


@pytest.mark.parametrize("size", [1, 7, 64, 96, 97, 101, 200, 2048, 4000, 11632, 11637])
@pytest.mark.parametrize("tile, overlap", [(64, 0), (64, 8), (64, 28), (130, 33), (2048, 64), (1000, 100), (200, 50)])
@pytest.mark.parametrize("multiple", [1, 8])
def test_axis_plan_partitions_the_axis_with_aligned_tiles_and_context(size, tile, overlap, multiple):
	plan = common.axis_plan(size, tile, overlap, multiple)

	assert plan[0][2] == 0 and plan[-1][3] == size
	for (_, _, _, previous_stop), (_, _, write_start, _) in zip(plan, plan[1:]):
		assert write_start == previous_stop
	for read_start, read_stop, write_start, write_stop in plan[:-1]:
		assert read_stop - read_start == tile
	last_start, last_stop = plan[-1][:2]
	assert last_stop == size and min(tile, size) <= size - last_start < min(tile, size) + multiple
	for read_start, read_stop, write_start, write_stop in plan:
		assert read_start % multiple == 0
		assert 0 <= read_start <= write_start < write_stop <= read_stop <= size
		assert write_start == 0 or write_start - read_start >= overlap
		assert write_stop == size or read_stop - write_stop >= overlap


def test_axis_plan_rejects_overlap_that_leaves_no_aligned_step():
	with pytest.raises(click.BadParameter, match="twice --overlap"):
		common.axis_plan(100, 64, 32)
	with pytest.raises(click.BadParameter, match="by at least 8 px"):
		common.axis_plan(100, 64, 29, 8)
	assert [start for start, *_ in common.axis_plan(300, 200, 50, 8)] == [0, 96]


def test_network_grid_and_context_follow_the_number_of_levels():
	assert [common.pool_multiple([1] * levels) for levels in (1, 4, 5)] == [1, 8, 16]
	assert [common.context_radius([1] * levels) for levels in (1, 2, 3, 4, 5)] == [2, 9, 23, CONTEXT, 107]


@pytest.mark.parametrize("z, ctx, count, expected", [
	(0, 2, 5, [0, 0, 0, 1, 2]),
	(4, 2, 5, [2, 3, 4, 4, 4]),
	(2, 1, 5, [1, 2, 3]),
	(0, 1, 1, [0, 0, 0]),
	(3, 0, 5, [3]),
])
def test_context_indices_replicate_the_first_and_last_slice(z, ctx, count, expected):
	assert common.context_indices(z, ctx, count) == expected


def test_uint16_window_is_an_exact_global_linear_map(monkeypatch):
	monkeypatch.setattr(common, "_UINT16_CHUNK", 1000)
	low, high = -1.5, 2.5
	codes = np.arange(65536)

	mapped = common.window_to_uint16(low + codes * (high - low) / 65535, low, high)

	assert mapped.dtype == np.uint16
	np.testing.assert_array_equal(mapped, codes)
	edges = np.array([[low - 5, low, high, high + 5], [np.nan, np.inf, -np.inf, (low + high) / 2]], np.float32)
	np.testing.assert_array_equal(common.window_to_uint16(edges, low, high),
									[[0, 0, 65535, 65535], [0, 65535, 0, 32768]])
	with pytest.raises(click.BadParameter):
		common.window_to_uint16(edges, 1.0, 1.0)


def test_split_targets_hold_out_validation_slices_with_context_gaps():
	train, validation = split_targets(12, 1, 4)

	assert train.tolist() == [1, 2, 3, 4, 5, 6]
	assert validation.tolist() == [9, 10]
	assert train.max() + 1 < validation.min() - 1
	assert split_targets(12, 1, 0)[1].size == 0
	with pytest.raises(click.BadParameter, match="more than 2"):
		split_targets(12, 2, 4)
	with pytest.raises(click.ClickException, match="no training targets"):
		split_targets(6, 1, 4)


@pytest.mark.parametrize("text, expected", [("3:6", (3, 6)), (":5", (None, 5)), ("2:", (2, None)), (":", (None, None))])
def test_slice_span_parses_open_ends(text, expected):
	assert common.SliceSpan().convert(text, None, None) == expected


def test_spans_and_boxes_must_lie_inside_the_stack():
	assert common.resolve_span((None, None), 12) == (0, 12)
	assert common.resolve_span((2, None), 12) == (2, 12)
	assert common.resolve_box(None, (5, 7)) == (0, 5, 0, 7)
	for span in ((5, 5), (0, 13), (-1, 4)):
		with pytest.raises(click.BadParameter):
			common.resolve_span(span, 12)
	with pytest.raises(click.BadParameter):
		common.resolve_box((0, 6, 0, 7), (5, 7))
	with pytest.raises(click.BadParameter):
		common.SliceSpan().convert("1:2:3", None, None)


def test_denoise_group_lists_its_commands_without_importing_torch():
	result = CliRunner().invoke(main, ["denoise", "--help"])
	assert result.exit_code == 0, result.output
	assert "n2i-train" in result.output and "n2i-apply" in result.output

	probe = ("import sys; from click.testing import CliRunner; from mctutil.cli import main; "
				"import mctutil.denoise.n2i_train, mctutil.denoise.n2i_apply; "
				"assert CliRunner().invoke(main, ['denoise', 'n2i-apply', '--help']).exit_code == 0; "
				"assert 'torch' not in sys.modules")
	subprocess.run([sys.executable, "-c", probe], check=True)


def test_missing_torch_is_reported_with_a_clear_error(monkeypatch):
	monkeypatch.setitem(sys.modules, "torch", None)

	with pytest.raises(click.ClickException, match="PyTorch is required for the denoise commands"):
		common.torch()


def test_torch_that_fails_to_load_is_reported_with_a_clear_error(monkeypatch):
	def broken(name):
		raise OSError("libcudart.so.12: cannot open shared object file")

	monkeypatch.setattr(common.importlib, "import_module", broken)

	with pytest.raises(click.ClickException, match="installed but failed to load.*libcudart"):
		common.torch()


@pytest.fixture(scope="module")
def stacks(tmp_path_factory):
	"""Phantom with independent noise in the even and odd splits."""
	root = tmp_path_factory.mktemp("n2i")
	rng = np.random.default_rng(7)
	truth = phantom()
	even = write_stack(root / "even", truth + SIGMA * rng.standard_normal(truth.shape))
	odd = write_stack(root / "odd", truth + SIGMA * rng.standard_normal(truth.shape))
	return root, truth, even, odd


def test_train_dry_run_reports_the_plan_without_torch_or_a_checkpoint(stacks, monkeypatch):
	root, _, even, odd = stacks
	monkeypatch.setitem(sys.modules, "torch", None)
	model = root / "dry.pt"

	result = invoke(n2i_train, ["--even", even, "--odd", odd, "--out", model, "--patch", 48, "--val-slices", 4,
								"--crop", "8,88,0,96", "--z-range", "1:11", "--dry-run"])

	assert "slices 1:11 of 12" in result.output and "4 training / 2 validation" in result.output
	assert not model.exists()


def test_train_rejects_mismatched_splits_and_oversized_patches(stacks, tmp_path):
	root, truth, even, odd = stacks
	other = write_stack(tmp_path / "other", truth[:3], ["a.tif", "b.tif", "c.tif"])
	narrow = write_stack(tmp_path / "narrow", truth[:, :, :80], [f"slice_{position}.tif" for position in range(SLICES)])
	runner = CliRunner()

	mismatched = runner.invoke(n2i_train, ["--even", str(even), "--odd", str(other), "--out", str(tmp_path / "m.pt")])
	reshaped = runner.invoke(n2i_train, ["--even", str(even), "--odd", str(narrow), "--out", str(tmp_path / "m.pt"),
											"--patch", "48", "--dry-run"])
	oversized = runner.invoke(n2i_train, ["--even", str(even), "--odd", str(odd), "--out", str(tmp_path / "m.pt"),
											"--patch", "128", "--dry-run"])

	assert mismatched.exit_code != 0 and "same slice filenames" in mismatched.output
	assert reshaped.exit_code != 0 and "is 96 x 80, expected 96 x 96" in reshaped.output
	assert oversized.exit_code != 0 and "exceeds the 96 x 96 training region" in oversized.output


def test_train_rejects_the_same_stack_as_both_splits_and_negative_seeds(stacks, tmp_path):
	_, _, even, odd = stacks
	alias = tmp_path / "alias"
	alias.symlink_to(even, target_is_directory=True)
	runner = CliRunner()

	for other in (even, alias):
		same = runner.invoke(n2i_train, ["--even", str(even), "--odd", str(other), "--out", str(tmp_path / "m.pt"),
										"--patch", "48", "--dry-run"])
		assert same.exit_code != 0 and "different directory from --even" in same.output
	negative = runner.invoke(n2i_train, ["--even", str(even), "--odd", str(odd), "--out", str(tmp_path / "m.pt"),
										"--seed", "-1", "--dry-run"])
	assert negative.exit_code != 0 and "--seed" in negative.output


def test_apply_checks_window_and_output_before_loading_torch(stacks, tmp_path, monkeypatch):
	_, _, even, _ = stacks
	monkeypatch.setitem(sys.modules, "torch", None)
	model = tmp_path / "model.pt"
	model.write_bytes(b"")
	runner = CliRunner()
	common_arguments = ["--model", str(model), "--input", str(even)]

	no_window = runner.invoke(n2i_apply, common_arguments + ["--output", str(tmp_path / "o"), "--dtype", "uint16"])
	float_window = runner.invoke(n2i_apply, common_arguments + ["--output", str(tmp_path / "o"), "--window", "0,1"])
	in_place = runner.invoke(n2i_apply, common_arguments + ["--output", str(even)])

	assert no_window.exit_code != 0 and "needs --window" in no_window.output
	assert float_window.exit_code != 0 and "only applies with --dtype uint16" in float_window.output
	assert in_place.exit_code != 0 and "must differ from --input" in in_place.output


def test_cpu_training_on_a_crop_and_z_range_is_reproducible(stacks, tmp_path):
	"""``--iters 20`` (a one-step 5% warm-up) trains; the same seed gives the same weights."""
	torch = pytest.importorskip("torch")
	_, _, even, odd = stacks
	names = [f"slice_{position}.tif" for position in range(SLICES)]
	splits = []
	for name, source in (("even", even), ("odd", odd)):
		volume = read_stack(source, names)
		if name == "even":
			volume[3, 40, 40], volume[8, 50, 10] = np.nan, -np.inf
		splits.append(write_stack(tmp_path / name, volume, names))
	arguments = ["--even", splits[0], "--odd", splits[1], "--iters", 20, "--patch", 48, "--batch", 4,
					"--val-slices", 4, "--val-every", 10, "--crop", "8,88,0,96", "--z-range", "1:11",
					"--features", FEATURES, "--seed", 5, "--device", "cpu"]

	result = invoke(n2i_train, arguments + ["--out", tmp_path / "a.pt"])
	invoke(n2i_train, arguments + ["--out", tmp_path / "b.pt"])

	assert "2 non-finite input value(s) set to 0" in result.output
	first, second = (torch.load(tmp_path / name, map_location="cpu", weights_only=True) for name in ("a.pt", "b.pt"))
	assert [entry["iter"] for entry in first["train_log"]] == [0, 10, 20]
	assert first["state_dict"].keys() == second["state_dict"].keys()
	for key, value in first["state_dict"].items():
		assert torch.equal(value, second["state_dict"][key]), key
	sample = [tifffile.imread(path / "slice_6.tif")[28:68, 24:72] for path in (even, odd)]
	assert first["scale"] == pytest.approx(float(np.std(np.concatenate(sample), dtype=np.float64)), rel=1e-6)
	params = first["params"]
	assert params["z_range"] == [1, 11] and params["crop"] == [8, 88, 0, 96] and params["shape"] == [SIZE, SIZE]
	assert (params["first_slice"], params["last_slice"]) == ("slice_1.tif", "slice_10.tif")
	assert params["warmup_fraction"] == pytest.approx(0.1) and params["device"] == "cpu"


def test_train_checks_the_checkpoint_path_before_training(stacks, tmp_path):
	pytest.importorskip("torch")
	_, _, even, odd = stacks
	blocker = tmp_path / "blocker"
	blocker.write_text("")

	result = CliRunner().invoke(n2i_train, ["--even", str(even), "--odd", str(odd), "--out", str(blocker / "m.pt"),
											"--patch", "48", "--features", FEATURES, "--device", "cpu"])

	assert result.exit_code != 0 and "cannot write the checkpoint" in result.output
	assert "iter 0/" not in result.output


def test_load_checkpoint_rejects_foreign_newer_and_incomplete_files(tmp_path):
	torch = pytest.importorskip("torch")
	cases = {
		"foreign": ({"format": "something.else"}, "is not an n2i-train checkpoint"),
		"newer": ({"format": common.CHECKPOINT_FORMAT, "version": common.CHECKPOINT_VERSION + 1}, "newer mctutil"),
		"incomplete": ({"format": common.CHECKPOINT_FORMAT, "version": 1, "arch": {"features": []}, "ctx": 1},
						"incomplete n2i-train checkpoint"),
	}
	(tmp_path / "text.pt").write_text("not a checkpoint")
	with pytest.raises(click.ClickException, match="is not an n2i-train checkpoint"):
		common.load_checkpoint(torch, tmp_path / "text.pt")
	for name, (content, message) in cases.items():
		torch.save(content, tmp_path / f"{name}.pt")
		with pytest.raises(click.ClickException, match=message):
			common.load_checkpoint(torch, tmp_path / f"{name}.pt")


def test_select_device_rejects_missing_gpus():
	torch = pytest.importorskip("torch")

	assert common.select_device(torch, "cpu").type == "cpu"
	with pytest.raises(click.BadParameter, match="not a torch device"):
		common.select_device(torch, "gpu0")
	message = "CUDA device\\(s\\) visible" if torch.cuda.is_available() else "is_available"
	with pytest.raises(click.ClickException, match=message):
		common.select_device(torch, f"cuda:{torch.cuda.device_count()}")


@pytest.fixture(scope="module")
def trained(stacks):
	torch = pytest.importorskip("torch")
	root, _, even, odd = stacks
	model = root / "models" / "n2i.pt"
	invoke(n2i_train, ["--even", even, "--odd", odd, "--out", model, "--iters", ITERS, "--ctx", 1, "--patch", 48,
						"--batch", 8, "--val-slices", 4, "--val-every", 50, "--features", FEATURES, "--seed", 3])
	return model, torch.load(model, map_location="cpu", weights_only=True)


def test_training_lowers_validation_loss_and_records_the_model(stacks, trained):
	_, _, even, odd = stacks
	model, checkpoint = trained
	history = checkpoint["train_log"]

	assert [entry["iter"] for entry in history] == [0, 50, 100, 150, 200]
	assert history[0]["train_loss"] is None and all(entry["train_loss"] > 0 for entry in history[1:])
	assert history[-1]["val_loss"] < 0.5 * history[0]["val_loss"]
	assert checkpoint["format"] == common.CHECKPOINT_FORMAT and checkpoint["ctx"] == 1
	assert checkpoint["arch"] == {"name": "unet2.5d", "in_channels": 3, "features": [16, 32, 64, 128],
									"out_channels": 1}
	sample = [tifffile.imread(path / "slice_6.tif")[24:72, 24:72] for path in (even, odd)]
	assert checkpoint["scale"] == pytest.approx(float(np.std(np.concatenate(sample), dtype=np.float64)), rel=1e-6)
	assert checkpoint["params"]["z_range"] == [0, SLICES] and checkpoint["params"]["iters"] == ITERS
	assert not list(model.parent.glob(".*.part"))


@pytest.fixture(scope="module")
def denoised(stacks, trained):
	root, _, even, _ = stacks
	output = root / "denoised"
	invoke(n2i_apply, ["--model", trained[0], "--input", even, "--output", output] + TILES)
	return output


def test_apply_writes_each_slice_under_its_name_in_input_units(stacks, denoised):
	_, truth, even, _ = stacks
	names = [f"slice_{position}.tif" for position in range(SLICES)]

	assert slice_names(denoised) == sorted(names)
	result = read_stack(denoised, names)
	assert result.dtype == np.float32 and result.shape == truth.shape
	assert np.isfinite(result).all()
	noisy_error = np.mean((read_stack(even, names) - truth) ** 2)
	assert np.mean((result - truth) ** 2) < 0.25 * noisy_error
	assert abs(result.mean() - truth.mean()) < 0.05


def test_apply_tiles_match_one_whole_slice_tile_exactly_at_odd_sizes(trained, tmp_path):
	"""Aligned tiles with ``--overlap`` at the network's context radius reproduce a whole-slice pass bit for bit.

	Runs on the CPU without oneDNN, whose convolution kernels round differently for different tile shapes
	(about 1e-7 here); misaligned tiles differ by up to 1e-3 inside the slice and more at its far edges.
	"""
	torch = pytest.importorskip("torch")
	rng = np.random.default_rng(11)
	volume = (phantom(3, 210)[:, :203, :181] + SIGMA * rng.standard_normal((3, 203, 181))).astype(np.float32)
	volume[1, 100, 90], volume[2, 5, 170] = np.nan, np.inf
	source = write_stack(tmp_path / "odd_size", volume)
	common_arguments = ["--model", trained[0], "--input", source, "--device", "cpu"]
	names = slice_names(source)

	with torch.backends.mkldnn.flags(enabled=False):
		whole = invoke(n2i_apply, common_arguments + ["--output", tmp_path / "whole", "--tile", 256, "--overlap", 64])
		tiled = invoke(n2i_apply, common_arguments + ["--output", tmp_path / "tiled", "--tile", 120,
														"--overlap", CONTEXT])

	assert "in 1 x 1 tile(s)" in whole.output and "in 6 x 5 tile(s)" in tiled.output
	assert "context radius" not in tiled.output
	assert "2 non-finite input value(s) set to 0" in tiled.output
	expected = read_stack(tmp_path / "whole", names)
	assert np.isfinite(expected).all()
	np.testing.assert_array_equal(read_stack(tmp_path / "tiled", names), expected)


def test_apply_strips_match_one_whole_slice_tile_exactly(trained, tmp_path):
	"""``--strips`` tiles span the full width, ``--tile`` rows high, and reproduce a whole-slice pass bit for bit."""
	torch = pytest.importorskip("torch")
	rng = np.random.default_rng(12)
	volume = (phantom(3, 210)[:, :203, :181] + SIGMA * rng.standard_normal((3, 203, 181))).astype(np.float32)
	source = write_stack(tmp_path / "odd_size", volume)
	common_arguments = ["--model", trained[0], "--input", source, "--device", "cpu"]

	with torch.backends.mkldnn.flags(enabled=False):
		whole = invoke(n2i_apply, common_arguments + ["--output", tmp_path / "whole", "--tile", 256, "--overlap", 64])
		strips = invoke(n2i_apply, common_arguments + ["--output", tmp_path / "strips", "--tile", 120, "--strips",
														"--overlap", CONTEXT])

	assert "in 1 x 1 tile(s)" in whole.output and "in 6 x 1 tile(s)" in strips.output
	names = slice_names(source)
	np.testing.assert_array_equal(read_stack(tmp_path / "strips", names), read_stack(tmp_path / "whole", names))


def test_apply_uint16_window_maps_the_float_output_exactly(stacks, trained, denoised, tmp_path):
	_, _, even, _ = stacks
	output = tmp_path / "u16"

	invoke(n2i_apply, ["--model", trained[0], "--input", even, "--output", output, "--dtype", "uint16",
						"--window", "-0.5,1.5"] + TILES)

	for position in range(SLICES):
		name = f"slice_{position}.tif"
		mapped = tifffile.imread(output / name)
		assert mapped.dtype == np.uint16
		np.testing.assert_array_equal(mapped, common.window_to_uint16(tifffile.imread(denoised / name), -0.5, 1.5))


def test_apply_replicates_edge_slices_as_context(stacks, trained, denoised, tmp_path):
	_, _, even, _ = stacks
	names = [f"slice_{position}.tif" for position in range(SLICES)]
	volume = read_stack(even, names)
	padded = write_stack(tmp_path / "padded", np.concatenate([volume[:1], volume, volume[-1:]]),
							[f"p{position:02d}.tif" for position in range(SLICES + 2)])
	output = tmp_path / "padded_out"

	invoke(n2i_apply, ["--model", trained[0], "--input", padded, "--output", output, "--z-range", f"1:{SLICES + 1}"]
			+ TILES)

	assert slice_names(output) == [f"p{position:02d}.tif" for position in range(1, SLICES + 1)]
	np.testing.assert_array_equal(read_stack(output, [f"p{position:02d}.tif" for position in range(1, SLICES + 1)]),
									read_stack(denoised, names))


def test_apply_z_range_reads_real_neighbours_and_resumes(stacks, trained, denoised, tmp_path):
	_, _, even, _ = stacks
	output = tmp_path / "part"
	arguments = ["--model", trained[0], "--input", even, "--output", output, "--z-range", "3:6"] + TILES

	first = invoke(n2i_apply, arguments)
	names = ["slice_3.tif", "slice_4.tif", "slice_5.tif"]
	assert slice_names(output) == names
	assert "--overlap 16 is below the 51 px context radius" in first.output
	np.testing.assert_array_equal(read_stack(output, names), read_stack(denoised, names))
	tifffile.imwrite(output / "slice_4.tif", np.zeros((SIZE, SIZE), np.float32))

	resumed = invoke(n2i_apply, arguments)
	assert "0 slice(s) to write, 3 kept" in resumed.output
	assert not tifffile.imread(output / "slice_4.tif").any()
	invoke(n2i_apply, arguments + ["--overwrite"])
	np.testing.assert_array_equal(read_stack(output, names), read_stack(denoised, names))


def test_apply_refuses_to_resume_outputs_made_with_other_settings(stacks, trained, tmp_path):
	torch = pytest.importorskip("torch")
	_, _, even, odd = stacks
	output = tmp_path / "out"
	arguments = ["--model", trained[0], "--input", even, "--output", output, "--z-range", "3:5"] + TILES
	invoke(n2i_apply, arguments)
	record = json.loads((output / RECORD_NAME).read_text())
	assert record == {"model_sha256": hashlib.sha256(trained[0].read_bytes()).hexdigest(),
						"input": str(even.resolve()), "dtype": "float32", "window": None}
	retrained = tmp_path / "retrained.pt"
	torch.save({**trained[1], "scale": 2 * trained[1]["scale"]}, retrained)
	runner = CliRunner()

	def refused(extra, replace=()):
		changed = [str(item) for item in arguments + extra]
		for old, new in replace:
			changed[changed.index(str(old))] = str(new)
		result = runner.invoke(n2i_apply, changed)
		assert result.exit_code != 0
		return result.output

	assert "different dtype, window" in refused(["--dtype", "uint16", "--window", "0,1"])
	assert "different model_sha256" in refused([], [(trained[0], retrained)])
	assert "different input" in refused(["--z-range", "6:7"], [(even, odd)])
	assert "different dtype, window" in refused(["--dry-run", "--dtype", "uint16", "--window", "0,1"])
	(output / RECORD_NAME).unlink()
	assert f"2 of the requested slice(s) but no {RECORD_NAME}" in refused([])
	invoke(n2i_apply, arguments + ["--dtype", "uint16", "--window", "0,1", "--overwrite"])
	assert json.loads((output / RECORD_NAME).read_text())["window"] == [0.0, 1.0]
	assert tifffile.imread(output / "slice_3.tif").dtype == np.uint16


def test_default_unet_keeps_the_slice_shape_and_float32_output():
	torch = pytest.importorskip("torch")
	from mctutil.denoise import n2i, unet

	net = unet.build(unet.architecture(2, unet.DEFAULT_FEATURES)).eval()
	tile = torch.zeros((1, 5, 40, 52))
	with torch.no_grad():
		output = net(n2i.pad_to_multiple(tile, net.multiple))

	assert net.multiple == 8
	assert tuple(output.shape) == (1, 1, 40, 56) and output.dtype == torch.float32


def test_folded_network_matches_the_trained_network_in_float32():
	torch = pytest.importorskip("torch")
	from mctutil.denoise import unet

	torch.manual_seed(0)
	net = unet.UNet(3, (8, 16))
	for layer in net.modules():
		if isinstance(layer, torch.nn.BatchNorm2d):
			layer.running_mean.uniform_(-0.5, 0.5)
			layer.running_var.uniform_(0.5, 2.0)
			layer.weight.data.uniform_(0.5, 1.5)
			layer.bias.data.uniform_(-0.2, 0.2)
	net.eval()
	folded = unet.fold_batchnorm(net)
	tile = torch.randn((2, 3, 24, 32))
	with torch.no_grad():
		expected, actual = net(tile), folded(tile)

	assert not any(isinstance(layer, torch.nn.BatchNorm2d) for layer in folded.modules())
	assert any(isinstance(layer, torch.nn.BatchNorm2d) for layer in net.modules())
	assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_inference_network_runs_uncompiled_when_compilation_fails(monkeypatch):
	torch = pytest.importorskip("torch")
	from mctutil.denoise import n2i, unet

	def broken(_tile):
		raise RuntimeError("Failed to find C compiler.")

	monkeypatch.setattr(n2i.torch, "compile", lambda net: broken)
	net = unet.UNet(1, (4, 8)).eval()
	network = n2i.InferenceNetwork(net, compile_network=True)
	tile = torch.randn((1, 1, 16, 16))
	with torch.no_grad():
		first, second = network(tile), network(tile)

	assert network.compiled is None and network.multiple == net.multiple
	assert torch.equal(first, net(tile).detach()) and torch.equal(second, first)


def test_non_finite_tiles_are_redone_on_the_uncompiled_network():
	torch = pytest.importorskip("torch")
	from mctutil.denoise import common, n2i

	class Overflowing:
		"""Infinite under the (compiled, reduced-precision) call, finite from ``eager``."""
		multiple = 1

		def __call__(self, tile):
			return torch.full_like(tile[:, :1], float("inf"))

		def eager(self, tile):
			return tile[:, :1] * 2

	planes = [torch.arange(64, dtype=torch.float32).reshape(8, 8)]
	plans = tuple(common.axis_plan(8, 8, 0) for _ in range(2))
	result = n2i.denoise_planes(Overflowing(), planes, plans, 0.5, torch.device("cpu"))

	assert np.array_equal(result, np.arange(64, dtype=np.float32).reshape(8, 8))
