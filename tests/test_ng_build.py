"""Exercise ng build against the original neuroglancer-scripts conversion."""

import gzip
import json

from click.testing import CliRunner
from neuroglancer_scripts.scripts.compute_scales import compute_scales
from neuroglancer_scripts.scripts.generate_scales_info import generate_scales_info
from neuroglancer_scripts.scripts.slices_to_precomputed import slices_to_raw_chunks
import numpy as np
import pytest
import tifffile

from mctutil.ng import build
from mctutil.transform.ng import neuroglance


def _paths(tmp_path, source):
	input_dir = tmp_path / "slices"
	input_dir.mkdir()
	paths = []
	for i, plane in enumerate(source):
		path = input_dir / f"slice_{i}.tif"
		tifffile.imwrite(path, plane, photometric="rgb" if plane.ndim == 3 else "minisblack")
		paths.append(path)
	return paths


def _args(tmp_path):
	return [
		"-c", "8", "-r", "637", "-i", str(tmp_path / "slices"),
		"-m", str(tmp_path / "metadata.json"), "-o", str(tmp_path / "volume"),
	]


@pytest.mark.parametrize("kind, workers", [("image", 3), ("rgb", 1), ("segmentation", 2), ("float", 2)])
def test_ng_build_matches_serial_reference_across_scales(tmp_path, kind, workers):
	# Non-square planes and partial chunks exercise every axis and multiple Z slabs.
	src = np.arange(17 * 21 * 35, dtype=np.uint16).reshape(17, 21, 35)
	args = _args(tmp_path) + ["--workers", str(workers)]
	if kind == "segmentation":
		src %= 9
		args.append("--segmentation")
	elif kind == "rgb":
		src = np.stack((src, src + 5, src + 11), axis=-1).astype(np.uint8)
		args += ["--channel-count", "3", "--strip-gz", "--compress-info"]
	elif kind == "float":
		src = src.astype(np.float32) / 123
	paths = _paths(tmp_path, src)
	result = CliRunner().invoke(neuroglance, args, catch_exceptions=False)
	assert result.exit_code == 0, result.output

	expected = tmp_path / "expected"
	generate_scales_info(tmp_path / "metadata.json", str(expected), 8)
	slices_to_raw_chunks([paths], str(expected), "RAS", options={"flat": True})
	compute_scales(str(expected), "majority" if kind == "segmentation" else "average", options={"flat": True})

	actual = tmp_path / "volume"
	info = (actual / "info").read_bytes()
	if kind == "rgb":
		info = gzip.decompress(info)
	assert json.loads(info) == json.loads((expected / "info").read_bytes())
	assert len(json.loads(info)["scales"]) >= 3
	expected_paths = {p.relative_to(expected) for p in expected.glob("*/*.gz")}
	output_paths = {p.relative_to(actual) for p in actual.glob("*/*")}
	assert output_paths == {p.with_suffix("") if kind == "rgb" else p for p in expected_paths}
	for name in expected_paths:
		target = actual / (name.with_suffix("") if kind == "rgb" else name)
		assert gzip.decompress(target.read_bytes()) == gzip.decompress((expected / name).read_bytes())


def test_ng_build_reports_writer_failure_before_reading_next_level(tmp_path, monkeypatch):
	_paths(tmp_path, np.zeros((1, 9, 19), dtype=np.uint16))

	def fail(*args, **kwargs):
		raise OSError("chunk write failed")

	monkeypatch.setattr(build.imagecodecs, "gzip_encode", fail)
	monkeypatch.setattr(build, "write_pyramid", lambda *_: pytest.fail("read an incomplete level"))
	result = CliRunner().invoke(neuroglance, _args(tmp_path) + ["--strip-gz", "--compress-info"])
	assert isinstance(result.exception, OSError)
	assert str(result.exception) == "chunk write failed"
	assert json.loads((tmp_path / "volume" / "info").read_bytes())["data_type"] == "uint16"
