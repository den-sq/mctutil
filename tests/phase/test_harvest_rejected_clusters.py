"""harvest_material_table leaves clusters below the air cluster out of the table."""
import numpy as np
import pytest

import mctutil.phase.phase_tomo as pt

E, PIX, ZS = 20.0, 1e-6, [0.03, 0.05]
AIR, ARTEFACT = (-0.8, -3e-11), (-178.0, -8.3e-9)


def _harvest(monkeypatch, clusters, n_materials, **kwargs):
	"""Run the harvest with retrieval and FBP stubbed and extract_material_points returning clusters[n]."""
	calls = []

	def points(_mu, _dl, n):
		calls.append(n)
		if n not in clusters:
			raise ValueError(f"found only fewer separable histogram peaks (requested {n})")
		c = np.array(sorted(clusters[n]))
		return dict(centroids=c, cov=[np.eye(2)] * len(c), fractions=np.full(len(c), 1.0 / len(c)))

	monkeypatch.setattr(pt, "retrieve_phase", lambda P, *a, **k: dict(mu_proj=P[0], delta_proj=P[0]))
	monkeypatch.setattr(pt, "fbp", lambda s, a, p, device="cpu": np.zeros((s.shape[1], s.shape[1])))
	monkeypatch.setattr(pt, "extract_material_points", points)
	out = pt.harvest_material_table(np.ones((2, 4, 8, 16)), E, PIX, ZS, np.arange(4) * 45.0, n_materials,
									rows=[3], slope=1e-9, **kwargs)
	return out, calls


def test_without_artefacts_the_table_is_unchanged(monkeypatch):
	out, calls = _harvest(monkeypatch, {3: [AIR, (56.0, 1.6e-9), (266.0, 9.8e-9)]}, 2)
	assert calls == [3]
	assert np.allclose(out["mu"], [56.8, 266.8])
	assert out["provenance"]["rejected_clusters"].shape == (0, 2)


def test_a_cluster_below_air_is_rejected_and_replaced(monkeypatch):
	clusters = {
		4: [ARTEFACT, AIR, (185.0, 6.9e-9), (642.0, 2.2e-8)],
		5: [ARTEFACT, AIR, (56.4, 1.6e-9), (265.7, 9.8e-9), (679.5, 2.3e-8)],
	}
	out, calls = _harvest(monkeypatch, clusters, 3)
	assert calls == [4, 5]
	assert np.allclose(out["mu"], [57.2, 266.5, 680.3])
	assert np.allclose(out["air_point"], AIR)
	assert np.allclose(out["provenance"]["rejected_clusters"], [ARTEFACT])
	assert len(out["cov"]) == len(out["fractions"]) == 3


def test_more_artefacts_than_allowed_raise(monkeypatch):
	clusters = {
		3: [ARTEFACT, AIR, (56.0, 1.6e-9)],
		4: [(-300.0, -1e-8), ARTEFACT, AIR, (56.0, 1.6e-9)],
	}
	with pytest.raises(ValueError, match="exceed max_rejected_clusters=1"):
		_harvest(monkeypatch, clusters, 2, max_rejected_clusters=1)


def test_an_unstable_cluster_set_raises(monkeypatch):
	clusters = {
		3: [ARTEFACT, AIR, (56.0, 1.6e-9)],
		4: [AIR, (56.0, 1.6e-9), (266.0, 9.8e-9), (680.0, 2.3e-8)],
	}
	with pytest.raises(ValueError, match="unstable"):
		_harvest(monkeypatch, clusters, 2)
