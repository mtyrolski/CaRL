"""Synthetic geometry checks; these fixtures are never reported as model evidence."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from carl.icl.trajectory_embeddings.analysis import _alignment, _pairs, _rng, _temporal, analyse_embeddings


def records(n, *, domain="synthetic", trajectory="arc", condition="observation_text", modality="text"):
    return [{"record_id": f"{domain}/{trajectory}/{condition}/{i}", "domain": domain,
             "trajectory_id": trajectory, "step": i, "condition": condition, "modality": modality} for i in range(n)]


def arc(n=20):
    angles = np.linspace(0, 1, n)
    return np.column_stack((np.cos(angles), np.sin(angles), np.zeros(n)))


def test_pooled_basis_keeps_condition_offsets_and_is_rotation_invariant(tmp_path: Path):
    angles = np.r_[np.linspace(-1.1, -0.9, 4), np.linspace(0.9, 1.1, 4)]
    values = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(8)))
    rows = records(4, condition="left") + records(4, condition="right")
    result = analyse_embeddings(values, rows, tmp_path / "original")
    original = np.load(tmp_path / "original" / "pca.npz")
    np.testing.assert_allclose(original["coordinates"], (values - original["mean"]) @ original["components"].T)
    assert np.linalg.norm(original["coordinates"][:4].mean(0) - original["coordinates"][4:].mean(0)) > 1.5
    rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    analyse_embeddings(values @ rotation, rows, tmp_path / "rotated")
    rotated = np.load(tmp_path / "rotated" / "pca.npz")
    np.testing.assert_allclose(original["coordinates"] @ original["coordinates"].T,
                               rotated["coordinates"] @ rotated["coordinates"].T, atol=1e-12)
    assert sum(result["pca"]["explained_variance_ratio"]) == pytest.approx(1)


def test_metrics_use_original_space_and_artifacts_are_self_contained(tmp_path: Path):
    rows = records(5)
    rows[0]["instruction"] = "</script><script>throw new Error('injected')</script>"
    summary = analyse_embeddings(np.eye(5), rows, tmp_path)
    diagnostics = summary["temporal_groups"][0]["diagnostics"]
    assert diagnostics["adjacent_cosine_mean"] == pytest.approx(0)
    assert diagnostics["distant_cosine_mean"] == pytest.approx(0)
    assert diagnostics["lag_distance_spearman"] is None
    assert set(summary["artifacts"]) == {p.name for p in tmp_path.iterdir()}
    html = (tmp_path / "index.html").read_text()
    assert "<script src=" not in html
    assert "<script>throw new Error" not in html
    payload = html.split('<script id="embedding-data" type="application/json">')[1].split("</script>")[0]
    data = json.loads(payload)
    assert data["points"][0]["instruction"] == rows[0]["instruction"]
    assert len(data["paths"]) == 1
    assert np.load(tmp_path / "pca.npz")["coordinates"].shape == (5, 2)


def test_group_boundaries_and_temporal_order_survive_interleaving(tmp_path: Path):
    rows = records(5, trajectory="a") + records(5, trajectory="b")
    rows += records(5, trajectory="a", condition="instruction_text") + records(5, domain="other", trajectory="a")
    values = np.tile(arc(5), (4, 1))
    permutation = np.random.default_rng(7).permutation(len(rows))
    shuffled_rows = [rows[i] for i in permutation]
    summary = analyse_embeddings(values[permutation], shuffled_rows, tmp_path, max_pairs=6)
    assert len(summary["temporal_groups"]) == 4
    for group in summary["temporal_groups"]:
        selected = [shuffled_rows[i] for i in group["indices"]]
        assert [row["step"] for row in selected] == list(range(5))
        for field in ("domain", "condition", "trajectory_id"):
            assert {row[field] for row in selected} == {group[field]}
        assert group["diagnostics"]["adjacent_pair_count"] == 4
        assert group["diagnostics"]["adjacent_cosine_mean"] == pytest.approx(np.cos(0.25))


def test_ordered_arc_exceeds_seeded_shuffled_order_and_sampling_is_repeatable():
    values, steps, positions = arc(), np.arange(20, dtype=float), np.arange(20)
    result = _temporal(values, steps, positions, _rng(0, ("arc",)), 50)
    assert result == _temporal(values, steps, positions, _rng(0, ("arc",)), 50)
    assert result["pair_count"] == 50
    assert result["adjacent_cosine_mean"] > result["distant_cosine_mean"]
    assert result["lag_distance_spearman"] > 0.99
    assert result["nearest_neighbour"]["adjacent_fraction"] == pytest.approx(1)
    assert result["shuffled_order"]["nearest_neighbour"]["adjacent_fraction"] < 0.5
    assert abs(result["shuffled_order"]["lag_distance_spearman"]) < 0.8


def test_constant_vectors_are_undefined_and_nearest_neighbour_ties_are_not_cherry_picked(tmp_path: Path):
    result = analyse_embeddings(np.tile([1.0, 0.0], (4, 1)), records(4), tmp_path)
    diagnostics = result["temporal_groups"][0]["diagnostics"]
    assert diagnostics["lag_distance_spearman"] is None
    assert diagnostics["shuffled_order"]["lag_distance_spearman"] is None
    assert diagnostics["near_identical_adjacent_fraction"] == pytest.approx(1)
    assert diagnostics["nearest_neighbour"]["adjacent_fraction"] == pytest.approx(0.5)
    assert diagnostics["nearest_neighbour"]["tie_fraction"] == pytest.approx(1)
    assert any("near-identical" in warning for warning in result["warnings"])
    assert "NaN" not in (tmp_path / "metrics.json").read_text()


def test_zero_vectors_and_singletons_do_not_become_valid_cosine_measurements(tmp_path: Path):
    result = analyse_embeddings(np.array([[0.0, 0.0], [1.0, 0.0]]), records(2), tmp_path)
    assert result["valid_vectors"] == 1
    coordinates = np.load(tmp_path / "pca.npz")["coordinates"]
    assert np.isnan(coordinates[0]).all()
    assert np.isfinite(coordinates[1]).all()
    diagnostics = result["temporal_groups"][0]["diagnostics"]
    assert diagnostics["adjacent_pair_count"] == 0
    assert diagnostics["nearest_neighbour"]["adjacent_fraction"] is None
    assert diagnostics["lag_distance_spearman"] is None
    for filename in ("metrics.json", "index.html"):
        assert "NaN" not in (tmp_path / filename).read_text()


def test_duplicate_steps_disable_ambiguous_paths_and_temporal_diagnostics(tmp_path: Path):
    rows = records(3)
    rows[1]["step"] = 0
    summary = analyse_embeddings(arc(3), rows, tmp_path)
    assert summary["temporal_groups"][0]["duplicate_steps"] == 1
    assert summary["temporal_groups"][0]["diagnostics"] is None
    assert any("repeated step" in warning for warning in summary["warnings"])


def test_alignment_excludes_identical_instruction_groups_and_fused_vectors():
    images = records(2, condition="image", modality="image")
    texts = records(2, condition="instruction_text")
    fused = records(2, condition="image_instruction_fusion", modality="image_text_late_fusion")
    for group in (images, texts, fused):
        for row, instruction in zip(group, ("go east", "go west")):
            row["instruction"] = instruction
    rows = images + texts + fused
    values = np.tile([[1.0, 0.0], [-1.0, 0.0]], (3, 1))
    alignment = _alignment(values, rows, np.ones(6, dtype=bool), 0, 100)
    assert len(alignment) == 1
    assert alignment[0]["pair_count"] == 2
    assert alignment[0]["paired_cosine_gap"] == pytest.approx(2)
    for row in rows:
        row["instruction"] = "follow the game rules"
    generic = _alignment(values, rows, np.ones(6, dtype=bool), 0, 100)
    assert generic[0]["pair_count"] == 0
    assert generic[0]["distinct_instruction_groups"] == 1
    assert generic[0]["paired_cosine_gap"] is None


def test_pair_sampling_has_no_self_pairs_duplicates_or_triangle_boundary_errors():
    a, b = _pairs(9, 1000, np.random.default_rng(0))
    assert set(zip(a, b)) == set(combinations(range(9), 2))
    a, b = _pairs(100000, 41, np.random.default_rng(1))
    assert len(set(zip(a, b))) == 41
    assert np.all((0 <= a) & (a < b) & (b < 100000))


@pytest.mark.parametrize("values,rows", [
    (np.empty((0, 3)), []),
    (np.ones((2, 3)), records(1)),
    (np.array([[np.nan, 1.0]]), records(1)),
    (np.ones((1, 2)), [{}]),
])
def test_invalid_inputs_fail_before_writing_artifacts(tmp_path: Path, values, rows):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        analyse_embeddings(values, rows, output)
    assert not output.exists()
