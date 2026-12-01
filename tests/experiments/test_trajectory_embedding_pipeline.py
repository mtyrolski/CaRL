"""Integration and contract checks; test vectors are not research results."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from carl.icl.trajectory_embeddings.cli import main
from carl.icl.trajectory_embeddings.encoder import ClipstralEncoder, unit_vectors
from carl.icl.trajectory_embeddings.experiment import build_plan, execute_plan, load_records, verify_run


def records(tmp_path: Path) -> list[dict]:
    image = tmp_path / "frame.png"
    Image.new("RGB", (56, 28), "red").save(image)
    return [{"record_id": f"r{i}", "domain": "craftax", "trajectory_id": "t", "step": i,
             "observation": f"T:{i + 123} inventory wood:{i}", "image": str(image),
             "instruction": text, "metadata": {}} for i, text in enumerate(("Collect wood", "Collect wood", "Craft tools", "Find stone"))]


class TestEncoder:
    __test__ = False
    identity = {"test_double": True, "dimension": 1024}

    def __init__(self) -> None:
        self.calls = 0

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return unit_vectors(np.array([np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)).normal(size=1024) for text in texts]))

    def encode_images(self, images: list[str]) -> np.ndarray:
        return self.encode_texts(images)


def test_plan_has_one_rule_anchor_and_masks_model_clock_only(tmp_path):
    source = records(tmp_path)
    plan = build_plan(source, {"craftax": "Survive and progress"})
    assert plan["condition_counts"]["rules_text"] == 1
    row = next(row for row in plan["rows"] if row["condition"] == "observation_text")
    assert "T:[omitted]" in row["input_text"] and "T:123" in row["observation"]
    assert plan["clock_redactions"] == 4
    control = build_plan(source, {}, conditions=["observation_text"], keep_observation_clock=True)
    assert "T:123" in control["rows"][0]["input_text"]


def test_shuffle_is_seeded_same_domain_and_excludes_equal_instruction(tmp_path):
    source = records(tmp_path)
    plan = build_plan(source, {}, seed=3)
    assert plan == build_plan(source, {}, seed=3)
    by_id = {row["record_id"]: row for row in source}
    for row in plan["rows"]:
        if "shuffled_instruction" in row["condition"]:
            other = by_id[row["shuffled_source_record_id"]]
            assert other["instruction"] != row["instruction"]
            assert other["domain"] == row["domain"]
    constant = [{**row, "instruction": "Same instruction"} for row in source]
    plan = build_plan(constant, {})
    assert plan["omitted"]["image_shuffled_instruction_fusion"] == 4


def test_absent_modalities_are_omitted_and_bad_conditions_rejected(tmp_path):
    source = [{**row, "image": None, "instruction": None} for row in records(tmp_path)]
    plan = build_plan(source, {})
    assert set(plan["condition_counts"]) == {"observation_text"}
    with pytest.raises(ValueError, match="conditions"):
        build_plan(source, {}, conditions=["bogus"])
    with pytest.raises(ValueError, match="fusion_weight"):
        build_plan(source, {}, fusion_weight=1.1)


def test_image_bytes_change_plan_signature(tmp_path):
    source = records(tmp_path)
    before = build_plan(source, {})
    Image.new("RGB", (56, 28), "blue").save(source[0]["image"])
    assert build_plan(source, {})["signature"] != before["signature"]


def test_complete_run_resumes_without_encoding_and_detects_tampering(tmp_path):
    plan = build_plan(records(tmp_path), {"craftax": "Survive"})
    encoder = TestEncoder()
    output = tmp_path / "run"
    result = execute_plan(plan, encoder, output)
    assert result["complete"]
    values, rows = verify_run(output)
    assert values.shape == (len(rows), 1024)
    assert np.allclose(np.linalg.norm(values, axis=1), 1)
    calls = encoder.calls
    execute_plan(plan, encoder, output)
    assert encoder.calls == calls
    with (output / "rows.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_run(output)


def test_changed_recipe_and_incomplete_run_are_not_silently_analysed(tmp_path):
    source = records(tmp_path)
    output = tmp_path / "run"
    execute_plan(build_plan(source, {}), TestEncoder(), output)
    with pytest.raises(ValueError, match="different recipe"):
        execute_plan(build_plan(source, {}, seed=7), TestEncoder(), output)
    manifest = json.loads((output / "run.json").read_text())
    manifest["complete"] = False
    (output / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        verify_run(output)


def test_preparation_dry_run_and_analysis_cli_integration(tmp_path):
    output = tmp_path / "prepared"
    main(["prepare", "--source", "configs/icl/trajectory_embeddings/example.json", "--output", str(output)])
    prepared = output / "records.jsonl"
    loaded = load_records([prepared])
    assert len(loaded) == 4 and all(Path(row["image"]).is_file() for row in loaded)
    preview = tmp_path / "preview"
    main(["run", "--input", str(prepared), "--output", str(preview), "--dry-run"])
    assert (preview / "preview.json").is_file() and not (preview / "embeddings.npy").exists()
    run = tmp_path / "run"
    execute_plan(build_plan(loaded, {}, conditions=["image", "instruction_text"]), TestEncoder(), run)
    main(["analyse", "--input", str(run)])
    assert (run / "analysis" / "index.html").is_file()
    assert (run / "analysis" / "trajectories.png").is_file()


def test_preview_does_not_import_torch_and_repeated_inputs_rejected(tmp_path):
    output = tmp_path / "prepared"
    main(["prepare", "--source", "configs/icl/trajectory_embeddings/example.json", "--output", str(output)])
    path = output / "records.jsonl"
    code = "import sys; from carl.icl.trajectory_embeddings.cli import main; main(sys.argv[1:]); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, "embed", "--input", str(path), "--output", str(tmp_path / "preview"), "--dry-run"], check=True, capture_output=True, text=True)
    with pytest.raises(ValueError, match="Duplicate"):
        load_records([path, path])


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.shape = self.value.shape

    def to(self, *args, **kwargs):
        return self

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def test_encoder_calls_pinned_dual_tower_contract_and_rejects_long_text(tmp_path):
    encoder = object.__new__(ClipstralEncoder)
    encoder.torch = SimpleNamespace(inference_mode=nullcontext)
    encoder.device, encoder.dtype, encoder.max_text_tokens = "cpu", "float32", 4
    seen = []

    def text_features(ids, mask):
        seen.append(("text", ids.shape, mask.shape))
        return Tensor(np.ones((ids.shape[0], 1024)))

    def image_features(pixels):
        assert isinstance(pixels, list)
        seen.append(("image", len(pixels)))
        return Tensor(np.ones((len(pixels), 1024)))

    encoder.model = SimpleNamespace(get_text_features=text_features, get_image_features=image_features)

    def tokenize(items, **kwargs):
        assert kwargs["truncation"] is False
        return SimpleNamespace(input_ids=Tensor(np.ones((len(items), 3))), attention_mask=Tensor(np.ones((len(items), 3))))

    encoder.tokenizer = tokenize
    encoder.processor = lambda images: {"pixel_values": [Tensor(np.ones((3, 28, 56))) for _ in images]}
    image = records(tmp_path)[0]["image"]
    assert encoder._infer("text", ["a", "b"]).shape == (2, 1024)
    assert encoder._infer("image", [image]).shape == (1, 1024)
    assert seen == [("text", (2, 3), (2, 3)), ("image", 1)]
    encoder.max_text_tokens = 2
    with pytest.raises(ValueError, match="exceeds"):
        encoder._infer("text", ["a"])


def test_encoder_cache_deduplicates_and_is_content_sensitive(tmp_path):
    encoder = object.__new__(ClipstralEncoder)
    encoder.cache_dir, encoder.batch_size = tmp_path / "cache", 2
    encoder.identity = {"test_double": True}
    encoder.cache_hits, encoder.computed = 0, 0
    calls = []

    def infer(modality, items):
        calls.append((modality, list(items)))
        return unit_vectors(np.ones((len(items), 1024)))

    encoder._infer = infer
    first = encoder.encode_texts(["a", "a", "b"])
    assert calls == [("text", ["a", "b"])]
    assert np.array_equal(first, encoder.encode_texts(["a", "a", "b"])) and len(calls) == 1
    image = Path(records(tmp_path)[0]["image"])
    before = encoder._cache_path("image", str(image))
    Image.new("RGB", (56, 28), "blue").save(image)
    assert encoder._cache_path("image", str(image)) != before
    path = encoder._cache_path("text", "a")
    np.save(path, np.zeros(1024))
    with pytest.raises(ValueError, match="Invalid cached"):
        encoder.encode_texts(["a"])
