"""CPU-only data tests: real Sokoban assets, explicit fixture replay schemas."""

import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from PIL import Image

from carl.icl.boards import from_rows
from carl.icl.trajectory_embeddings.data import (
    FRAME_SELECTION_VERSION,
    extract_astra_video_frames,
    fetch_astra,
    prepare_records,
)

FIXTURE = Path(__file__).parents[1] / "fixtures/trajectory_embeddings/astra_schema.json"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def astra_source(tmp_path, complete=False, compressed=True):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    write_json(tmp_path / "meta.json", fixture["meta"])
    for i, chunk in enumerate(fixture["chunks"][:2 if complete else 1]):
        body = json.dumps(chunk, ensure_ascii=False).encode()
        (tmp_path / f"chunk_{i:03d}.json.gz").write_bytes(gzip.compress(body) if compressed else body)
    return fixture


@pytest.mark.parametrize("mapping", [False, True])
def test_joblib_renders_exact_tile_assets_and_preserves_steps(tmp_path, mapping):
    board = np.eye(7, dtype=np.uint8)[np.arange(7)[None, :]]
    states = np.stack([board, board, board])
    source = tmp_path / "states.joblib"
    joblib.dump({"source-key": states} if mapping else [states], source)
    records = prepare_records(source, "sokoban-joblib", tmp_path / "out", stride=2, trust_pickle=True)
    assert [r["step"] for r in records] == [0, 2]
    assert records[0]["observation"] == "#-.*$@+"
    assert records[0]["instruction"] is None
    assert records[0]["metadata"]["source_key"] == ("source-key" if mapping else "0")
    assert records[0]["metadata"]["transition_validation"] == "not_performed"
    image = np.asarray(Image.open(records[0]["image"]))
    assets = Path(__file__).parents[2] / "carl/environment/sokoban/surface/16x16pixels"
    names = ("wall", "floor", "box_target", "box_on_target", "box", "player", "player_on_target")
    assert image.shape == (16, 112, 3)
    for i, name in enumerate(names):
        with Image.open(assets / f"{name}.png") as tile:
            np.testing.assert_array_equal(image[:, i * 16:(i + 1) * 16], np.asarray(tile.convert("RGB")))
    repeated = prepare_records(source, "joblib", tmp_path / "out2", stride=2, trust_pickle=True)
    assert [r["record_id"] for r in repeated] == [r["record_id"] for r in records]
    assert Path(records[0]["image"]).is_absolute()
    assert set(records[0]) == {"record_id", "domain", "trajectory_id", "step", "observation",
                               "image", "instruction", "metadata"}


def test_pickle_requires_explicit_true_before_loading(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Deserialisation ran without trust")
    monkeypatch.setattr(joblib, "load", forbidden)
    with pytest.raises(ValueError, match="trust_pickle=True"):
        prepare_records(tmp_path / "missing.joblib", "auto", tmp_path, trust_pickle=False)
    with pytest.raises(ValueError, match="trust_pickle=True"):
        prepare_records(tmp_path / "missing.joblib", "auto", tmp_path, trust_pickle=1)


def test_joblib_limits_before_rendering_and_rejects_invalid_one_hot(tmp_path):
    good = from_rows(["#####", "#@$.#", "#####"])
    source = tmp_path / "states.joblib"
    joblib.dump([np.stack([good] * 5), np.stack([good] * 3)], source)
    records = prepare_records(source, "joblib", tmp_path / "out", stride=2,
                              max_steps=2, max_trajectories=1, trust_pickle=True)
    assert [r["step"] for r in records] == [0, 2]
    assert {r["trajectory_id"] for r in records} == {"trajectory_0"}
    good[0, 0] = 0
    joblib.dump([np.stack([good])], source)
    with pytest.raises(ValueError, match="one-hot"):
        prepare_records(source, "joblib", tmp_path / "bad", trust_pickle=True)


def test_generic_wrappers_sort_steps_preserve_context_and_resolve_images(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    Image.new("RGB", (5, 5), "red").save(inputs / "local.png")
    source = write_json(inputs / "data.json", {"trajectories": [
        {"id": "a", "domain": "sokoban", "instruction": "Default instruction", "metadata": {"split": "train"},
         "steps": [{"step": 5, "observation": {"position": [2, 1]}, "image_path": "local.png"},
                   {"step": 1, "obs": "first", "intent": "Per-step intent"},
                   {"step": 3, "observation": "middle"}]},
        {"trajectory_id": "b", "domain": "craftax", "steps": [{"observation": "glyphs"}]}]})
    monkeypatch.chdir(tmp_path)
    records = prepare_records(source, "json", tmp_path / "out", stride=2, max_steps=2)
    assert [(r["trajectory_id"], r["step"]) for r in records] == [("a", 1), ("a", 5), ("b", 0)]
    assert records[0]["instruction"] == "Per-step intent"
    assert records[1]["instruction"] == "Default instruction"
    assert records[0]["metadata"]["split"] == "train"
    assert records[1]["image"] == str((inputs / "local.png").resolve())
    assert json.loads(records[1]["observation"]) == {"position": [2, 1]}
    assert records[2]["image"] is None


def test_generic_jsonl_can_render_ascii_sokoban_and_keep_instruction(tmp_path):
    source = tmp_path / "demo.jsonl"
    rows = [
        {"trajectory_id": "demo", "state": ["######", "#@-$.#", "######"], "instruction": "Approach the box."},
        {"trajectory_id": "demo", "state": ["######", "#-@$.#", "######"], "instruction": "Push right."},
        {"trajectory_id": "demo", "state": ["######", "#--@*#", "######"], "instruction": None},
    ]
    source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    records = prepare_records(source, "auto", tmp_path / "out", domain="sokoban")
    assert [r["step"] for r in records] == [0, 1, 2]
    assert records[2]["observation"] == "######\n#--@*#\n######"
    assert all(Path(r["image"]).is_file() for r in records)
    assert records[0]["instruction"] == "Approach the box."


@pytest.mark.parametrize("duplicate", ["record_id", "step"])
def test_duplicate_ids_or_positions_rejected_before_sampling(tmp_path, duplicate):
    a = {"domain": "craftax", "trajectory_id": "a", "step": 0, "record_id": "one", "obs": "first"}
    b = {**a, "step": 1, "record_id": "two", "obs": "second"}
    b[duplicate] = a[duplicate]
    source = write_json(tmp_path / "records.json", [a, b])
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_records(source, "json", tmp_path, max_steps=1)


@pytest.mark.parametrize("compressed", [False, True])
def test_astra_partial_chunks_keep_real_schema_alignment(tmp_path, compressed):
    fixture = astra_source(tmp_path, compressed=compressed)
    records = prepare_records(tmp_path, "astra-craftax", tmp_path / "out")
    assert [r["step"] for r in records] == [0, 1]
    assert [r["metadata"]["tick"] for r in records] == [0, 0]
    assert records[0]["observation"] == fixture["chunks"][0][0]["obs"]
    assert records[0]["instruction"] == fixture["chunks"][0][0]["intent"]
    assert records[1]["instruction"] is None
    assert records[0]["metadata"]["memory"] == "Fixture note."
    assert not records[0]["metadata"]["source_complete"]
    assert records[0]["metadata"]["video_time_seconds"] == 0.0625
    assert records[0]["metadata"]["markers"] == [{"i": 0, "label": "Fixture start"}]
    assert records[1]["metadata"]["markers"] == []
    assert records[0]["metadata"]["video_url"] == (
        "https://roger-creus.github.io/astra-games/data/craftax-win/craftax-win.mp4")
    assert all(r["image"] is None for r in records)


def test_astra_complete_source_and_stride_preserve_original_decision_index(tmp_path):
    astra_source(tmp_path, complete=True)
    records = prepare_records(tmp_path / "meta.json", "auto", tmp_path / "out", stride=2)
    assert [r["step"] for r in records] == [0, 2]
    assert all(r["metadata"]["source_complete"] for r in records)
    assert records[1]["metadata"]["video_time_seconds"] == 1.0625
    assert records[1]["metadata"]["markers"] == [{"i": 2, "label": "Fixture milestone"}]


@pytest.mark.parametrize("fault", ["order", "gap", "length", "tick", "duplicate_chunk"])
def test_astra_rejects_corrupted_order_alignment_or_chunks(tmp_path, fault):
    fixture = astra_source(tmp_path, complete=True, compressed=False)
    if fault == "gap":
        (tmp_path / "chunk_000.json.gz").unlink()
    elif fault == "duplicate_chunk":
        write_json(tmp_path / "chunk_000.json", fixture["chunks"][0])
    else:
        rows = fixture["chunks"][0]
        if fault == "order":
            rows[1]["d"] = 1
        elif fault == "length":
            rows.pop()
        else:
            rows[1]["tick"] = 7
        write_json(tmp_path / "chunk_000.json.gz", rows)
    with pytest.raises(ValueError):
        prepare_records(tmp_path, "astra", tmp_path / "out")


def test_fetch_is_explicit_records_raw_hashes_and_supports_preview(tmp_path, monkeypatch):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    payloads = {"meta.json": json.dumps(fixture["meta"]).encode(),
                "chunk_000.json.gz": gzip.compress(json.dumps(fixture["chunks"][0]).encode())}
    requests = []

    def urlopen(url, timeout):
        requests.append(url)
        return io.BytesIO(payloads[url.rsplit("/", 1)[-1]])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    source = fetch_astra(tmp_path / "download", max_chunks=1)
    records = prepare_records(source, "astra-craftax", tmp_path / "out")
    assert len(records) == 2 and len(requests) == 2
    manifest = json.loads((source.parent / "fetch_manifest.json").read_text())
    assert manifest["files"][1]["sha256"] == hashlib.sha256(payloads["chunk_000.json.gz"]).hexdigest()
    assert manifest["total_decisions"] == 3


@pytest.mark.parametrize("kwargs", [{"stride": 0}, {"stride": True}, {"max_steps": 0},
                                     {"max_trajectories": -1}, {"domain": "nethack"}])
def test_invalid_selection_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        prepare_records(tmp_path / "unused.json", "json", tmp_path, **kwargs)


def test_loader_import_does_not_import_simulators_or_models():
    code = ("import sys; import carl.icl.trajectory_embeddings.data; "
            "assert not any(k in sys.modules for k in ('torch','jax','gymnasium','carl.environment.sokoban.env'))")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


@pytest.fixture
def four_color_video(tmp_path):
    """Lossless codec fixture, never represented as game pixels or an experiment."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe are required for video extraction tests")
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for index, color in enumerate(colors):
        Image.new("RGB", (16, 16), color).save(tmp_path / f"color_{index}.png")
    video = tmp_path / "colors.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", "2",
                    "-i", str(tmp_path / "color_%d.png"), "-c:v", "ffv1", "-pix_fmt", "bgr0",
                    "-threads", "1", str(video)], check=True, capture_output=True)
    return video, colors


def video_records(times):
    return [{"record_id": f"fixture-{i}", "domain": "craftax", "trajectory_id": "codec-fixture",
             "step": i, "observation": "Codec fixture only", "image": None, "instruction": "Keep this instruction",
             "metadata": {"video_time_seconds": time, "keep_me": "preserved"}}
            for i, time in enumerate(times)]


def test_video_uses_displayed_frame_at_first_midpoint_last_and_duplicates(four_color_video, tmp_path, monkeypatch):
    video, colors = four_color_video
    records = video_records([0.0, 0.25, 0.5, 0.75, 1.25, 1.75, 1.999, 0.25])
    calls = []
    original_run = subprocess.run

    def counted(command, *args, **kwargs):
        calls.append(command[0])
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", counted)
    result = extract_astra_video_frames(records, video, tmp_path / "out", workers=2)
    expected = [0, 0, 1, 1, 2, 3, 3, 0]
    assert calls.count("ffprobe") == 1
    assert calls.count("ffmpeg") == 1
    assert len({record["image"] for record in result}) == 4
    for record, index in zip(result, expected):
        with Image.open(record["image"]) as image:
            assert image.convert("RGB").getpixel((4, 4)) == colors[index]
        assert record["metadata"]["presentation_frame_index"] == index
        assert record["metadata"]["presentation_timestamp_seconds"] == index / 2
        assert record["metadata"]["video_frame_selection"] == FRAME_SELECTION_VERSION
        assert record["metadata"]["keep_me"] == "preserved"
        assert record["instruction"] == "Keep this instruction"
    assert all(record["image"] is None for record in records)
    assert "video_sha256" not in records[0]["metadata"]


def test_video_frame_cache_reuses_frames_and_timestamp_probe(four_color_video, tmp_path, monkeypatch):
    video, _ = four_color_video
    records = video_records([0.25, 1.75, 0.25])
    first = extract_astra_video_frames(records, video, tmp_path / "out")

    def forbidden(*_args, **_kwargs):
        pytest.fail("A valid cache should not launch another ffprobe or ffmpeg")

    monkeypatch.setattr(subprocess, "run", forbidden)
    second = extract_astra_video_frames(records, video, tmp_path / "out")
    assert second == first
    assert second[0]["image"] == second[2]["image"]
    assert FRAME_SELECTION_VERSION in second[0]["image"]
    assert second[0]["metadata"]["video_sha256"] in second[0]["image"]


@pytest.mark.parametrize("time", [-0.01, 2.0, 2.01, float("nan"), float("inf"), True])
def test_video_rejects_out_of_range_or_invalid_time(four_color_video, tmp_path, time):
    video, _ = four_color_video
    with pytest.raises(ValueError):
        extract_astra_video_frames(video_records([time]), video, tmp_path / "out")


def test_video_cache_changes_when_source_bytes_change(four_color_video, tmp_path):
    video, _ = four_color_video
    records = video_records([0.25])
    first = extract_astra_video_frames(records, video, tmp_path / "out")
    # Matroska ignores trailing padding, but content provenance must still change.
    video.write_bytes(video.read_bytes() + b"\x00")
    second = extract_astra_video_frames(records, video, tmp_path / "out")
    assert first[0]["metadata"]["video_sha256"] != second[0]["metadata"]["video_sha256"]
    assert first[0]["image"] != second[0]["image"]
