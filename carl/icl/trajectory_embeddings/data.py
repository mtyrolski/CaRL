"""Prepare observation records without importing an environment or a model.

Generic JSON accepts step lists, records/steps wrappers, and trajectories lists
or dictionaries. JSONL can contain individual steps or trajectory wrappers.
Steps use observation/obs, image/image_path, instruction/intent, trajectory_id,
and an optional integer step. Sokoban state ASCII rows or one-hot boards can be
rendered with repository assets. Relative images resolve against the input file.
Astra records retain genuine observations and intents; pixels come only from
explicitly supplied local images or the published replay video.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import urllib.request
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote

import numpy as np
from PIL import Image

from carl.icl.boards import SYMBOLS, from_rows, tiles

ASTRA_BASE_URL = "https://roger-creus.github.io/astra-games"
FORMATS = ("auto", "sokoban-joblib", "json", "jsonl", "astra-craftax")
FRAME_SELECTION_VERSION = "presentation_timestamp_floor_v1"
_ASSETS = ("wall", "floor", "box_target", "box_on_target", "box", "player", "player_on_target")
_FIELDS = {"record_id", "trajectory_id", "domain", "step", "observation", "obs", "image",
           "image_path", "instruction", "intent", "metadata"}


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path: Path) -> Any:
    body = path.read_bytes()
    # GitHub Pages may send already decompressed bytes with a .gz filename.
    return json.loads(gzip.decompress(body) if body.startswith(b"\x1f\x8b") else body)


def _metadata(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("metadata must be an object")
    return dict(value)


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "\n".join(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _generic(value: Any, defaults: dict | None = None) -> Iterator[dict]:
    """Flatten wrappers while keeping source order and inherited context."""
    defaults = defaults or {}
    if isinstance(value, list):
        for index, item in enumerate(value):
            context = defaults
            if isinstance(item, dict) and "steps" in item and "trajectory_id" not in defaults:
                context = {**defaults, "trajectory_id": f"trajectory_{index}"}
            yield from _generic(item, context)
        return
    if not isinstance(value, dict):
        raise ValueError("Every JSON step or trajectory must be an object")
    context = {**defaults, **{k: value[k] for k in ("domain", "trajectory_id") if k in value}}
    if "instruction" in value or "intent" in value:
        context["instruction"] = value.get("instruction", value.get("intent"))
    context["metadata"] = {**_metadata(defaults.get("metadata", {})),
                           **_metadata(value.get("metadata", {}))}
    if "trajectories" in value:
        trajectories = value["trajectories"]
        entries: Iterable[tuple[Any, Any]]
        if isinstance(trajectories, dict):
            entries = trajectories.items()
        elif isinstance(trajectories, list):
            entries = ((f"trajectory_{i}", item) for i, item in enumerate(trajectories))
        else:
            raise ValueError("trajectories must be a list or object")
        for identifier, item in entries:
            yield from _generic(item, {**context, "trajectory_id": str(identifier)})
    elif "steps" in value or "records" in value:
        sequence = value["steps"] if "steps" in value else value["records"]
        if not isinstance(sequence, list):
            raise ValueError("steps/records must be a list")
        if "trajectory_id" not in value and "id" in value:
            context["trajectory_id"] = value["id"]
        yield from _generic(sequence, context)
    else:
        yield {**context, **value, "metadata": context["metadata"]}


@lru_cache(maxsize=1)
def _surfaces() -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2] / "environment/sokoban/surface/16x16pixels"
    surfaces, digest = [], hashlib.sha256()
    for name in _ASSETS:
        path = root / f"{name}.png"
        digest.update(path.read_bytes())
        with Image.open(path) as image:
            surfaces.append(np.asarray(image.convert("RGB")))
    return np.stack(surfaces), digest.hexdigest()


def _render_sokoban(state: np.ndarray, output_dir: Path) -> tuple[str, str, str]:
    grid = tiles(state)
    surfaces, asset_hash = _surfaces()
    digest = hashlib.sha256(str(grid.shape).encode() + grid.astype(np.uint8).tobytes()
                            + asset_hash.encode()).hexdigest()
    path = output_dir / "images" / f"sokoban_{digest}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = grid.shape
    pixels = surfaces[grid].transpose(0, 2, 1, 3, 4).reshape(
        height * surfaces.shape[1], width * surfaces.shape[2], 3)
    Image.fromarray(pixels).save(path)
    observation = "\n".join("".join(SYMBOLS[int(tile)] for tile in row) for row in grid)
    return observation, str(path.resolve()), asset_hash


def _sokoban(source: Path, stride: int, max_trajectories: int | None,
             max_steps: int | None) -> Iterator[dict]:
    import joblib  # Import and deserialisation happen only after the explicit trust gate.

    raw = joblib.load(source)
    trajectories: Iterable[tuple[Any, Any]]
    if isinstance(raw, dict):
        trajectories = raw.items()
    elif isinstance(raw, (list, tuple)) or isinstance(raw, np.ndarray) and raw.ndim == 5:
        trajectories = enumerate(raw)
    elif isinstance(raw, np.ndarray) and raw.ndim == 4:
        trajectories = [(0, raw)]
    else:
        raise ValueError("Expected a dict/list of Sokoban trajectories [T,H,W,7]")
    for index, (key, states) in enumerate(trajectories):
        if max_trajectories is not None and index >= max_trajectories:
            break
        states = np.asarray(states)
        if states.ndim != 4 or states.shape[-1] != 7 or 0 in states.shape:
            raise ValueError(f"Trajectory {index}: expected nonempty shape [T,H,W,7]")
        selected = range(0, len(states), stride)
        if max_steps is not None:
            selected = selected[:max_steps]
        for step in selected:
            yield {"domain": "sokoban", "trajectory_id": f"trajectory_{index}", "step": step,
                   "_state": states[step], "metadata": {"source_key": str(key),
                   "source_trajectory_index": index, "step_semantics": "state_index",
                   "transition_validation": "not_performed"}}


def _astra_meta(path: Path) -> dict:
    meta = _json(path)
    if not isinstance(meta, dict) or meta.get("game") != "craftax":
        raise ValueError("Astra metadata must describe a Craftax replay")
    _identifier(meta.get("id"), "replay id")
    _integer(meta.get("n"), "Astra n", 1)
    _integer(meta.get("chunk"), "Astra chunk", 1)
    for field in ("dec_ticks", "dec_floors"):
        if field in meta and (not isinstance(meta[field], list) or len(meta[field]) != meta["n"]):
            raise ValueError(f"Astra {field} must have n entries")
    fps = meta.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Astra fps must be positive")
    return meta


def _astra(source: Path) -> Iterator[dict]:
    meta_path = source / "meta.json" if source.is_dir() else source
    meta = _astra_meta(meta_path)
    root, total, chunk_size = meta_path.parent, meta["n"], meta["chunk"]
    chunks = {}
    for path in root.glob("chunk_*.json*"):
        match = re.fullmatch(r"chunk_(\d+)\.json(?:\.gz)?", path.name)
        if match:
            index = int(match[1])
            if index in chunks:
                raise ValueError(f"Duplicate Astra chunk index: {index}")
            chunks[index] = path
    if not chunks or sorted(chunks) != list(range(len(chunks))):
        raise ValueError("Astra chunks must be a nonempty contiguous prefix starting at chunk_000")
    expected_chunks = (total + chunk_size - 1) // chunk_size
    if len(chunks) > expected_chunks:
        raise ValueError("More Astra chunks than declared in meta.json")
    markers: defaultdict[int, list[dict]] = defaultdict(list)
    for marker in meta.get("markers", []):
        if not isinstance(marker, dict):
            raise ValueError("Astra markers must be objects")
        marker_index = _integer(marker.get("i"), "Astra marker index")
        if marker_index >= total:
            raise ValueError("Astra marker index outside the declared trajectory")
        markers[marker_index].append(dict(marker))
    url = f"{ASTRA_BASE_URL}/data/{quote(meta['id'], safe='')}"
    video = meta.get("video")
    video_url = f"{url}/{str(video).rsplit('/', 1)[-1]}" if video else None
    previous_tick = -1
    for chunk_index, path in sorted(chunks.items()):
        rows = _json(path)
        count = min(chunk_size, total - chunk_index * chunk_size)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"Astra chunk {chunk_index} must contain {count} decisions")
        chunk_hash = _sha256(path)
        for index, row in enumerate(rows):
            step = chunk_index * chunk_size + index
            if not isinstance(row, dict) or _integer(row.get("d"), "Astra d", 1) != step + 1:
                raise ValueError(f"Astra decision order mismatch at step {step}")
            tick = _integer(row.get("tick"), "Astra tick")
            if tick < previous_tick or ("dec_ticks" in meta and meta["dec_ticks"][step] != tick):
                raise ValueError(f"Astra tick alignment mismatch at decision {step + 1}")
            previous_tick = tick
            observation = row.get("obs")
            if not isinstance(observation, str) or not observation.strip():
                raise ValueError("Astra decision requires its recorded obs text")
            metadata = {k: v for k, v in row.items() if k not in {"obs", "intent", "image"}}
            metadata.update({"source_url": f"{url}/{path.name}", "source_chunk_sha256": chunk_hash,
                             "source_chunk": path.name, "source_total_decisions": total,
                             "source_complete": len(chunks) == expected_chunks, "markers": markers[step],
                             "step_semantics": "decision_index_zero_based", "video_url": video_url,
                             "video_time_seconds": (tick + 0.5) / meta["fps"], "video_fps": meta["fps"]})
            yield {"domain": "craftax", "trajectory_id": meta["id"], "step": step,
                   "observation": observation, "instruction": row.get("intent"),
                   "image": row.get("image"), "metadata": metadata}


def prepare_records(source: Path, format: str, output_dir: Path, domain: str | None = None,
                    stride: int = 1, max_trajectories: int | None = None,
                    max_steps: int | None = None, trust_pickle: bool = False) -> list[dict]:
    """Return canonical records; max_steps caps selected states per trajectory after stride.

    Joblib/pickle is executable input and requires trust_pickle=True. No model,
    simulator, network fetch, transition replay, or split assignment runs here.
    Duplicate record IDs and duplicate (domain, trajectory_id, step) are errors.
    Generic steps are sorted numerically within each first-seen trajectory.
    """
    _integer(stride, "stride", 1)
    for name, value in (("max_trajectories", max_trajectories), ("max_steps", max_steps)):
        if value is not None:
            _integer(value, name, 1)
    if domain not in (None, "sokoban", "craftax"):
        raise ValueError("domain must be sokoban or craftax")
    source, output_dir = Path(source).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    format = format.lower().replace("_", "-")
    format = {"joblib": "sokoban-joblib", "astra": "astra-craftax", "ndjson": "jsonl"}.get(format, format)
    if format == "auto":
        format = ("astra-craftax" if source.is_dir() or source.name == "meta.json" else
                  "sokoban-joblib" if source.suffix in {".joblib", ".pkl", ".pickle"} else
                  "jsonl" if source.suffix in {".jsonl", ".ndjson"} else "json")
    if format not in FORMATS:
        raise ValueError(f"Unknown format {format!r}; choose from {FORMATS}")
    if format == "sokoban-joblib" and trust_pickle is not True:
        raise ValueError("Joblib can execute code; pass trust_pickle=True only for a trusted local file")
    provenance_path = source / "meta.json" if source.is_dir() else source
    source_hash = _sha256(provenance_path)
    if format == "sokoban-joblib":
        rows = _sokoban(source, stride, max_trajectories, max_steps)
    elif format == "astra-craftax":
        rows = _astra(source)
    else:
        raw = ([json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
               if format == "jsonl" else _json(source))
        rows = _generic(raw)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    record_ids: set[str] = set()
    positions: set[tuple[str, str, int]] = set()
    counters: defaultdict[tuple[str, str], int] = defaultdict(int)
    for index, row in enumerate(rows):
        row_domain = row.get("domain", domain)
        if row_domain not in {"sokoban", "craftax"} or domain is not None and row_domain != domain:
            raise ValueError("Each record needs a matching sokoban/craftax domain")
        trajectory_id = _identifier(row.get("trajectory_id", "trajectory_0"), "trajectory_id")
        key = (row_domain, trajectory_id)
        step = _integer(row.get("step", counters[key]), "step")
        counters[key] = max(counters[key], step + 1)
        record_id = _identifier(row.get("record_id", f"{row_domain}:{source_hash[:12]}:"
                                       f"{quote(trajectory_id, safe='')}:{step:06d}"), "record_id")
        if record_id in record_ids or (*key, step) in positions:
            raise ValueError(f"Duplicate record ID or trajectory step: {record_id}")
        record_ids.add(record_id)
        positions.add((*key, step))
        instruction = row.get("instruction", row.get("intent"))
        if instruction is not None and not isinstance(instruction, str):
            raise ValueError("instruction must be a string or null")
        metadata = _metadata(row.get("metadata", {}))
        metadata.update({"source_path": str(provenance_path), "source_sha256": source_hash,
                         "format": format, "source_index": index})
        extra = {k: v for k, v in row.items() if k not in _FIELDS and k != "_state"}
        if extra:
            metadata["source_fields"] = extra
        record = {"record_id": record_id, "domain": row_domain, "trajectory_id": trajectory_id,
                  "step": step, "observation": _text(row.get("observation", row.get("obs"))),
                  "image": row.get("image", row.get("image_path")), "instruction": instruction,
                  "metadata": metadata}
        if "_state" in row:
            record["_state"] = row["_state"]
        elif row_domain == "sokoban" and "state" in row and record["image"] is None:
            state = row["state"]
            record["_state"] = (from_rows(state) if isinstance(state, list)
                                and all(isinstance(item, str) for item in state) else np.asarray(state))
        groups.setdefault(key, []).append(record)
    if not groups:
        raise ValueError("Source contains no trajectory records")
    result = []
    for group_index, group in enumerate(groups.values()):
        if max_trajectories is not None and group_index >= max_trajectories:
            break
        selected = sorted(group, key=lambda row: row["step"])
        if format != "sokoban-joblib":
            selected = selected[::stride][:max_steps]
        for record in selected:
            if "_state" in record:
                observation, image_path, assets = _render_sokoban(record.pop("_state"), output_dir)
                record.update(observation=record["observation"] or observation, image=image_path)
                record["metadata"].update(renderer="sokoban_16x16_tiles", renderer_assets_sha256=assets)
            elif record["image"] is not None:
                image_value = _identifier(record["image"], "image")
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", image_value) or image_value.startswith("data:"):
                    raise ValueError("Images must be local files; download remote images explicitly first")
                path = Path(image_value).expanduser()
                path = path if path.is_absolute() else provenance_path.parent / path
                path = path.resolve(strict=True)
                with Image.open(path) as image:
                    image.verify()
                record["image"] = str(path)
            if not record["observation"].strip() and record["image"] is None:
                raise ValueError("A record must contain an observation or an image")
            result.append(record)
    return result


def fetch_astra(output_dir: Path, replay_id: str = "craftax-win",
                max_chunks: int | None = None) -> Path:
    """Explicitly download public replay JSON, not its video; return local meta.json.

    max_chunks permits a contiguous preview. Raw download hashes and URLs are
    recorded in fetch_manifest.json. prepare_records itself never fetches data.
    """
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", replay_id):
        raise ValueError("Invalid Astra replay id")
    if max_chunks is not None:
        _integer(max_chunks, "max_chunks", 1)
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = f"{ASTRA_BASE_URL}/data/{replay_id}"
    files = []

    def download(name: str) -> Path:
        url, path = f"{base}/{name}", root / name
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        json.loads(gzip.decompress(body) if body.startswith(b"\x1f\x8b") else body)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(body)
        temporary.replace(path)
        files.append({"path": name, "url": url, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
        return path

    meta_path = download("meta.json")
    meta = _astra_meta(meta_path)
    if meta["id"] != replay_id:
        raise ValueError("Downloaded Astra metadata has a different replay id")
    count = (meta["n"] + meta["chunk"] - 1) // meta["chunk"]
    for index in range(min(count, max_chunks) if max_chunks is not None else count):
        download(f"chunk_{index:03d}.json.gz")
    manifest = {"replay_id": replay_id, "source_url": f"{ASTRA_BASE_URL}/#{replay_id}/1",
                "total_decisions": meta["n"], "total_chunks": count, "files": files}
    (root / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return meta_path


def _video_presentations(video: Path) -> tuple[list[float], float]:
    """Read presentation order and the actual last-frame display duration."""
    if shutil.which("ffprobe") is None:
        raise RuntimeError("Frame extraction requires ffprobe and ffmpeg on PATH")
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
               "-show_entries", "frame=best_effort_timestamp_time,pkt_duration_time,duration_time,duration:stream=time_base,duration",
               "-of", "json", str(video)]
    probe = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    frames = probe.get("frames", [])
    if not frames:
        raise ValueError("Video contains no decoded frames")
    try:
        timestamps = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Video frames require presentation timestamps") from error
    if not all(math.isfinite(value) for value in timestamps) or any(
            later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("Video presentation timestamps must be finite and strictly increasing")
    last = frames[-1]
    duration = last.get("pkt_duration_time", last.get("duration_time"))
    if duration is None and "duration" in last:
        streams = probe.get("streams", [])
        time_base = streams[0].get("time_base") if streams else None
        if time_base:
            numerator, denominator = map(float, time_base.split("/"))
            duration = float(last["duration"]) * numerator / denominator
    if duration is None:
        raise ValueError("Cannot determine the last video frame's display duration")
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Last video frame must have a positive display duration")
    return timestamps, timestamps[-1] + duration


def extract_astra_video_frames(records: list[dict], video: Path, output_dir: Path,
                               workers: int = 4) -> list[dict]:
    """Attach the frame displayed at each recorded time using one bounded decode.

    Floor selection in presentation time avoids ffmpeg seek selecting the next
    frame at midpoint timestamps. Unique frame indices are decoded once, then
    reused by all matching decisions. Cache identity includes video bytes and
    the selection algorithm, so previously misaligned seek caches cannot match.
    """
    _integer(workers, "workers", 1)
    if not records:
        return []
    video = Path(video).expanduser().resolve(strict=True)
    video_sha = _sha256(video)
    cache = Path(output_dir).expanduser().resolve() / "images" / f"{FRAME_SELECTION_VERSION}_{video_sha}"
    manifest_path = cache / "manifest.json"
    timestamps: list[float] = []
    end = 0.0
    if manifest_path.is_file():
        try:
            previous = _json(manifest_path)
            if previous["algorithm"] == FRAME_SELECTION_VERSION and previous["video_sha256"] == video_sha:
                candidate = [float(value) for value in previous["presentation_timestamps"]]
                candidate_end = float(previous["video_end_seconds"])
                if (candidate and all(math.isfinite(value) for value in candidate)
                        and all(b > a for a, b in zip(candidate, candidate[1:]))
                        and math.isfinite(candidate_end) and candidate_end > candidate[-1]):
                    timestamps, end = candidate, candidate_end
        except (KeyError, TypeError, ValueError, OSError):
            pass  # An incomplete cache is rebuilt from the actual video.
    if not timestamps:
        timestamps, end = _video_presentations(video)
    selected = []
    for record in records:
        time = _metadata(record.get("metadata", {})).get("video_time_seconds")
        if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time):
            raise ValueError("Every record needs a finite metadata.video_time_seconds")
        if time < 0 or time < timestamps[0] or time >= end:
            raise ValueError(f"Video time {time} is outside the available presentation interval [0, {end})")
        selected.append(bisect.bisect_right(timestamps, time) - 1)
    cache.mkdir(parents=True, exist_ok=True)
    paths = {index: cache / f"frame_{index:09d}.png" for index in set(selected)}
    missing = []
    for index, path in sorted(paths.items()):
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError, SyntaxError):
            missing.append(index)
    if missing:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Frame extraction requires ffmpeg on PATH")
        # A filter script avoids the OS argument-size limit for long trajectories.
        with tempfile.TemporaryDirectory(prefix="decode_", dir=cache) as temporary:
            temporary_path = Path(temporary)
            script = temporary_path / "select.ffscript"
            script.write_text("select='" + "+".join(f"eq(n,{index})" for index in missing) + "'", encoding="utf-8")
            command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", str(workers),
                       "-i", str(video), "-map", "0:v:0", "-filter_script:v", str(script),
                       "-vsync", "0", "-frames:v", str(len(missing)), "-threads", str(workers),
                       "-filter_threads", "1", "-start_number", "0", str(temporary_path / "%09d.png")]
            subprocess.run(command, check=True, capture_output=True, text=True)
            for output_index, frame_index in enumerate(missing):
                decoded = temporary_path / f"{output_index:09d}.png"
                if not decoded.is_file():
                    raise ValueError(f"Video decode did not produce requested frame {frame_index}")
                with Image.open(decoded) as image:
                    image.verify()
                decoded.replace(paths[frame_index])
    manifest = {"algorithm": FRAME_SELECTION_VERSION, "video_sha256": video_sha,
                "video_path": str(video), "video_end_seconds": end, "presentation_timestamps": timestamps}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    result = []
    for record, index in zip(records, selected):
        metadata = {**_metadata(record.get("metadata", {})), "video_sha256": video_sha,
                    "video_frame_selection": FRAME_SELECTION_VERSION, "presentation_frame_index": index,
                    "presentation_timestamp_seconds": timestamps[index]}
        result.append({**record, "image": str(paths[index]), "metadata": metadata})
    return result
