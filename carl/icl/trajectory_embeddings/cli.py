"""Commands for preparation, local embedding, and shared-space analysis."""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from .experiment import CONDITIONS, _write_json, build_plan, execute_plan, load_records, verify_run


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-astra", help="Download the public Astra replay metadata/chunks; optionally its video")
    fetch.add_argument("--output", type=Path, required=True)
    fetch.add_argument("--replay-id", default="craftax-win")
    fetch.add_argument("--max-chunks", type=int)
    fetch.add_argument("--with-video", action="store_true")
    prepare = commands.add_parser("prepare", help="Convert trusted local trajectories into canonical JSONL records")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--format", default="auto", choices=("auto", "json", "jsonl", "sokoban-joblib", "sokoban_joblib", "astra", "astra-craftax"))
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--domain", choices=("sokoban", "craftax"))
    prepare.add_argument("--stride", type=int, default=1)
    prepare.add_argument("--max-trajectories", type=int)
    prepare.add_argument("--max-steps", type=int)
    prepare.add_argument("--trust-pickle", action="store_true", help="Allow joblib only for files you trust")
    prepare.add_argument("--video", type=Path, help="Astra MP4 aligned to its metadata FPS and per-decision tick")
    prepare.add_argument("--frame-workers", type=int, default=4, help="FFmpeg decoder thread limit")
    for name in ("embed", "run"):
        embed = commands.add_parser(name, help="Encode prepared observations" + (" and analyse" if name == "run" else ""))
        embed.add_argument("--input", type=Path, action="append", required=True, help="Prepared records.jsonl; repeat for multiple sources")
        embed.add_argument("--output", type=Path, required=True)
        embed.add_argument("--cache", type=Path, default=Path("analysis/clipstral/cache"))
        embed.add_argument("--rules", type=Path, default=Path("configs/icl/trajectory_embeddings/rules.json"))
        embed.add_argument("--conditions", nargs="+", choices=CONDITIONS)
        embed.add_argument("--seed", type=int, default=0)
        embed.add_argument("--fusion-weight", type=float, default=0.5)
        embed.add_argument("--keep-observation-clock", action="store_true", help="Retain public Craftax T: tick in model input as a leakage control")
        embed.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        embed.add_argument("--batch-size", type=int, default=8)
        embed.add_argument("--image-size", type=int, default=448)
        embed.add_argument("--max-text-tokens", type=int, default=2048)
        embed.add_argument("--max-pairs", type=int, default=20000)
        embed.add_argument("--offline", action="store_true", help="Load model artifacts only from the local Hugging Face cache")
        embed.add_argument("--dry-run", action="store_true", help="Write the exact input plan without importing Torch or loading weights")
    analyse = commands.add_parser("analyse", help="Verify an existing complete run and regenerate analysis outputs")
    analyse.add_argument("--input", type=Path, required=True, help="Directory containing run.json, rows.jsonl, embeddings.npy")
    analyse.add_argument("--output", type=Path, help="Default: INPUT/analysis")
    analyse.add_argument("--seed", type=int, default=0)
    analyse.add_argument("--max-pairs", type=int, default=20000)
    return parser


def _analyse(source: Path, output: Path, seed: int, max_pairs: int) -> dict[str, Any]:
    from .analysis import analyse_embeddings
    embeddings, rows = verify_run(source)
    result: dict[str, Any] = analyse_embeddings(embeddings, rows, output, seed=seed, max_pairs=max_pairs)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-astra":
            from .data import fetch_astra
            metadata = fetch_astra(args.output, replay_id=args.replay_id, max_chunks=args.max_chunks)
            if args.with_video:
                # The public viewer resolves the video basename beside its data,
                # even though meta.json can contain a media/ prefix.
                meta = json.loads(metadata.read_text())
                basename = Path(str(meta.get("video", f"{args.replay_id}.mp4"))).name
                if not basename.endswith(".mp4"):
                    raise ValueError("Expected an MP4 video in Astra metadata")
                url = f"https://roger-creus.github.io/astra-games/data/{args.replay_id}/{basename}"
                destination = metadata.parent / basename
                temporary = destination.with_suffix(".mp4.part")
                try:
                    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    if temporary.stat().st_size == 0:
                        raise ValueError("Video download was empty")
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            print(metadata)
        elif args.command == "prepare":
            from .data import extract_astra_video_frames, prepare_records
            format_name = "sokoban-joblib" if args.format == "sokoban_joblib" else args.format
            records = prepare_records(args.source, format_name, args.output, domain=args.domain, stride=args.stride,
                                      max_trajectories=args.max_trajectories, max_steps=args.max_steps, trust_pickle=args.trust_pickle)
            if args.video is not None:
                records = extract_astra_video_frames(records, args.video, args.output, workers=args.frame_workers)
            args.output.mkdir(parents=True, exist_ok=True)
            temporary_records = args.output / "records.jsonl.tmp"
            temporary_records.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
            temporary_records.replace(args.output / "records.jsonl")
            _write_json(args.output / "prepare.json", {"source": str(args.source.resolve()), "format": args.format, "records": len(records),
                                                      "stride": args.stride, "max_steps": args.max_steps, "max_trajectories": args.max_trajectories,
                                                      "transition_validation": "not_performed", "video": str(args.video.resolve()) if args.video else None})
            print(json.dumps({"records": len(records), "output": str((args.output / "records.jsonl").resolve())}))
        elif args.command in ("embed", "run"):
            rules = json.loads(args.rules.read_text(encoding="utf-8"))
            if not isinstance(rules, dict) or any(not isinstance(value, str) for value in rules.values()):
                raise ValueError("Rules must be a JSON object mapping domain to text")
            records = load_records(args.input)
            plan = build_plan(records, rules, conditions=args.conditions, seed=args.seed,
                              fusion_weight=args.fusion_weight, keep_observation_clock=args.keep_observation_clock)
            if args.dry_run:
                preview_path = args.output / "preview.json"
                if (args.output / "run.json").exists():
                    raise ValueError("Use a separate output directory for previews of an existing run")
                _write_json(preview_path, plan)
                print(json.dumps({"preview": str(preview_path.resolve()), "records": plan["record_count"], "vectors": plan["vector_count"],
                                  "unique_texts": len(plan["unique_texts"]), "unique_images": len(plan["unique_images"]), "omitted": plan["omitted"]}))
                return
            from .encoder import ClipstralEncoder
            encoder = ClipstralEncoder(args.cache, device=args.device, batch_size=args.batch_size, image_size=args.image_size,
                                       max_text_tokens=args.max_text_tokens, offline=args.offline)
            manifest = execute_plan(plan, encoder, args.output)
            print(json.dumps({"run": str(args.output.resolve()), "complete": manifest["complete"], "vectors": manifest["vector_count"]}))
            if args.command == "run":
                _analyse(args.output, args.output / "analysis", args.seed, args.max_pairs)
                print(args.output / "analysis" / "index.html")
        else:
            _analyse(args.input, args.output or args.input / "analysis", args.seed, args.max_pairs)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
