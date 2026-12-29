"""Checkpoint and supervise the serial, offline GPU comparison."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from time import monotonic, time

from filelock import FileLock

from carl.icl.trajectory_embeddings.encoder import file_digest, write_json
from scripts.experiment_support.supervisor.state import ReportMode, StageKind
from scripts.intent_experiment_supervisor import finish, initialise, run_stage
from scripts.run_trajectory_geometry import STUDY, seal

ROOT = STUDY / "supervisor"
PAIRED = STUDY / "runs/paired_core"
SOURCE = STUDY / "corpus/archive-v2/records.jsonl"


def worker(clock):
    with FileLock(ROOT / "comparison.lock", timeout=0):
        for model, batch in (("qwen", 12), ("clipstral", 8)):
            output = PAIRED / model
            child_env = dict(os.environ)
            if model == "clipstral":
                child_env["PYTHONPATH"] = str((STUDY / "runtime").resolve()) + ":" + child_env.get("PYTHONPATH", "")
            command = [sys.executable, "-m", "scripts.run_trajectory_geometry", "--model", model,
                       "--input", str(SOURCE), "--output", str(output), "--device", "cuda", "--threads", "2",
                       "--batch-size", str(batch), "--stage", "embed"]
            log = ROOT / f"{model}.log"
            write_json(ROOT / "worker.json", {"active_model": model, "log": str(log), "command": command,
                                             "new_model_api_calls": 0, "status": "running"})
            remaining = min(clock["deadline_epoch"] - time(), clock["deadline_monotonic"] - monotonic())
            if remaining <= 0:
                raise TimeoutError("The original side-study window elapsed")
            try:
                with log.open("a", encoding="utf-8") as handle:
                    result = subprocess.run(command, env=child_env, stdout=handle, stderr=subprocess.STDOUT,
                                            timeout=remaining, check=False)
            except subprocess.TimeoutExpired:
                write_json(ROOT / "worker.json", {"status": "original_window_elapsed", "active_model": model,
                                                 "log": str(log), "new_model_api_calls": 0})
                raise
            manifest = output / "inference/run.json"
            if result.returncode or not manifest.is_file() or not json.loads(manifest.read_text())["complete"]:
                write_json(ROOT / "worker.json", {"status": "stopped", "active_model": model, "log": str(log),
                                                 "return_code": result.returncode, "new_model_api_calls": 0})
                raise SystemExit(result.returncode or 1)
            write_json(ROOT / f"{model}_complete.json", {"manifest": str(manifest), "sha256": file_digest(manifest),
                                                         "new_model_api_calls": 0})
        write_json(ROOT / "worker.json", {"status": "embedding_complete", "new_model_api_calls": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", help="Original study cutoff as an absolute timestamp with timezone")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0" or os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("The side study requires the offline, zero-budget environment")
    ROOT.mkdir(parents=True, exist_ok=True)
    clock_path = ROOT / "clock.json"
    if args.worker:
        worker(json.loads(clock_path.read_text()))
        return
    with FileLock(ROOT / "launch.lock", timeout=0):
        if not clock_path.is_file():
            if not args.until or (deadline := datetime.fromisoformat(args.until)).tzinfo is None:
                parser.error("Provide the original side-study cutoff with timezone")
            epoch, mono = time(), monotonic()
            clock = {"start_epoch": epoch, "start_monotonic": mono, "start_utc": datetime.fromtimestamp(epoch, UTC).isoformat(),
                     "deadline_epoch": deadline.timestamp(), "deadline_monotonic": mono + deadline.timestamp() - epoch,
                     "deadline_utc": deadline.astimezone(UTC).isoformat()}
            seal(clock_path, clock)
        clock = json.loads(clock_path.read_text())
        if args.until and datetime.fromisoformat(args.until).timestamp() != clock["deadline_epoch"]:
            parser.error("A resume keeps the original cutoff")
        remaining = min(clock["deadline_epoch"] - time(), clock["deadline_monotonic"] - monotonic())
        if remaining <= 0:
            parser.error("The original side-study window elapsed")
        launch = ROOT / "launches" / f"{len(list((ROOT / 'launches').glob('[0-9][0-9][0-9][0-9]'))):04d}"
        initialise(launch, clock_path, report_mode=ReportMode.STATUS_ONLY)
        try:
            code = run_stage(launch, "paired-local-gpu", StageKind.NORMAL, remaining,
                             [sys.executable, "-m", "scripts.supervise_trajectory_geometry", "--worker"])
        finally:
            finish(launch)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
