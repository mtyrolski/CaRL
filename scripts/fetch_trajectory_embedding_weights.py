"""Download pinned public embedding weights for local inference."""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from carl.icl.trajectory_embeddings.encoder import MODEL_ID, MODEL_REVISION, file_digest, write_json

MODELS = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
             ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "model.safetensors",
              "README.md")),
    "clipstral": (MODEL_ID, MODEL_REVISION,
                  ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "preprocessor_config.json", "configuration_mistral_contrastive.py", "image_processing_mistral_contrastive.py",
                   "image_transforms.py", "modeling_mistral_contrastive.py", "model.safetensors", "README.md", "LICENSE")),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--root", type=Path, default=Path("analysis/icl/trajectory_embeddings/weights"))
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        parser.error("The weight downloader uses the isolated zero-budget environment")
    repo, revision, files = MODELS[args.model]
    directory = args.root / args.model
    snapshot_download(repo_id=repo, revision=revision, local_dir=directory, allow_patterns=list(files),
                      token=False, max_workers=3)
    manifest = {"repo_id": repo, "revision": revision, "download_kind": "public_weight_files",
                "new_model_api_calls": 0, "files": {name: {"bytes": (directory / name).stat().st_size,
                                                          "sha256": file_digest(directory / name)} for name in files}}
    write_json(directory / "weights.json", manifest)
    print(json.dumps({"model": args.model, "revision": revision, "directory": str(directory),
                      "weight_bytes": manifest["files"]["model.safetensors"]["bytes"]}), flush=True)


if __name__ == "__main__":
    main()
