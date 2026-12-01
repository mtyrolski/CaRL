"""Local text embeddings from the pinned Qwen3-Embedding checkpoint."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .encoder import file_digest, unit_vectors

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_WEIGHTS_SHA256 = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
EMBEDDING_DIM = 1024
MAX_CONTEXT = 32768
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
TOKENIZER_FILES = ("special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt")


def last_token_pool(hidden: Any, mask: Any) -> Any:
    """Select the last attended position in each row, independent of padding side."""
    import torch

    if hidden.ndim != 3 or mask.ndim != 2 or hidden.shape[:2] != mask.shape or not mask.shape[1]:
        raise ValueError("The attention mask must match the embedding token axes")
    columns = torch.arange(mask.shape[1], device=mask.device)
    ends = torch.where(mask.bool(), columns, -1).amax(dim=1)
    if (ends < 0).any():
        raise ValueError("Each embedding input must contain an attended token")
    return hidden[torch.arange(mask.shape[0], device=mask.device), ends]


def _snapshot_files(source: Path) -> dict[str, str]:
    if not source.is_dir():
        raise FileNotFoundError(f"Missing local {MODEL_ID} at {source}")
    names = (*REQUIRED_FILES, *(name for name in TOKENIZER_FILES if (source / name).is_file()))
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(f"The pinned {MODEL_ID} snapshot is missing {name} in {source}")
    files = {name: file_digest(source / name) for name in names}
    if files["model.safetensors"] != MODEL_WEIGHTS_SHA256 or (source / "model.safetensors.index.json").exists():
        raise ValueError(f"The weights do not match {MODEL_ID} at {MODEL_REVISION}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type"), config.get("hidden_size"), config.get("max_position_embeddings")) != (
            "qwen3", EMBEDDING_DIM, MAX_CONTEXT):
        raise ValueError(f"The local configuration does not match {MODEL_ID}")
    return files


class QwenEncoder:
    """Embed complete strings, loading the local model lazily on a cache miss.

    Callers may render retrieval instructions into the query text. The backend
    embeds the supplied text verbatim and never applies a chat template.
    """

    def __init__(
        self, cache_dir: Path, *, model_path: Path, device: str = "cpu", batch_size: int = 8,
        max_text_tokens: int = 2048, threads: int = 2,
    ) -> None:
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in (batch_size, threads)):
            raise ValueError("batch_size and threads must be positive integers")
        if (not isinstance(max_text_tokens, int) or isinstance(max_text_tokens, bool)
                or not 1 <= max_text_tokens <= MAX_CONTEXT):
            raise ValueError(f"max_text_tokens must be in [1, {MAX_CONTEXT}]")

        self.source = Path(model_path).expanduser().resolve()
        files = _snapshot_files(self.source)
        import torch

        self.device = "cpu" if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; choose --device cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.torch = torch
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.max_text_tokens = max_text_tokens
        self.threads = threads
        self.model: Any = None
        self.tokenizer: Any = None
        self.cache_hits = 0
        self.computed = 0
        self.identity = {
            "backend": "qwen3-embedding-0.6b", "model_id": MODEL_ID, "revision": MODEL_REVISION,
            "snapshot_files": files, "dimension": EMBEDDING_DIM, "device": self.device, "dtype": str(self.dtype),
            "padding_side": "left", "pooling": "last_attended_token", "normalisation": "l2",
            "max_text_tokens": max_text_tokens, "text_truncation": False, "text_rendering": "caller_supplied_text",
            "batch_size": batch_size, "torch_threads": threads, "source_sha256": file_digest(Path(__file__)),
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy")},
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self.identity

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self.torch.set_num_threads(self.threads)
        common = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(self.source, padding_side="left", **common)
        model, loading = AutoModel.from_pretrained(self.source, use_safetensors=True, torch_dtype=self.dtype,
                                                 output_loading_info=True, **common)
        if (model.config.model_type != "qwen3" or model.config.hidden_size != EMBEDDING_DIM
                or any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs"))
                or set(loading.get("unexpected_keys", ())) - {"lm_head.weight"}):
            raise ValueError(f"Incomplete local {MODEL_ID} checkpoint or unsupported Transformers version")
        self.tokenizer = tokenizer
        self.model = model.eval().to(self.device)

    def _infer(self, texts: list[str]) -> np.ndarray:
        self._load()
        with self.torch.inference_mode():
            inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
            if inputs.input_ids.shape[1] > self.max_text_tokens:
                raise ValueError(f"Text exceeds --max-text-tokens={self.max_text_tokens}; shorten inputs or raise the limit")
            inputs = inputs.to(self.device)
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            features = last_token_pool(hidden, inputs.attention_mask)
            vectors = unit_vectors(features.float().cpu().numpy())
        if vectors.shape != (len(texts), EMBEDDING_DIM):
            raise ValueError(f"Unexpected {MODEL_ID} output shape: {vectors.shape}")
        return vectors

    def _cache_path(self, text: str) -> Path:
        content = hashlib.sha256(text.encode("utf-8")).hexdigest()
        identity = {"encoder": self.identity, "modality": "text", "content_sha256": content}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.npy"

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return unit vectors in input order, computing each missing text once."""
        if isinstance(texts, str) or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Text inputs must be nonempty strings in a sequence")
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        paths = [self._cache_path(text) for text in texts]
        vectors = {}
        pending = {}
        for path, text in zip(paths, texts, strict=True):
            if path in vectors or path in pending:
                continue
            if path.is_file():
                vector = np.load(path, allow_pickle=False)
                if (vector.shape != (EMBEDDING_DIM,) or vector.dtype != np.float32 or not np.isfinite(vector).all()
                        or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)):
                    raise ValueError(f"Invalid cached embedding: {path}")
                vectors[path] = vector
                self.cache_hits += 1
            else:
                pending[path] = text

        missing = list(pending.items())
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            result = self._infer([text for _, text in batch])
            for (path, _), vector in zip(batch, result, strict=True):
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
                try:
                    with temporary.open("wb") as stream:
                        np.save(stream, vector, allow_pickle=False)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                vectors[path] = vector
                self.computed += 1
        return np.stack([vectors[path] for path in paths])

    def encode_images(self, paths: list[Path | str]) -> np.ndarray:
        if not paths:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        raise ValueError(f"{MODEL_ID} encodes text only")
