"""Pinned, local Clipstral inference with a content-addressed embedding cache."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
MODEL_REVISION = "38fe0971eb3944a1273f429338a9cf704f223bff"
EMBEDDING_DIM = 1024


def file_digest(path: Path) -> str:
    """Hash bytes, rather than a filename or modification timestamp."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish a complete JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def unit_vectors(values: np.ndarray) -> np.ndarray:
    """Validate and normalise a batch without hiding invalid model outputs."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite two-dimensional array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("A zero vector cannot be used as an embedding")
    result: np.ndarray = values / norms
    return result


class ClipstralEncoder:
    """One model instance; batches share CPU/GPU memory and cached inputs.

    The model and tokenizer are loaded only for a cache miss. This is a dual
    encoder: combining image and text vectors is an explicit experiment
    operation, never implicit instruction conditioning of the image tower.
    """

    def __init__(
        self, cache_dir: Path, *, device: str = "cpu", batch_size: int = 8,
        image_size: int = 448, max_text_tokens: int = 2048,
        offline: bool = False, local_files_only: bool | None = None, model_path: Path | None = None,
    ) -> None:
        if batch_size < 1 or max_text_tokens < 2:
            raise ValueError("batch_size must be positive and max_text_tokens >= 2")
        if image_size < 28 or image_size % 28:
            raise ValueError("image_size must be a positive multiple of 28")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if local_files_only is not None:
            if offline and not local_files_only:
                raise ValueError("offline=True conflicts with local_files_only=False")
            offline = local_files_only
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install requirements/clipstral.txt in a separate environment; see the experiment README") from exc
        self.torch = torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; choose --device cpu")
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        self.dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.image_size = image_size
        self.max_text_tokens = max_text_tokens
        self.local_files_only = offline
        self.model_path = model_path.resolve() if model_path else None
        self.weights_identity = None
        if self.model_path is not None:
            receipt = self.model_path / "weights.json"
            provenance = json.loads(receipt.read_text(encoding="utf-8"))
            if (provenance["repo_id"], provenance["revision"]) != (MODEL_ID, MODEL_REVISION):
                raise ValueError("The local Clipstral snapshot needs the pinned model revision")
            for name, pins in provenance["files"].items():
                path = self.model_path / name
                if Path(name).name != name or path.stat().st_size != pins["bytes"] or file_digest(path) != pins["sha256"]:
                    raise ValueError(f"Clipstral checkpoint file differs from its manifest: {name}")
            self.weights_identity = file_digest(receipt)
            self.local_files_only = True
        self.model: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        packages = {}
        for package in ("torch", "torchvision", "transformers", "numpy", "Pillow", "opencv-python-headless", "opencv-python"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = "not-installed"
        self.identity = {
            "backend": "clipstral", "model_id": MODEL_ID, "revision": MODEL_REVISION,
            "dimension": EMBEDDING_DIM, "device": self.device, "dtype": str(self.dtype),
            "image_size": image_size, "image_transform": "keep_ratio", "resize": "opencv_inter_area",
            "max_text_tokens": max_text_tokens, "text_truncation": False,
            "normalisation": "l2", "packages": packages,
        }
        self.cache_hits = 0
        self.computed = 0
        if self.weights_identity:
            self.identity["weights_manifest_sha256"] = self.weights_identity

    @property
    def metadata(self) -> dict[str, Any]:
        """JSON-safe encoder identity for experiment manifests."""
        return self.identity

    def _load(self) -> None:
        if self.model is not None:
            return
        try:
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements/clipstral.txt before running model inference") from exc
        common = {"trust_remote_code": True, "local_files_only": self.local_files_only}
        if not self.model_path:
            common["revision"] = MODEL_REVISION
        source = str(self.model_path) if self.model_path else MODEL_ID
        self.tokenizer = AutoTokenizer.from_pretrained(source, **common)
        self.processor = AutoImageProcessor.from_pretrained(
            source, size=self.image_size, transform="keep_ratio", use_cv2_resize=True, **common,
        )
        self.model = AutoModel.from_pretrained(source, dtype=self.dtype, **common).eval().to(self.device)

    def _cache_path(self, modality: str, item: str) -> Path:
        content = file_digest(Path(item)) if modality == "image" else hashlib.sha256(item.encode("utf-8")).hexdigest()
        key = {"encoder": self.identity, "modality": modality, "content_sha256": content}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.npy"

    def _infer(self, modality: str, items: list[str]) -> np.ndarray:
        self._load()
        with self.torch.inference_mode():
            if modality == "text":
                tokens = self.tokenizer(items, padding=True, truncation=False, return_tensors="pt")
                if tokens.input_ids.shape[1] > self.max_text_tokens:
                    raise ValueError(f"Text exceeds --max-text-tokens={self.max_text_tokens}; shorten inputs or explicitly raise the limit")
                features = self.model.get_text_features(tokens.input_ids.to(self.device), tokens.attention_mask.to(self.device))
            else:
                images = []
                for item in items:
                    with Image.open(item) as source:
                        images.append(source.convert("RGB"))
                try:
                    # The pinned keep_ratio processor returns a list; image sizes
                    # need not match, so stacking or generic **inputs is incorrect.
                    pixels = self.processor(images)["pixel_values"]
                    features = self.model.get_image_features([pixel.to(device=self.device, dtype=self.dtype) for pixel in pixels])
                finally:
                    for image in images:
                        image.close()
        vectors = unit_vectors(features.detach().float().cpu().numpy())
        if vectors.shape != (len(items), EMBEDDING_DIM):
            raise ValueError(f"Unexpected Clipstral output shape: {vectors.shape}")
        return vectors

    def _encode(self, modality: str, items: list[str]) -> np.ndarray:
        if not items:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        paths = [self._cache_path(modality, item) for item in items]
        vectors: dict[Path, np.ndarray] = {}
        pending: dict[Path, str] = {}
        for item, path in zip(items, paths):
            if path in vectors or path in pending:
                continue
            if path.is_file():
                stored = np.load(path, allow_pickle=False)
                if stored.shape != (EMBEDDING_DIM,) or not np.isfinite(stored).all() or not np.isclose(np.linalg.norm(stored), 1.0, atol=1e-4):
                    raise ValueError(f"Invalid cached embedding: {path}; remove this cache entry and rerun")
                vectors[path] = stored
                self.cache_hits += 1
            else:
                pending[path] = item
        missing = list(pending.items())
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            result = self._infer(modality, [item for _, item in batch])
            for (path, _), vector in zip(batch, result):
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

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode complete strings, including tokenizer-provided BOS/EOS."""
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Text inputs must be nonempty strings")
        return self._encode("text", texts)

    def encode_images(self, paths: list[Path | str]) -> np.ndarray:
        """Encode actual RGB frames or native Sokoban renders."""
        return self._encode("image", [str(path) for path in paths])
