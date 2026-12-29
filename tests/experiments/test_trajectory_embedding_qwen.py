import json

import numpy as np
import pytest
import torch

from carl.icl.trajectory_embeddings import qwen


def test_last_token_pool_handles_mixed_padding():
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 0]])
    torch.testing.assert_close(qwen.last_token_pool(hidden, mask), torch.stack([hidden[0, 3], hidden[1, 2]]))
    with pytest.raises(ValueError, match="attended token"):
        qwen.last_token_pool(hidden, torch.zeros_like(mask))
    with pytest.raises(ValueError, match="mask must match"):
        qwen.last_token_pool(hidden, mask[:, :3])


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "snapshot"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "hidden_size": qwen.EMBEDDING_DIM, "max_position_embeddings": qwen.MAX_CONTEXT,
    }), encoding="utf-8")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"backend identity test without real weights")
    return path


def test_model_digest_excludes_the_generative_checkpoint(tmp_path, snapshot):
    with pytest.raises(ValueError, match="weights do not match Qwen/Qwen3-Embedding-0.6B"):
        qwen.QwenEncoder(tmp_path / "vectors", model_path=snapshot)
    assert not (tmp_path / "vectors").exists()


def test_qwen_cache_dedup_validation_and_atomic_failure(tmp_path, snapshot, monkeypatch):
    monkeypatch.setattr(qwen, "MODEL_WEIGHTS_SHA256", qwen.file_digest(snapshot / "model.safetensors"))
    calls = []

    def fake_inference(self, texts):
        calls.append(texts)
        vectors = np.zeros((len(texts), qwen.EMBEDDING_DIM), dtype=np.float32)
        for index, text in enumerate(texts):
            vectors[index, len(text)] = 1.0
        return vectors

    monkeypatch.setattr(qwen.QwenEncoder, "_infer", fake_inference)
    cache = tmp_path / "vectors"
    encoder = qwen.QwenEncoder(cache, model_path=snapshot, batch_size=2)
    data = ["a", "bb", "a", "ccc"]
    first = encoder.encode_texts(data)
    assert calls == [["a", "bb"], ["ccc"]]
    assert encoder.computed == 3 and encoder.cache_hits == 0
    assert encoder.identity["device"] == "cpu" and encoder.model is None
    assert encoder.encode_texts([]).shape == (0, 1024)
    assert np.array_equal(first[0], first[2])

    second = qwen.QwenEncoder(cache, model_path=snapshot, batch_size=2)
    assert np.array_equal(first, second.encode_texts(data))
    assert second.computed == 0 and second.cache_hits == 3 and second.model is None
    with pytest.raises(ValueError, match="encodes text only"):
        second.encode_images(["frame.png"])

    def partial_write(stream, *args, **kwargs):
        stream.write(b"partial fixture")
        raise OSError("fixture interruption")

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", partial_write)
        with pytest.raises(OSError, match="fixture interruption"):
            second.encode_texts(["interrupted"])
    assert not second._cache_path("interrupted").exists()
    assert not list(cache.rglob("*.tmp"))

    np.save(second._cache_path("bb"), np.zeros(qwen.EMBEDDING_DIM, dtype=np.float32), allow_pickle=False)
    with pytest.raises(ValueError, match="Invalid cached embedding"):
        second.encode_texts(["bb"])
