"""Tests for benchmark.py helpers. No models are loaded."""

import pytest

import benchmark as bm


def test_median_ms_converts_seconds():
    assert bm.median_ms([0.010, 0.030, 0.020]) == pytest.approx(20.0)
    assert bm.median_ms([0.001, 0.002]) == pytest.approx(1.5)  # even count: middle two
    with pytest.raises(ValueError):
        bm.median_ms([])


def test_make_batches_uses_each_text_once():
    texts = [f"post {i}" for i in range(10)]
    batches = bm.make_batches(texts, 3, 3)
    assert batches == [texts[0:3], texts[3:6], texts[6:9]]
    assert bm.make_batches(texts, 1, 2) == [["post 0"], ["post 1"]]
    with pytest.raises(ValueError):
        bm.make_batches(texts, 5, 3)  # needs 15 texts


def test_weight_files_skips_training_args_and_prefers_safetensors(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 1000)
    (tmp_path / "pytorch_model.bin").write_bytes(b"x" * 1000)
    (tmp_path / "training_args.bin").write_bytes(b"x" * 10)
    (tmp_path / "config.json").write_text("{}")
    assert [f.name for f in bm.weight_files(tmp_path)] == ["model.safetensors"]

    (tmp_path / "model.safetensors").unlink()
    assert [f.name for f in bm.weight_files(tmp_path)] == ["pytorch_model.bin"]


def test_size_mb_follows_symlinks(tmp_path):
    real = tmp_path / "blob"
    real.write_bytes(b"x" * 2_500_000)
    link = tmp_path / "model.safetensors"
    link.symlink_to(real)  # how the Hugging Face cache stores files
    assert bm.size_mb([link]) == pytest.approx(2.5)


def test_count_parameters():
    class Param:
        def __init__(self, n):
            self.n = n

        def numel(self):
            return self.n

    class Model:
        def parameters(self):
            return [Param(10), Param(5)]

    assert bm.count_parameters(Model()) == 15


def test_time_calls_skips_warmup():
    calls = []
    seconds = bm.time_calls(calls.append, [["a"], ["b"], ["c"], ["d"]], warmup=1)
    assert calls == [["a"], ["b"], ["c"], ["d"]]
    assert len(seconds) == 3
    assert all(s >= 0 for s in seconds)
