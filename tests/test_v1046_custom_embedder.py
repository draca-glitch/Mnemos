"""Tests for v10.46.0: embedders outside fastembed's catalogue, and a reembed
that refuses before it destroys anything.

fastembed loads only names from its own list, which has multilingual-e5-large
but not e5-base or e5-small. Pointing MNEMOS_EMBED_MODEL at one of those made
embed() print one line and return [], and `mnemos reembed` would then drop the
vector index and refill it with nothing.
"""

import pytest

from mnemos import embed
from mnemos.core import Mnemos
from mnemos.storage.sqlite_store import SQLiteStore


class _FakeTE:
    calls = []

    @staticmethod
    def list_supported_models():
        return [{"model": "intfloat/multilingual-e5-large"}]

    @classmethod
    def add_custom_model(cls, **kw):
        cls.calls.append(kw)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    _FakeTE.calls = []
    monkeypatch.delenv("MNEMOS_EMBED_POOLING", raising=False)
    monkeypatch.delenv("MNEMOS_EMBED_MODEL_FILE", raising=False)


def _effective(monkeypatch, model, dims):
    monkeypatch.setitem(embed._effective, "model", model)
    monkeypatch.setitem(embed._effective, "dims", dims)


def test_catalogue_model_is_not_registered(monkeypatch):
    _effective(monkeypatch, "intfloat/multilingual-e5-large", 1024)
    embed._register_if_custom(_FakeTE)
    assert _FakeTE.calls == []


def test_custom_e5_is_registered_with_mean_pooling(monkeypatch):
    from fastembed.common.model_description import PoolingType
    _effective(monkeypatch, "intfloat/multilingual-e5-base", 768)
    embed._register_if_custom(_FakeTE)
    (kw,) = _FakeTE.calls
    assert kw["model"] == "intfloat/multilingual-e5-base"
    assert kw["dim"] == 768
    assert kw["pooling"] is PoolingType.MEAN
    assert kw["model_file"] == "onnx/model.onnx"
    assert kw["sources"].hf == "intfloat/multilingual-e5-base"


def test_custom_bge_defaults_to_cls_and_env_overrides(monkeypatch):
    from fastembed.common.model_description import PoolingType
    _effective(monkeypatch, "someone/bge-custom", 384)
    embed._register_if_custom(_FakeTE)
    assert _FakeTE.calls[-1]["pooling"] is PoolingType.CLS
    monkeypatch.setenv("MNEMOS_EMBED_POOLING", "mean")
    monkeypatch.setenv("MNEMOS_EMBED_MODEL_FILE", "model_quantized.onnx")
    embed._register_if_custom(_FakeTE)
    assert _FakeTE.calls[-1]["pooling"] is PoolingType.MEAN
    assert _FakeTE.calls[-1]["model_file"] == "model_quantized.onnx"


def test_unknown_pooling_is_named(monkeypatch):
    _effective(monkeypatch, "someone/custom", 384)
    monkeypatch.setenv("MNEMOS_EMBED_POOLING", "median")
    with pytest.raises(ValueError, match="MNEMOS_EMBED_POOLING"):
        embed._register_if_custom(_FakeTE)


def test_already_registered_is_ignored(monkeypatch):
    class Again(_FakeTE):
        @classmethod
        def add_custom_model(cls, **kw):
            raise ValueError("Model x is already registered in TextEmbedding")
    _effective(monkeypatch, "someone/custom", 384)
    embed._register_if_custom(Again)


def test_probe_reports_load_failure_and_width(monkeypatch):
    def boom():
        raise ValueError("Model nope is not supported in TextEmbedding")
    monkeypatch.setattr(embed, "_get_model", boom)
    assert "cannot be loaded" in embed.probe()

    class M:
        def embed(self, texts, batch_size=1):
            yield [0.0] * 5
    monkeypatch.setattr(embed, "_get_model", lambda: M())
    monkeypatch.setitem(embed._effective, "dims", 384)
    assert "MNEMOS_EMBED_DIMS=5" in embed.probe()
    monkeypatch.setitem(embed._effective, "dims", 5)
    assert embed.probe() is None


def test_reembed_refuses_before_dropping_vectors(tmp_path, monkeypatch):
    store = SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t")
    m = Mnemos(store=store, namespace="t",
               enable_contradiction_detection=False, enable_rerank=False)
    reset = []
    monkeypatch.setattr(store, "reset_vec_index", lambda dims: reset.append(dims))
    monkeypatch.setattr(embed, "probe", lambda: "x cannot be loaded: boom")
    out = m.reembed(backup=False)
    assert out["error"].startswith("nothing was changed")
    assert reset == []
