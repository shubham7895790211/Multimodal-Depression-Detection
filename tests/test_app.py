"""Unit tests for the local web UI and inference backend (src/app.py)."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.app import InferenceState, make_handler
from src.model import RobustFusion


@pytest.fixture()
def app_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Start an ephemeral ThreadingHTTPServer backed by synthetic features and a tiny checkpoint."""
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    rng = np.random.RandomState(0)
    rows = []
    for pid, split, label in [(1, "train", 0), (2, "train", 1), (3, "dev", 0), (4, "test", 1)]:
        np.savez(
            feat_dir / f"{pid}.npz",
            text=rng.randn(4, 16).astype(np.float32),
            audio=rng.randn(4, 8).astype(np.float32),
            visual=rng.randn(4, 12).astype(np.float32),
        )
        rows.append({"pid": pid, "split": split, "label": label, "score": 0.0})
    pd.DataFrame(rows).to_csv(feat_dir / "labels.csv", index=False)

    dims = {"text": 16, "audio": 8, "visual": 12}
    model = RobustFusion(dims, d=16, heads=2, layers=1, dropout=0.1)
    ckpt_path = tmp_path / "with_dropout_seed2.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_dims": dims,
            "model_dim": 16,
            "dropout": 0.1,
            "seed": 2,
            "dev_macro_f1": 0.5,
            "threshold": 0.5,
            "modalities": ["text", "audio", "visual"],
        },
        ckpt_path,
    )
    monkeypatch.setattr("src.app._DEFAULT_CKPTS", {"with_dropout": ckpt_path})

    state = InferenceState(feat_dir)
    # Mock text encoder so tests stay offline and fast.
    monkeypatch.setattr(state, "_get_text_encoder", lambda: (None, None))
    monkeypatch.setattr(
        "src.app.text_features",
        lambda df, K, tok, enc, device: np.ones((K, 16), dtype=np.float32),
    )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()


def test_app_html_and_participants(app_server: str) -> None:
    html = urllib.request.urlopen(f"{app_server}/").read().decode("utf-8")
    assert "BT0639 Multimodal Depression Detection" in html
    parts = json.loads(urllib.request.urlopen(f"{app_server}/api/participants").read())
    assert parts["participants"] == [{"pid": 4, "label": 1}]


def test_app_predict_full_and_missing_modality(app_server: str) -> None:
    req = urllib.request.Request(
        f"{app_server}/api/predict",
        data=json.dumps({"pid": 4, "modalities": ["text", "audio"], "model": "with_dropout"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    res = json.loads(urllib.request.urlopen(req).read())
    assert 0.0 <= res["probability"] <= 1.0
    assert res["modality_weights"]["visual"] == 0.0
    assert pytest.approx(sum(res["modality_weights"].values()), abs=1e-5) == 1.0
    assert res["true_label"] == 1


def test_app_chat_analyze_and_crisis_flag(app_server: str) -> None:
    req = urllib.request.Request(
        f"{app_server}/api/chat_analyze",
        data=json.dumps({"utterances": ["I feel okay today.", "I want to die", "I cannot sleep and feel exhausted."], "model": "with_dropout"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    res = json.loads(urllib.request.urlopen(req).read())
    assert res["turns_analyzed"] == 3
    assert res["crisis_flag"] is True
    assert res["modality_weights"]["text"] == 1.0
    assert len(res["symptom_evidence"]) == 8
    by_id = {s["symptom_id"]: s for s in res["symptom_evidence"]}
    assert by_id["sleep"]["status"] == "Found"
    assert by_id["sleep"]["evidence"][0]["turn"] == 3
    assert by_id["sleep"]["evidence"][0]["statement"] == "I cannot sleep and feel exhausted."
    assert by_id["fatigue"]["status"] == "Found"
    assert by_id["appetite"]["status"] == "Not Found"


def test_app_chat_reply_fallback_when_unconfigured(app_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    req = urllib.request.Request(
        f"{app_server}/api/chat_reply",
        data=json.dumps({"history": [{"role": "user", "content": "Hi"}], "fallback": "How have you been sleeping?"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    res = json.loads(urllib.request.urlopen(req).read())
    assert res["source"] == "scripted"
    assert res["reply"] == "How have you been sleeping?"
