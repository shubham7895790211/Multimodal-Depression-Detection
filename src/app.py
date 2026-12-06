

"""
Lightweight local web UI + inference backend for BT0639 Multimodal Depression Detection.

Uses Python's built-in ``http.server.ThreadingHTTPServer`` (no extra web packages
required). Serves ``src/web_ui.html`` at ``/`` and JSON inference endpoints at:
  - GET  /api/participants
  - GET  /api/summaries
  - POST /api/predict
  - POST /api/predict_text

Launch:
  python -m src.app --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch

from .config import PROJECT_ROOT
from .data import MODS, load_daic
from .extract_features import (
    audio_features,
    chunk_stats,
    participant_segments,
    text_features,
    visual_features,
)
from .model import RobustFusion
from .symptom_evidence import extract_symptom_evidence

_CRISIS_TERMS = (
    "suicide",
    "kill myself",
    "end my life",
    "want to die",
    "self harm",
    "self-harm",
    "hurt myself",
)
_HTML_PATH = Path(__file__).resolve().parent / "web_ui.html"
_DEFAULT_CKPTS = {
    "with_dropout": PROJECT_ROOT / "results" / "checkpoints" / "with_dropout_seed2.pt",
    "no_dropout": PROJECT_ROOT / "results" / "checkpoints" / "no_dropout_seed1.pt",
}


class InferenceState:
    """Holds standardized test samples, train text stats, and loaded checkpoints."""

    def __init__(self, feature_dir: Path) -> None:
        self.feature_dir = feature_dir
        self.splits = load_daic(str(feature_dir))
        self.test_by_pid = {s["pid"]: s for s in self.splits["test"]}
        self.dims = {m: self.splits["train"][0][m].shape[1] for m in MODS}
        self.K = self.splits["train"][0]["text"].shape[0]

        # Compute raw train mean/std per modality for standardizing uploaded sessions.
        lab = pd.read_csv(feature_dir / "labels.csv")
        train_pids = [int(r.pid) for _, r in lab.iterrows() if r.split == "train"]
        train_npzs = [np.load(feature_dir / f"{pid}.npz") for pid in train_pids]
        self.norm_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for m in MODS:
            raw_m = np.concatenate([z[m] for z in train_npzs], axis=0)
            self.norm_stats[m] = (raw_m.mean(0), raw_m.std(0) + 1e-6)

        self.models: Dict[str, Tuple[RobustFusion, float]] = {}
        for key, path in _DEFAULT_CKPTS.items():
            if path.exists():
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                model = RobustFusion(
                    ckpt["feature_dims"],
                    d=int(ckpt["model_dim"]),
                    dropout=float(ckpt["dropout"]),
                )
                model.load_state_dict(ckpt["model_state_dict"], strict=False)
                model.eval()
                self.models[key] = (model, float(ckpt["threshold"]))

        self._text_encoder: Tuple[Any, Any] | None = None
        self._enc_lock = threading.Lock()

    def _get_text_encoder(self) -> Tuple[Any, Any]:
        if self._text_encoder is None:
            with self._enc_lock:
                if self._text_encoder is None:
                    from transformers import AutoModel, AutoTokenizer

                    tok = AutoTokenizer.from_pretrained("distilroberta-base")
                    enc = AutoModel.from_pretrained("distilroberta-base").eval()
                    self._text_encoder = (tok, enc)
        return self._text_encoder

    @torch.no_grad()
    def predict_sample(
        self, sample: Dict[str, np.ndarray], modalities: list[str], model_key: str
    ) -> Dict[str, Any]:
        if model_key not in self.models:
            raise KeyError(f"Unknown or missing model checkpoint: {model_key}")
        model, threshold = self.models[model_key]
        avail = torch.zeros(1, len(MODS), dtype=torch.float32)
        for i, m in enumerate(MODS):
            if m in modalities:
                avail[0, i] = 1.0
        if avail.sum() == 0:
            raise ValueError("Select at least one modality.")
        batch = {m: torch.from_numpy(sample[m]).unsqueeze(0).float() for m in MODS}
        logits, weights = model(batch, avail)
        prob = float(torch.softmax(logits, dim=-1)[0, 1].item())
        w_dict = {m: float(weights[0, i].item()) for i, m in enumerate(MODS)}
        pred = int(prob >= threshold)
        return {
            "probability": prob,
            "threshold": threshold,
            "predicted_label": pred,
            "modality_weights": w_dict,
        }

    @torch.no_grad()
    def predict_uploaded_files(
        self,
        *,
        transcript_text: str | None,
        covarep_text: str | None,
        clnf_text: str | None,
        model_key: str,
    ) -> Dict[str, Any]:
        """Extract features from uploaded raw modality files and run multimodal inference."""
        modalities: list[str] = []
        sample = {
            m: np.zeros((self.K, self.dims[m]), dtype=np.float32) for m in MODS
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            segs = [(0.0, 1e9)]
            if transcript_text and transcript_text.strip():
                tp = tmp / "upload_TRANSCRIPT.csv"
                tp.write_text(transcript_text, encoding="utf-8")
                # Detect DAIC-style tab-separated transcript vs plain .txt file.
                first_line = transcript_text.lstrip().splitlines()[0].lower()
                tok, enc = self._get_text_encoder()
                if "\t" in first_line and "speaker" in first_line and "value" in first_line:
                    df = participant_segments(str(tp))
                    segs = list(zip(df["start_time"], df["stop_time"]))
                    raw_t = text_features(df, self.K, tok, enc, "cpu")
                else:
                    import re

                    lines = [ln.strip() for ln in transcript_text.splitlines() if ln.strip()]
                    if len(lines) == 1:
                        lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", lines[0]) if s.strip()]
                    df = pd.DataFrame({"value": lines})
                    raw_t = text_features(df, self.K, tok, enc, "cpu")
                mu, sd = self.norm_stats["text"]
                sample["text"] = ((raw_t - mu) / sd).astype(np.float32)
                modalities.append("text")

            if covarep_text and covarep_text.strip():
                first_audio = covarep_text.lstrip().splitlines()[0].lower()
                if "speaker" in first_audio or "start_time" in first_audio or "timestamp" in first_audio:
                    raise ValueError(
                        "The file in 'Voice Audio Features' appears to be a transcript or facial landmark file, not a numeric audio feature CSV (*_COVAREP.csv)."
                    )
                ap = tmp / "upload_COVAREP.csv"
                ap.write_text(covarep_text, encoding="utf-8")
                raw_a = audio_features(str(ap), segs, self.K)
                mu, sd = self.norm_stats["audio"]
                sample["audio"] = ((raw_a - mu) / sd).astype(np.float32)
                modalities.append("audio")

            if clnf_text and clnf_text.strip():
                first_vis = clnf_text.lstrip().splitlines()[0].lower()
                if "speaker" in first_vis and "start_time" in first_vis:
                    raise ValueError(
                        "The file in 'Facial Cues' appears to be a transcript file, not a 3D facial landmark file (*_CLNF_features3D.txt)."
                    )
                vp = tmp / "upload_CLNF_features3D.txt"
                vp.write_text(clnf_text, encoding="utf-8")
                raw_v = visual_features(str(vp), segs, self.K)
                mu, sd = self.norm_stats["visual"]
                sample["visual"] = ((raw_v - mu) / sd).astype(np.float32)
                modalities.append("visual")

        if not modalities:
            raise ValueError("Upload at least one modality file (Transcript, COVAREP, or CLNF).")
        res = self.predict_sample(sample, modalities, model_key)
        res["modalities_used"] = modalities
        return res

    @torch.no_grad()
    def predict_utterances(
        self, utterances: list[str], model_key: str
    ) -> Dict[str, Any]:
        """Analyze accumulated conversational utterances via DistilRoBERTa + RobustFusion."""
        cleaned = [str(u).strip() for u in utterances if str(u).strip()]
        if not cleaned:
            raise ValueError("At least one utterance is required.")
        tok, enc = self._get_text_encoder()
        df = pd.DataFrame({"value": cleaned})
        raw_t = text_features(df, self.K, tok, enc, "cpu")
        mu, sd = self.norm_stats["text"]
        sample = {
            m: np.zeros((self.K, self.dims[m]), dtype=np.float32) for m in MODS
        }
        sample["text"] = ((raw_t - mu) / sd).astype(np.float32)
        res = self.predict_sample(sample, ["text"], model_key)
        joined = " ".join(cleaned).lower()
        res["turns_analyzed"] = len(cleaned)
        res["crisis_flag"] = any(term in joined for term in _CRISIS_TERMS)
        res["symptom_evidence"] = extract_symptom_evidence(utterances, source="chatbot")
        return res


_ELLIE_SYSTEM_PROMPT = (
    "You are MindPulse, a warm, focused wellbeing check-in interviewer. "
    "Respond in 1 to 2 complete plain-text sentences only (no markdown, no bullet "
    "points, no <think> tags). First, briefly acknowledge what the user just shared. "
    "Second, ask ONE clear, open-ended question about a PHQ-8 wellbeing area not "
    "yet covered in the conversation: (1) interest or enjoyment in activities, "
    "(2) mood or feeling down, (3) sleep quality, (4) energy or fatigue, "
    "(5) appetite, (6) self-worth or guilt, (7) concentration, or "
    "(8) restlessness or feeling slowed down. Always finish your sentence and end "
    "with a question mark. Never diagnose, prescribe, or claim to be a clinician."
)


def generate_llm_reply(
    history: list[Dict[str, str]], fallback_question: str
) -> Dict[str, Any]:
    """Call an OpenAI-compatible chat completions API if configured, else fallback."""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if not base_url and api_key.startswith("freellmapi-"):
        base_url = "http://localhost:3001/v1"
    model = os.environ.get("LLM_MODEL", "auto:fast").strip() or "auto:fast"
    if not api_key or not base_url:
        msg = "Set LLM_API_KEY and LLM_BASE_URL before starting src.app"
        print(f"[chat_reply] scripted fallback: {msg}", flush=True)
        return {
            "reply": fallback_question,
            "source": "scripted",
            "reason": msg,
        }

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    messages = [{"role": "system", "content": _ELLIE_SYSTEM_PROMPT}] + history
    req_payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.5,
        "max_tokens": 180,
    }
    body = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "MindPulse/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_text = payload["choices"][0]["message"]["content"]
        text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()
        if len(text) >= 12:
            return {"reply": text, "source": "llm", "model": model}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        print(f"[chat_reply] HTTP {exc.code} from {endpoint}: {detail}", flush=True)
        return {"reply": fallback_question, "source": "scripted", "error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:
        print(f"[chat_reply] error calling {endpoint}: {exc}", flush=True)
        return {"reply": fallback_question, "source": "scripted", "error": str(exc)}
    return {"reply": fallback_question, "source": "scripted"}


def _read_summaries() -> list[Dict[str, str]]:
    rows: list[Dict[str, str]] = []
    sum_dir = PROJECT_ROOT / "results" / "summaries"
    for label, fname in (
        ("Paper B (dropout=0.3)", "with_dropout_ablation.csv"),
        ("Paper B (dropout=0.0)", "no_dropout_ablation.csv"),
    ):
        p = sum_dir / fname
        if p.exists():
            df = pd.read_csv(p, header=[0, 1], index_col=0)
            for subset in ("text", "text+audio", "text+audio+visual", "visual"):
                if subset in df.index:
                    rows.append(
                        {
                            "name": f"{label} — {subset}",
                            "f1": f"{df.loc[subset, ('f1_macro', 'mean')]:.3f} +/- {df.loc[subset, ('f1_macro', 'std')]:.3f}",
                            "auc": f"{df.loc[subset, ('auc', 'mean')]:.3f} +/- {df.loc[subset, ('auc', 'std')]:.3f}",
                            "pr_auc": f"{df.loc[subset, ('pr_auc', 'mean')]:.3f} +/- {df.loc[subset, ('pr_auc', 'std')]:.3f}",
                        }
                    )
    pa = sum_dir / "paper_a_daic_woz.csv"
    if pa.exists():
        df = pd.read_csv(pa, index_col=0)
        rows.append(
            {
                "name": "Paper A (CNN-LSTM visual-only, seed=42)",
                "f1": f"{df.loc['f1_macro', 'mean']:.3f}",
                "auc": f"{df.loc['auc', 'mean']:.3f}",
                "pr_auc": f"{df.loc['pr_auc', 'mean']:.3f}",
            }
        )
    return rows


def make_handler(state: InferenceState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                html = _HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/participants":
                parts = [
                    {"pid": s["pid"], "label": s["label"]}
                    for s in sorted(state.splits["test"], key=lambda x: x["pid"])
                ]
                self._send_json({"participants": parts})
            elif self.path == "/api/summaries":
                self._send_json({"rows": _read_summaries()})
            else:
                self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
                if self.path == "/api/predict":
                    pid = int(data["pid"])
                    if pid not in state.test_by_pid:
                        self._send_json({"error": f"Unknown test pid: {pid}"}, status=404)
                        return
                    sample = state.test_by_pid[pid]
                    res = state.predict_sample(
                        sample,
                        list(data.get("modalities", MODS)),
                        str(data.get("model", "with_dropout")),
                    )
                    res["true_label"] = int(sample["label"])
                    res["correct"] = res["predicted_label"] == res["true_label"]
                    self._send_json(res)
                elif self.path == "/api/predict_upload":
                    res = state.predict_uploaded_files(
                        transcript_text=data.get("transcript"),
                        covarep_text=data.get("covarep"),
                        clnf_text=data.get("clnf"),
                        model_key=str(data.get("model", "with_dropout")),
                    )
                    self._send_json(res)
                elif self.path == "/api/chat_analyze":
                    res = state.predict_utterances(
                        list(data.get("utterances", [])),
                        str(data.get("model", "with_dropout")),
                    )
                    self._send_json(res)
                elif self.path == "/api/chat_reply":
                    res = generate_llm_reply(
                        list(data.get("history", [])),
                        str(data.get("fallback", "")),
                    )
                    self._send_json(res)
                else:
                    self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                print(f"[POST {self.path}] error: {type(exc).__name__}: {exc}", flush=True)
                try:
                    self._send_json({"error": str(exc)}, status=400)
                except (ConnectionAbortedError, BrokenPipeError):
                    pass

        def log_message(self, format: str, *args: Any) -> None:
            return  # keep console clean

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--feature_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "daic_features",
    )
    args = parser.parse_args(argv)

    state = InferenceState(args.feature_dir)
    threading.Thread(target=state._get_text_encoder, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    has_key = bool(os.environ.get("LLM_API_KEY", "").strip())
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if has_key:
        print(f"LLM interviewer: enabled (base_url={base_url or 'http://localhost:3001/v1'}, model={os.environ.get('LLM_MODEL', 'auto')})", flush=True)
    else:
        print("LLM interviewer: scripted fallback (LLM_API_KEY not set in this shell)", flush=True)
    print(f"Serving depression detection UI at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
