"""
Stage 1 (run ONCE): turn raw DAIC-WOZ session files into small cached features.

For every session we produce K segments per modality (default K=16):
  text   : DistilRoBERTa/RoBERTa mean-pooled embedding of participant utterances   (768-d)
  audio  : mean+std of COVAREP frames (participant speech only, voiced frames)     (2*74-d)
  visual : mean+std of CLNF 3D landmarks (participant speech only, success frames) (2*204-d)

Output:  <out_dir>/<pid>.npz  (text, audio, visual each of shape (K, D))
         <out_dir>/labels.csv (pid, split, label, score)

Usage:
  python -m src.extract_features --daic_dir /path/to/DAIC-WOZ --out_dir features
  (add --no_text to skip the transformer if you only want audio/visual first)

Expected DAIC-WOZ layout:
  <daic_dir>/300_P/300_TRANSCRIPT.csv, 300_COVAREP.csv, 300_CLNF_features3D.txt
  <daic_dir>/train_split_Depression_AVEC2017.csv, dev_split_Depression_AVEC2017.csv,
  <daic_dir>/full_test_split.csv
"""
import argparse
import os
import numpy as np
import pandas as pd


def chunk_stats(arr, K, with_std=True):
    """(T, D) frame array -> (K, D) or (K, 2D) by splitting time into K chunks."""
    if arr.shape[0] == 0:
        d = arr.shape[1] * (2 if with_std else 1)
        return np.zeros((K, d), dtype=np.float32)
    T = arr.shape[0]
    if T < K:  # too short: repeat frames so every chunk has something
        arr = arr[np.linspace(0, T - 1, K).round().astype(int)]
    out = []
    for c in np.array_split(arr, K):
        f = c.mean(0)
        out.append(np.concatenate([f, c.std(0)]) if with_std else f)
    return np.asarray(out, dtype=np.float32)


def participant_segments(transcript_path):
    df = pd.read_csv(transcript_path, sep="\t")
    df = df[df["speaker"].astype(str).str.lower() == "participant"].dropna(subset=["value"])
    return df


def time_mask(times, segs):
    m = np.zeros(len(times), dtype=bool)
    for s, e in segs:
        m |= (times >= s) & (times <= e)
    return m


def text_features(df, K, tok, model, device):
    import torch
    utts = [str(v) for v in df["value"].tolist() if str(v).strip()]
    if not utts:
        return np.zeros((K, model.config.hidden_size), dtype=np.float32)
    embs = []
    with torch.no_grad():
        for i in range(0, len(utts), 32):
            enc = tok(utts[i:i + 32], padding=True, truncation=True, max_length=128,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1)
            embs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return chunk_stats(np.concatenate(embs), K, with_std=False)


def audio_features(path, segs, K):
    a = pd.read_csv(path, header=None).values.astype(np.float32)
    times = np.arange(len(a)) / 100.0  # COVAREP is 100 Hz
    keep = time_mask(times, segs)
    if a.shape[1] > 1:  # column index 1 is the voiced/unvoiced flag (verify on your copy)
        voiced = a[:, 1] == 1
        if (keep & voiced).sum() > K:
            keep &= voiced
    a = np.nan_to_num(a[keep], nan=0.0, posinf=0.0, neginf=0.0)
    return chunk_stats(a, K)


def visual_features(path, segs, K):
    v = pd.read_csv(path, skipinitialspace=True)
    v.columns = [c.strip().lower() for c in v.columns]
    xyz = [c for c in v.columns if c[0] in "xyz" and c[1:].isdigit()]
    times = v["timestamp"].values
    keep = time_mask(times, segs)
    if "success" in v.columns:
        keep &= v["success"].values == 1
    x = np.nan_to_num(v.loc[keep, xyz].values.astype(np.float32))
    return chunk_stats(x, K)


def read_labels(daic_dir):
    rows = []
    for fname, split in [("train_split_Depression_AVEC2017.csv", "train"),
                         ("dev_split_Depression_AVEC2017.csv", "dev"),
                         ("full_test_split.csv", "test")]:
        p = os.path.join(daic_dir, fname)
        if not os.path.exists(p):
            print(f"[warn] missing {fname}")
            continue
        df = pd.read_csv(p)
        cols = {c.lower(): c for c in df.columns}
        binc = next(c for l, c in cols.items() if "binary" in l)
        scc = next(c for l, c in cols.items() if "score" in l)
        for _, r in df.iterrows():
            rows.append(dict(pid=int(r["Participant_ID"]), split=split,
                             label=int(r[binc]), score=float(r[scc])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daic_dir", required=True)
    ap.add_argument("--out_dir", default="features")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--text_model", default="distilroberta-base")  # CPU friendly; use roberta-base if you can
    ap.add_argument("--no_text", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    labels = read_labels(a.daic_dir)
    tok = model = device = None
    if not a.no_text:
        import torch
        from transformers import AutoTokenizer, AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(a.text_model)
        model = AutoModel.from_pretrained(a.text_model).to(device).eval()

    kept = []
    for pid in labels["pid"]:
        d = os.path.join(a.daic_dir, f"{pid}_P")
        tp = os.path.join(d, f"{pid}_TRANSCRIPT.csv")
        ap_ = os.path.join(d, f"{pid}_COVAREP.csv")
        vp = os.path.join(d, f"{pid}_CLNF_features3D.txt")
        if not all(os.path.exists(p) for p in (tp, ap_, vp)):
            print(f"[skip] {pid}: missing files")
            continue
        out = os.path.join(a.out_dir, f"{pid}.npz")
        if os.path.exists(out):
            kept.append(pid)
            continue
        df = participant_segments(tp)
        segs = list(zip(df["start_time"], df["stop_time"]))
        feats = dict(audio=audio_features(ap_, segs, a.K),
                     visual=visual_features(vp, segs, a.K))
        feats["text"] = (text_features(df, a.K, tok, model, device) if model is not None
                         else np.zeros((a.K, 768), dtype=np.float32))
        np.savez_compressed(out, **feats)
        kept.append(pid)
        print(f"[ok] {pid}")
    labels[labels["pid"].isin(kept)].to_csv(os.path.join(a.out_dir, "labels.csv"), index=False)
    print(f"done: {len(kept)} sessions")


if __name__ == "__main__":
    main()
