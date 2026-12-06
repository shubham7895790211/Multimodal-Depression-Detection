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

Both nested ({pid}_P/) and flat layouts are supported.
"""
import argparse
import os
import numpy as np
import pandas as pd

# Import lazily in functions to avoid circular imports with src.preprocessing.transcripts


class TranscriptError(ValueError):
    """Raised when transcript parsing or validation fails."""
    pass


def chunk_stats(arr: np.ndarray, K: int, with_std: bool = True, source: str = "") -> np.ndarray:
    """(T, D) frame array -> (K, D) or (K, 2D) by splitting time into K chunks.

    Raises ValueError if T == 0 to prevent silent all-zero features.
    """
    if arr.shape[0] == 0:
        raise ValueError(
            f"{source or 'input'}: no frames available to featurise; refusing to "
            f"emit an all-zero feature block."
        )
    T = arr.shape[0]
    if T < K:  # too short: repeat frames so every chunk has something
        arr = arr[np.linspace(0, T - 1, K).round().astype(int)]
    out = []
    for c in np.array_split(arr, K):
        f = c.mean(0)
        out.append(np.concatenate([f, c.std(0)]) if with_std else f)
    return np.asarray(out, dtype=np.float32)


def participant_segments(transcript_path: str) -> pd.DataFrame:
    """Read transcript and return only participant utterances with valid spans."""
    if not os.path.exists(transcript_path):
        raise TranscriptError(f"transcript not found: {transcript_path}")
    df = pd.read_csv(transcript_path, sep="\t")
    df = df[df["speaker"].astype(str).str.lower() == "participant"].dropna(subset=["value"])
    # Reject spans with stop < start (corrupted timing) so they don't create empty chunks.
    if not df.empty:
        bad = df["stop_time"] < df["start_time"]
        if bad.any():
            raise TranscriptError(f"{transcript_path}: stop < start in participant utterance")
    if df.empty:
        raise TranscriptError(f"{transcript_path}: no participant utterances (or all dropped)")
    return df


def time_mask(times: np.ndarray, segs: list) -> np.ndarray:
    """Return boolean mask for frames within any (start, stop) segment."""
    m = np.zeros(len(times), dtype=bool)
    for s, e in segs:
        m |= (times >= s) & (times <= e)
    return m


def text_features(df: pd.DataFrame, K: int, tok, model, device: str) -> np.ndarray:
    """Extract DistilRoBERTa mean-pooled embeddings from participant utterances."""
    import torch
    utts = [str(v) for v in df["value"].tolist() if str(v).strip()]
    if not utts:
        raise ValueError("no participant utterances for text embedding")
    embs = []
    with torch.no_grad():
        for i in range(0, len(utts), 32):
            enc = tok(utts[i:i + 32], padding=True, truncation=True, max_length=128,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1)
            embs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return chunk_stats(np.concatenate(embs), K, with_std=False)


def audio_features(path: str, segs: list, K: int) -> np.ndarray:
    """Extract COVAREP mean+std features from voiced participant speech."""
    a = pd.read_csv(path, header=None).values.astype(np.float32)
    times = np.arange(len(a)) / 100.0  # COVAREP is 100 Hz
    keep = time_mask(times, segs)
    if a.shape[1] > 1:  # column index 1 is the voiced/unvoiced flag
        voiced = a[:, 1] == 1
        if (keep & voiced).sum() > K:
            keep &= voiced
    a = np.nan_to_num(a[keep], nan=0.0, posinf=0.0, neginf=0.0)
    return chunk_stats(a, K, source=str(path))


def visual_features(path: str, segs: list, K: int) -> np.ndarray:
    """Extract 3D landmark mean+std features masked to participant speech.

    Expected format: whitespace-separated with header, columns:
    confidence success timestamp x0-x67 y0-y67 z0-z67

    Validates landmark count (must be 68) and success column.
    """
    from src.preprocessing.landmarks import load_clnf_landmarks, LandmarkFormatError

    # Sniff first non-comment line so comma-separated real DAIC files use the fast C engine.
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        header = next((ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")), "")
    if "," in header:
        v = pd.read_csv(path, sep=",", engine="c", comment="#", skipinitialspace=True)
    else:
        v = pd.read_csv(path, sep=r"\s+", engine="python", comment="#")
    v.columns = [str(c).strip().lower().rstrip(",") for c in v.columns]

    if "success" not in v.columns:
        raise LandmarkFormatError(f"{path}: missing 'success' column")
    if "timestamp" not in v.columns:
        raise LandmarkFormatError(f"{path}: missing 'timestamp' column")

    # Get timestamps and success mask
    times = v["timestamp"].values
    success_mask = v["success"].values == 1

    # Find xyz columns
    xyz = [c for c in v.columns if c[0] in "xyz" and c[1:].isdigit()]
    if not xyz:
        raise LandmarkFormatError(f"{path}: no landmark columns found matching pattern x0..z67")

    # Check landmark count from column names (e.g., x67 -> 68 landmarks)
    landmark_count = max(int(c[1:]) for c in xyz if c[0] == 'x') + 1
    if landmark_count != 68:
        raise LandmarkFormatError(f"{path}: expected 68 landmarks, found {landmark_count}")

    # Filter to successful frames, then to speech segments
    v_success = v[success_mask]
    times_success = v_success["timestamp"].values

    # Time mask against speech segments
    keep = time_mask(times_success, segs)

    if not keep.any():
        raise ValueError(f"{path}: no landmark frames fall within participant speech spans")

    # Extract landmark values, apply mask
    x = v_success.loc[keep, xyz].values.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    return chunk_stats(x, K, source=str(path))


def read_labels(daic_dir: str) -> pd.DataFrame:
    """Read split CSVs and return combined DataFrame with pid, split, label, score."""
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


def _find_session_file(pid: str, suffix: str, daic_dir: str) -> str | None:
    """Find a session file, supporting both nested and flat layouts."""
    nested_d = os.path.join(daic_dir, f"{pid}_P")
    nested_p = os.path.join(nested_d, f"{pid}{suffix}")
    if os.path.exists(nested_p):
        return nested_p
    flat_p = os.path.join(daic_dir, f"{pid}{suffix}")
    if os.path.exists(flat_p):
        return flat_p
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Extract text/audio/visual features from DAIC-WOZ sessions"
    )
    parser.add_argument("--daic_dir", required=True,
                        help="DAIC-WOZ root folder (contains split CSVs + _P folders OR flat layout)")
    parser.add_argument("--out_dir", default="features")
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--text_model", default="distilroberta-base")
    parser.add_argument("--no_text", action="store_true",
                        help="skip text (DistilRoBERTa) feature extraction")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load labels and normalize participant IDs (strip .0 suffix from int conversions)
    labels = read_labels(args.daic_dir)
    tok = model = device = None
    if not args.no_text:
        import torch
        from transformers import AutoTokenizer, AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[info] text encoder: {args.text_model} on {device}")
        tok = AutoTokenizer.from_pretrained(args.text_model)
        model = AutoModel.from_pretrained(args.text_model).to(device).eval()

    skipped_missing = 0
    skipped_error = 0
    kept = []

    for _, row in labels.iterrows():
        pid_raw = row["pid"]
        # IDs from CSV may come as '300.0'; strip the '.0' suffix and keep as int.
        pid = int(pid_raw) if "." in str(pid_raw) else int(pid_raw)
        pid_str = str(pid)  # for file discovery (folders are named like "300_P")

        required = {
            "_TRANSCRIPT.csv": _find_session_file(pid_str, "_TRANSCRIPT.csv", args.daic_dir),
            "_COVAREP.csv": _find_session_file(pid_str, "_COVAREP.csv", args.daic_dir),
            "_CLNF_features3D.txt": _find_session_file(pid_str, "_CLNF_features3D.txt", args.daic_dir),
        }
        missing = [f"{pid_str}{suffix}" for suffix, path in required.items() if path is None]
        if missing:
            print(f"[skip] {pid}: missing {' / '.join(missing)} ({row['split']})")
            skipped_missing += 1
            continue
        tp, ap_, vp = required["_TRANSCRIPT.csv"], required["_COVAREP.csv"], required["_CLNF_features3D.txt"]

        out_path = os.path.join(args.out_dir, f"{pid_str}.npz")
        if os.path.exists(out_path):
            print(f"[cached] {pid}")
            kept.append(pid)
            continue

        try:
            df = participant_segments(tp)
            segs = list(zip(df["start_time"], df["stop_time"]))

            # Audio features
            audio = audio_features(ap_, segs, args.K)

            # Visual features
            vis = visual_features(vp, segs, args.K)

            # Text features (DistilRoBERTa embeddings)
            if model is not None:
                text = text_features(df, args.K, tok, model, device)
            else:
                # --no_text: skip embeddings, create placeholder zeros
                text = np.zeros((args.K, 768), dtype=np.float32)

            np.savez_compressed(out_path, text=text, audio=audio, visual=vis)
            kept.append(pid)
            print(f"[ok] {pid}")

        except Exception as e:
            print(f"[error] {pid}: {type(e).__name__}: {e}")
            skipped_error += 1

    labels[labels["pid"].isin(kept)].to_csv(os.path.join(args.out_dir, "labels.csv"), index=False)
    print(f"done: {len(kept)} sessions extracted, {skipped_missing} skipped (missing), {skipped_error} skipped (errors)")


if __name__ == "__main__":
    main()