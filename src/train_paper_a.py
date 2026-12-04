"""
Paper A training & evaluation: 3D landmark pseudo-images -> CNN-LSTM.

Config-driven runner implementing ``configs/paper_a_daic.yaml`` (and ablation
configs such as ``configs/paper_a_ablation_papertext.yaml``).

Example:
  python -m src.train_paper_a --config configs/paper_a_daic.yaml --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .config import PROJECT_ROOT, load_config, resolve_path
from .datasets.base import Modality, Session, Split
from .datasets.daic_woz import DAICWOZLoader
from .landmark_cnn_lstm import PaperACNNLSTM
from .preprocessing.landmarks import load_clnf_landmarks
from .preprocessing.pseudo_images import build_pseudo_images, to_chw
from .reproducibility import set_seed
from .train import metrics


class PseudoImageDataset(Dataset):
    """Lazy-loading dataset of cached ``(T, 3, H, W)`` float32 pseudo-images."""

    def __init__(self, items: Sequence[Tuple[Path, int, str]]) -> None:
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        npy_path, label, pid = self.items[idx]
        arr = np.load(npy_path)
        return {
            "frames": torch.from_numpy(arr.copy()),
            "label": torch.tensor(label, dtype=torch.float32),
            "pid": pid,
        }


def prepare_pseudo_image_cache(
    sessions: Sequence[Session],
    cache_dir: Path,
    *,
    frames: int,
    image_size: int,
    sampling: str,
    pad: str,
) -> Dict[Split, List[Tuple[Path, int, str]]]:
    """Build (if not already cached) ``(T, 3, H, W)`` .npy files per participant."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[Split, List[Tuple[Path, int, str]]] = {
        Split.TRAIN: [],
        Split.DEV: [],
        Split.TEST: [],
    }
    skipped = 0
    for s in sessions:
        vis_path = s.paths.get(Modality.VISUAL.value)
        if vis_path is None or not vis_path.exists() or not s.has_label:
            skipped += 1
            continue
        out_path = cache_dir / f"{s.participant_id}.npy"
        if not out_path.exists():
            landmarks = load_clnf_landmarks(vis_path)
            imgs = build_pseudo_images(
                landmarks,
                frames=frames,
                image_size=image_size,
                sample=sampling,
                pad=pad,
            )
            np.save(out_path, to_chw(imgs).astype(np.float32))
        splits[s.split].append((out_path, int(s.label), s.participant_id))
    print(
        f"[cache] ready: train={len(splits[Split.TRAIN])}, "
        f"dev={len(splits[Split.DEV])}, test={len(splits[Split.TEST])}, "
        f"skipped={skipped}"
    )
    return splits


def paper_a_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    *,
    bce_enabled: bool = True,
    focal_enabled: bool = True,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Combined class-weighted BCE + unweighted focal loss from ``paper_a_daic.yaml``."""
    logits_1d = logits.squeeze(-1)
    total = logits_1d.new_tensor(0.0)
    if bce_enabled:
        total = total + F.binary_cross_entropy_with_logits(
            logits_1d, targets, pos_weight=pos_weight
        )
    if focal_enabled:
        bce_raw = F.binary_cross_entropy_with_logits(
            logits_1d, targets, reduction="none"
        )
        probs = torch.sigmoid(logits_1d)
        pt = torch.where(targets == 1.0, probs, 1.0 - probs)
        total = total + (((1.0 - pt) ** focal_gamma) * bce_raw).mean()
    return total


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Return predicted probabilities and integer labels for a loader."""
    model.eval()
    probs, ys = [], []
    for batch in loader:
        frames = batch["frames"].to(device)
        logits, _ = model(frames)
        probs.append(torch.sigmoid(logits.squeeze(-1)).cpu().numpy())
        ys.append(batch["label"].numpy().astype(int))
    return np.concatenate(probs), np.concatenate(ys)


def calibrate_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    lo: float = 0.1,
    hi: float = 0.9,
    steps: int = 100,
) -> Tuple[float, float]:
    """Select probability threshold on ``dev`` maximizing macro-F1."""
    ths = np.linspace(lo, hi, steps)
    f1s = [f1_score(labels, probs >= t, average="macro", zero_division=0) for t in ths]
    best_idx = int(np.argmax(f1s))
    return float(ths[best_idx]), float(f1s[best_idx])


def run_seed(
    cfg: Dict[str, Any],
    splits: Dict[Split, List[Tuple[Path, int, str]]],
    seed: int,
    tag: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Train and evaluate one seed of Paper A CNN-LSTM."""
    set_seed(seed, deterministic=bool(cfg.get("runtime", {}).get("deterministic", True)))

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    num_workers = int(cfg.get("runtime", {}).get("num_workers", 0))
    tr_loader = DataLoader(
        PseudoImageDataset(splits[Split.TRAIN]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    dv_loader = DataLoader(
        PseudoImageDataset(splits[Split.DEV]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    te_loader = DataLoader(
        PseudoImageDataset(splits[Split.TEST]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    m_cfg = cfg["model"]
    lstm_cfg = m_cfg["lstm"]
    model = PaperACNNLSTM(
        conv_channels=tuple(m_cfg["conv_channels"]),
        pool_after_conv=tuple(m_cfg["pool_after_conv"]),
        lstm_hidden=int(lstm_cfg["hidden_size"]),
        lstm_layers=int(lstm_cfg["num_layers"]),
        bidirectional=bool(lstm_cfg["bidirectional"]),
        dropout=float(m_cfg["dropout"]),
    ).to(device)

    opt_cfg = cfg["optimiser"]
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
    )

    y_train = np.array([lbl for _, lbl, _ in splits[Split.TRAIN]])
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = int((y_train == 0).sum())
    pos_weight = torch.tensor(n_neg / n_pos, dtype=torch.float32, device=device)

    loss_cfg = cfg["loss"]
    th_cfg = cfg["threshold"]
    th_lo, th_hi = float(th_cfg["search_range"][0]), float(th_cfg["search_range"][1])
    th_steps = int(th_cfg["steps"])

    epochs = int(tr_cfg["epochs"])
    patience = int(tr_cfg["early_stopping_patience"])
    grad_clip = float(tr_cfg["grad_clip"])

    best_f1 = -1.0
    best_th = 0.5
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            frames = batch["frames"].to(device)
            targets = batch["label"].to(device)
            opt.zero_grad()
            logits, _ = model(frames)
            loss = paper_a_loss(
                logits,
                targets,
                pos_weight,
                bce_enabled=bool(loss_cfg["bce"]["enabled"]),
                focal_enabled=bool(loss_cfg["focal"]["enabled"]),
                focal_gamma=float(loss_cfg["focal"]["gamma"]),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        dv_p, dv_y = predict_probs(model, dv_loader, device)
        th, f1 = calibrate_threshold(dv_p, dv_y, lo=th_lo, hi=th_hi, steps=th_steps)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"seed {seed}: early stop at epoch {epoch} (best dev F1={best_f1:.3f})",
                    flush=True,
                )
                break
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"seed {seed} epoch {epoch}/{epochs}: dev macro-F1={f1:.3f} (best={best_f1:.3f})",
                flush=True,
            )

    model.load_state_dict(best_state)
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": best_state, "threshold": best_th, "seed": seed, "config": cfg},
        ckpt_dir / f"{tag}_seed{seed}.pt",
    )

    te_p, te_y = predict_probs(model, te_loader, device)
    res = metrics(te_p, te_y, best_th)
    res["seed"] = seed
    res["dev_f1_macro"] = best_f1
    res["threshold"] = best_th
    res["granularity"] = cfg["evaluation"]["granularity"]
    print(
        f"seed {seed}: dev macro-F1={best_f1:.3f} th={best_th:.2f}  "
        f"test macro-F1={res['f1_macro']:.3f} AUC={res['auc']:.3f}"
    )
    return res


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_a_daic.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "paper_a_pseudo_images",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.patience is not None:
        cfg["training"]["early_stopping_patience"] = args.patience
    seeds = args.seeds or [int(cfg.get("seed", 42))]
    tag = args.tag or str(cfg.get("experiment", "paper_a_daic"))
    device = torch.device(cfg.get("runtime", {}).get("device", "cpu"))

    loader = DAICWOZLoader(resolve_path(cfg, "dataset_root"))
    sessions = loader.load_index()

    vis_cfg = cfg["visual"]["pseudo_images"]
    splits = prepare_pseudo_image_cache(
        sessions,
        args.cache_dir,
        frames=int(vis_cfg["frames"]),
        image_size=int(vis_cfg["image_size"]),
        sampling=str(vis_cfg["sampling"]),
        pad=str(vis_cfg["pad"]),
    )

    rows = [run_seed(cfg, splits, seed, tag, device) for seed in seeds]
    raw = pd.DataFrame(rows)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(results_dir / f"{tag}_raw.csv", index=False)

    metric_cols = [
        "f1_macro",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "auc",
        "pr_auc",
    ]
    summary = raw[metric_cols].agg(["mean", "std"]).T.round(3)
    summary["granularity"] = cfg["evaluation"]["granularity"]
    summary.to_csv(results_dir / f"{tag}.csv")
    print("\nPaper A summary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
