"""
Stage 2: train the fusion model on cached features and run the modality ablation.

Examples
  python -m src.train --data synthetic --epochs 15 --seeds 0 1          # smoke test, no data needed
  python -m src.train --data daic --feature_dir features --mod_dropout 0.3 --seeds 0 1 2 3 4
  python -m src.train --data daic --feature_dir features --mod_dropout 0.0 --tag no_dropout ...

Outputs results/<tag>_ablation.csv : mean/std over seeds for all 7 modality subsets.
Comparing mod_dropout 0.0 vs 0.3 on the missing-modality rows is the core robustness result.
"""
import argparse
import itertools
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             balanced_accuracy_score, average_precision_score,
                             confusion_matrix)

from .data import MODS, FeatureDataset, load_daic, make_synthetic, feature_dims
from .model import RobustFusion, sample_availability

SUBSETS = [c for r in (1, 2, 3) for c in itertools.combinations(range(len(MODS)), r)]


def subset_name(idx):
    return "+".join(MODS[i] for i in idx)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def focal_weighted_ce(logits, y, class_w, gamma):
    ce = F.cross_entropy(logits, y, weight=class_w, reduction="none")
    if gamma > 0:
        pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
        ce = ((1 - pt) ** gamma) * ce
    return ce.mean()


@torch.no_grad()
def predict(model, loader, subset, device):
    model.eval()
    probs, ys = [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        B = b["label"].shape[0]
        avail = torch.zeros(B, len(MODS), device=device)
        avail[:, list(subset)] = 1
        logits, _ = model({m: b[m] for m in MODS}, avail)
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        ys.append(b["label"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys)


def best_threshold(p, y):
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, p >= t, average="macro", zero_division=0) for t in ths]
    return float(ths[int(np.argmax(f1s))]), float(max(f1s))


def metrics(p, y, th):
    pred = p >= th
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        pr_auc = average_precision_score(y, p)
    except ValueError:
        pr_auc = float("nan")
    return dict(f1_macro=f1_score(y, pred, average="macro", zero_division=0),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                specificity=float(tn / max(tn + fp, 1)),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                auc=auc, pr_auc=pr_auc, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def run_seed(args, splits, seed, device):
    set_seed(seed)
    mk = lambda name, sh: DataLoader(FeatureDataset(splits[name]), batch_size=args.batch,
                                     shuffle=sh)
    tr, dv, te = mk("train", True), mk("dev", False), mk("test", False)
    model = RobustFusion(feature_dims(splits["train"]), d=args.d, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    ytr = np.array([s["label"] for s in splits["train"]])
    cw = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float32,
                      device=device)  # inverse-frequency class weights
    full = tuple(range(len(MODS)))
    best, best_state, best_th = -1, None, 0.5

    for ep in range(args.epochs):
        model.train()
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            if args.chunk_dropout > 0:
                B, K = b["text"].shape[:2]
                for i in range(B):
                    if random.random() < args.chunk_dropout:
                        n_keep = random.randint(1, min(4, K))
                        keep_idx = sorted(random.sample(range(K), n_keep))
                        rep_idx = [keep_idx[j * n_keep // K] for j in range(K)]
                        for m in MODS:
                            b[m][i] = b[m][i, rep_idx]
            avail = sample_availability(b["label"].shape[0], len(MODS), args.mod_dropout, device)
            logits, _, aux_logits = model.forward_with_aux({m: b[m] for m in MODS}, avail)
            loss = focal_weighted_ce(logits, b["label"], cw, args.focal_gamma)
            if args.aux_weight > 0:
                aux_terms = []
                for i, m in enumerate(MODS):
                    mask_i = avail[:, i] > 0
                    if mask_i.any():
                        aux_terms.append(focal_weighted_ce(aux_logits[m][mask_i], b["label"][mask_i], cw, args.focal_gamma))
                if aux_terms:
                    loss = loss + args.aux_weight * (sum(aux_terms) / len(aux_terms))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p, y = predict(model, dv, full, device)
        if args.th_mode == "prior":
            th = float(np.clip(np.quantile(p, 1.0 - float(ytr.mean())), 0.1, 0.9))
            f1 = float(f1_score(y, p >= th, average="macro", zero_division=0))
        else:
            th, f1 = best_threshold(p, y)
        if f1 > best:
            best, best_th = f1, th
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint; check the train/dev splits.")
    model.load_state_dict(best_state)

    # Persist the selected model and the validation-only operating threshold.
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "feature_dims": feature_dims(splits["train"]),
                "model_dim": args.d, "dropout": args.dropout,
                "seed": seed, "dev_macro_f1": best, "threshold": best_th,
                "modalities": MODS},
               os.path.join(args.out_dir, "checkpoints", f"{args.tag}_seed{seed}.pt"))

    rows = []
    for sub in SUBSETS:  # threshold fixed from full-modality dev set
        p, y = predict(model, te, sub, device)
        rows.append(dict(subset=subset_name(sub), seed=seed, threshold=best_th,
                         dev_macro_f1=best, **metrics(p, y, best_th)))
    print(f"seed {seed}: dev macro-F1={best:.3f} th={best_th:.2f}  "
          f"test full F1={[r for r in rows if r['subset']=='text+audio+visual'][0]['f1_macro']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "daic"], default="synthetic")
    ap.add_argument("--feature_dir", default="features")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--mod_dropout", type=float, default=0.3, help="prob. each modality is dropped in training")
    ap.add_argument("--focal_gamma", type=float, default=0.0, help="0 = weighted CE only")
    ap.add_argument("--aux_weight", type=float, default=0.0, help="unimodal auxiliary supervision weight")
    ap.add_argument("--th_mode", choices=["f1", "prior"], default="f1", help="dev threshold calibration method")
    ap.add_argument("--chunk_dropout", type=float, default=0.0, help="prob. of simulating short 1-4 chunk conversations")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = make_synthetic() if args.data == "synthetic" else load_daic(args.feature_dir)
    print({k: len(v) for k, v in splits.items()}, "device:", device)

    rows = []
    for s in args.seeds:
        rows += run_seed(args, splits, s, device)
    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f"{args.tag}_ablation_raw.csv"), index=False)
    metric_cols = ["f1_macro", "precision", "recall", "specificity",
                   "balanced_accuracy", "auc", "pr_auc"]
    summ = df.groupby("subset")[metric_cols].agg(["mean", "std"]).round(3)
    summ.to_csv(os.path.join(args.out_dir, f"{args.tag}_ablation.csv"))
    print(summ.to_string())


if __name__ == "__main__":
    main()
