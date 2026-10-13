"""
Data loading for cached features (real DAIC-WOZ) or a synthetic stand-in.

Each sample = dict(text=(K,Dt), audio=(K,Da), visual=(K,Dv), label=int, pid=int)
Features are standardised using TRAIN statistics only (no leakage).
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MODS = ["text", "audio", "visual"]


class FeatureDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        out = {m: torch.from_numpy(s[m]).float() for m in MODS}
        out["label"] = torch.tensor(s["label"]).long()
        return out


def _standardise(splits):
    """splits: dict name -> list of samples. Fit mean/std on train, apply to all."""
    for m in MODS:
        tr = np.concatenate([s[m] for s in splits["train"]], 0)
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
        for name in splits:
            for s in splits[name]:
                s[m] = ((s[m] - mu) / sd).astype(np.float32)
    return splits


def load_daic(feature_dir):
    lab = pd.read_csv(os.path.join(feature_dir, "labels.csv"))
    splits = {"train": [], "dev": [], "test": []}
    for _, r in lab.iterrows():
        z = np.load(os.path.join(feature_dir, f"{int(r.pid)}.npz"))
        splits[r.split].append(dict(text=z["text"], audio=z["audio"], visual=z["visual"],
                                    label=int(r.label), pid=int(r.pid)))
    return _standardise(splits)


def make_synthetic(n=160, K=16, dims=(768, 148, 408), pos_rate=0.3, seed=0):
    """Random data with a weak class signal in every modality (pipeline smoke test only)."""
    rng = np.random.RandomState(seed)
    samples = []
    for i in range(n):
        y = int(rng.rand() < pos_rate)
        s = dict(label=y, pid=i)
        for m, d in zip(MODS, dims):
            x = rng.randn(K, d).astype(np.float32)
            x[:, :8] += 0.6 * y  # weak signal
            s[m] = x
        samples.append(s)
    a, b = int(0.7 * n), int(0.85 * n)
    return _standardise({"train": samples[:a], "dev": samples[a:b], "test": samples[b:]})


def feature_dims(samples):
    return {m: samples[0][m].shape[1] for m in MODS}
