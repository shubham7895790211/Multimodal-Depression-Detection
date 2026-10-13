# Paper A — Reference Code Findings (addendum to Phase 1)

**Provenance:** `https://github.com/JALLAGLAG/lightweight-depression-detection-3d-landmarks`
commit `1394ed27ad0c9ac0fabeaefa78ef48405a31ebf6` (dated 2026-06-16, "Update README.md"),
14 tracked files. Cloned 2026-10-13 to
`%LOCALAPPDATA%\Temp\mm_ref\paperA_repo` — an isolated directory outside the project.
**Nothing was executed.** Files were read only, as untrusted data.

---

## Headline

Two conclusions, both consequential:

1. **The reference code resolves A1, A2, A3, A4, A6 and A8.** The guesswork is over.
2. **The code contradicts the paper on core architecture, data splitting and
   evaluation — and is not executable as published.** It cannot produce most of the
   artifacts the paper reports.

---

## 1. Resolutions

### A1 RESOLVED — the pseudo-image procedure
`preprocessing/build_pseudo_images.py:24-34`:

```python
for t in range(min(T, max_frames)):            # first 16 frames — NOT uniform sampling
    frame = arr[t]                             # (68, 3)
    frame_resized = cv2.resize(frame, (target_size, target_size),
                               interpolation=cv2.INTER_LINEAR)   # (224, 224)
    frame_3ch = np.repeat(frame_resized[:, :, None], 3, axis=2)  # (224, 224, 3)
```

The "interpolation" is `cv2.resize` with `INTER_LINEAR`, applied to the landmark
matrix **treated as a 2-D image**. `cv2.resize` reads a `(68, 3)` array as 68 rows ×
3 columns and resamples to `dsize=(224, 224)` → a `(224, 224)` output. That is a
bilinear stretch of a 3-column axis to 224 columns. It is arbitrary, but it is
**defined and reproducible** — which is what A1 needed.

**Two corrections to the paper's account, though:**
- It is **not** "68 × 3". `load_clnf` does `pd.read_csv(...).values` with **no column
  selection**, so `arr` is the entire TSV as `(T, C)` where `C` is every column in the
  file (timestamp, success, and all landmark coordinates).
- It is **not** "uniformly sampled" and short sequences are **not** "repeated".
  The code takes `arr[0:16]` — the *first* 16 frames — and **zero-pads** if `T < 16`
  (`build_pseudo_images.py:29-31`).

### A2 RESOLVED — the actual architecture
`models/cnn_lstm_model.py:7-20`:

```python
nn.Conv2d(3, 32, 3, padding=1),  nn.ReLU(), nn.MaxPool2d(2),
nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))

self.lstm = nn.LSTM(128, 128, batch_first=True)
self.dropout = nn.Dropout(0.5)
self.classifier = nn.Linear(128, 1)
```

My Phase 1 analysis was right: the paper's "three conv layers each followed by
max-pooling, flattened into 128-d" **cannot** produce 128 features. The released code
resolves it with `AdaptiveAvgPool2d((1,1))` after the third conv — i.e. global
average pooling — and max-pooling after **only the first two** conv layers.

### A3 RESOLVED — LSTM direction and depth
`nn.LSTM(128, 128, batch_first=True)` — **single layer, 128 hidden units,
unidirectional.** The paper's §3.1.2 "two stacked layers, each 64 hidden units" and
§4.2.3 "bidirectional LSTM" are **both wrong** relative to the code.

### A4 RESOLVED — which loss
`models/train_model.py:95`:

```python
loss = bce_loss(logits, y) + focal_loss(logits, y)
```

The **sum** of weighted BCE and focal loss, as `train_model.py:79-80` shows:
- `bce_loss = nn.BCEWithLogitsLoss(pos_weight=class_weights[1])`, where
  `weights = [len(y_train)/c for c in np.bincount(y_train)]` → `pos_weight = N/N_pos`.
- `focal_loss = FocalLoss(gamma=2.0)` — and **this focal term carries no class
  weight at all**, unlike the paper's Eq. `L_FL = −Σ w_i (1−ŷ_i)^γ y_i log ŷ_i`.

So the paper's equation and its code disagree on whether focal loss is class-weighted.

### A6 RESOLVED — the val/test conflation
There is **no test split in the code.** `train_model.py:62-64` does exactly one split:

```python
train_test_split(files, labels, test_size=0.2,
                 random_state=config[dataset_name]['split_seed'], stratify=labels)
```

train / validation only. `evaluate_model.py` then evaluates on *all* labelled files
it can find — i.e. train + validation together. So Table 1's "test set" (support 33)
is a **validation** number, and §4.1's prose is the accurate one.

### A8 RESOLVED — E-DAIC has no VGG16
`preprocessing/extract_openface_edaic.py` reads only
`*_OpenFace2.1.0_Pose_gaze_AUs.txt` files. **The string "VGG" appears nowhere in the
repository.** The §4.2 VGG16 sentence has no code support; my Phase 1 recommendation
(OpenFace-only) is confirmed.

---

## 2. Paper text vs released code — the mismatch table

| Aspect | Paper states | Code does |
|---|---|---|
| Batch normalization | described with equations | **absent entirely** |
| LSTM | 2 stacked layers × 64 hidden | 1 layer × 128 hidden |
| LSTM direction | bidirectional (§4.2.3) | unidirectional |
| Conv channels | unspecified | 32 / 64 / 128 |
| Max-pooling | after *each* conv layer | after 1st and 2nd only |
| Final feature vector | "flattened into 128-d" | `AdaptiveAvgPool2d((1,1))` → 128 |
| Classifier | FC + **softmax**, `C = 2` | `Linear(128, 1)`, single logit, `BCEWithLogits` |
| Frame sampling | 16 **uniformly sampled** | **first 16 frames** |
| Short sequences | **repeated** to length 16 | **zero-padded** |
| Splits | "original train/val/test splits defined by the dataset authors" | `train_test_split(test_size=0.2, random_state=42, stratify=labels)` |
| Test set | reported (support 33) | **does not exist** |
| E-DAIC features | OpenFace + VGG16 (§4.2) | OpenFace only |
| Focal loss | class-weighted | **unweighted** |
| Threshold grid | calibrated on validation | `np.linspace(0.1, 0.9, 100)` ✓ consistent |

---

## 3. The repository does not run as documented

This is verifiable from the file list and the sources; it is not an inference about
runtime behaviour.

1. **No entry points.** A search for `if __name__` across all 14 files returns
   **zero matches.** `extract_landmarks.py`, `build_pseudo_images.py`,
   `extract_openface_edaic.py`, `train_model.py` and `evaluate_model.py` each define
   only library functions. The README's five `python <script>.py` commands
   **each execute nothing**.
2. **Import structure is inconsistent.** `models/train_model.py:9` uses a *relative*
   import (`from .cnn_lstm_model import CNNLSTM`, which requires
   `python -m models.train_model`), while `evaluation/evaluate_model.py:5` uses an
   *absolute* import (`from models.cnn_lstm_model import ...`, which requires
   `cwd` = repo root). The README's commands satisfy **neither**.
3. **The two preprocessing stages do not fit together.**
   `extract_landmarks.load_clnf` returns a **2-D** array `(T, C)`;
   `build_pseudo_images` raises `ValueError("Expected 3D array")` when
   `arr.ndim != 3` (`build_pseudo_images.py:20-21`). Nothing in the repository
   reshapes between them. The released pipeline cannot run end to end unmodified.
4. **No label file is ever produced.** Both `train_model.py:52` and
   `evaluate_model.py:11` require `<data_root>/labels_daic.csv` with columns
   `participant,label`. No script in the repository generates it.
5. **Dead code.** `preprocessing/normalize_features.py` defines `normalize()`, which
   is **never imported or called** anywhere. The README lists a
   `preprocessing/normalization.py` that does not exist under that name.
6. **No seed control.** `torch.manual_seed` / `np.random.seed` appear nowhere. Only
   the split is seeded (`random_state=42`).

---

## 4. Reported artifacts with no generating code

| Paper artifact | Code support |
|---|---|
| DAIC-WOZ / E-DAIC macro-F1 | ✅ `f1_score(..., average='macro')` |
| Precision, recall | ✅ via `metrics.py` (macro only) |
| Accuracy | ✅ via `metrics.py` |
| **"mean ± SD across folds"** | ❌ **no fold loop, no seed loop** — one 80/20 split |
| **ROC-AUC 0.83 / 0.853** | ❌ `metrics.py` computes 4 metrics; no ROC |
| **Average precision 0.80 / 0.828** | ❌ no PR computation |
| **Figures 5–10** (ROC, PR, confusion matrices) | ❌ no plotting code |
| Table 1 per-class support (22 / 11) | ❌ no per-class breakdown computed |
| Threshold 0.306 / 0.489 | ⚠️ within the `linspace(0.1, 0.9, 100)` grid, but 0.306 is not exactly grid-aligned (grid step ≈ 0.00808) — likely a different code revision |

**The "± 0.03 across folds" claim has no implementation.** There is no cross-validation
and no repeated-seed loop in the released code. Whatever produced that figure is not
in this repository.

---

## 5. New unresolved items

### A10 — Paper text or released code? Which is authoritative? — **P1**
They disagree on batch norm, LSTM depth/width/direction, classifier head, frame
sampling, short-sequence handling, focal weighting, and the entire split protocol.
The master prompt says to verify against the PDF; but the PDF's architecture cannot
produce its own stated 128-d output, while the code can.

**Recommended:** implement the **code's** architecture as the primary Paper A
implementation, because it is the only self-consistent executable artifact and it is
the more likely origin of the reported numbers. Record every divergence from the
paper text in `docs/deviations.md`. Implement the paper-text variants (2×64 stacked,
bidirectional, BatchNorm) as **ablation arms** — they are cheap and turn this
contradiction into a result rather than a guess. **Your call.**

### A11 — Split protocol must be chosen — **P1**
The code uses a random stratified 80/20 (seed 42). The paper claims the official
DAIC-WOZ splits. The master prompt requires participant-level splits with no
overlap. A random split over *sessions* is participant-safe only if one session per
participant — true for DAIC-WOZ, but it is still not the official split, and our
scaffold's `load_daic` already reads the official split files.

**Recommended:** use the **official** splits (safer, leak-free, standard, comparable
to other literature) and additionally report the code's random-80/20 protocol so the
gap is visible. **Your call.**

### A12 — Nothing in Paper A can be reproduced exactly — **P1 (scoping)**
Combining A10, A11 and §4: the released code cannot regenerate the paper's headline
table. Our Paper A work is therefore a **re-implementation guided by the code plus
the paper**, not a reproduction of a runnable artifact. State this plainly in the
results report; do not label our numbers "reproduced".

### A13 — `tests/` for the reference preprocessing are impossible as-is — **P3**
We cannot write a passing test against `build_pseudo_images` fed by
`extract_landmarks`, because they are type-incompatible (§3.3). Our Phase 2 loader
must define its own, documented contract.

---

## 6. Effect on the plan

| Phase 1 blocker | Status now |
|---|---|
| A1 pseudo-image interpolation | ✅ **resolved** — `cv2.resize(..., INTER_LINEAR)` |
| A2 impossible 128-d | ✅ **resolved** — global average pooling |
| A3 LSTM direction | ✅ **resolved** — unidirectional, 1×128 |
| A4 loss combination | ✅ **resolved** — weighted BCE + unweighted focal, summed |
| A6 val/test | ✅ **resolved** — no test split existed |
| A8 E-DAIC VGG16 | ✅ **resolved** — OpenFace only |
| A10–A12 | 🆕 **new decisions needed** (above) |

Phase 3 is now unblocked on the technical questions. The remaining Phase 3
input is `A10`/`A11` (your decision) and the DAIC-WOZ data (Phase 2).
