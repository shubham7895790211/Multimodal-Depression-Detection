# Dependency, Environment and Compute Audit (Phase 1, Deliverable 4)

All figures below were measured on this machine, not assumed. Command outputs that
produced them are reproducible via the scripts listed in §6.

---

## 1. Environment installed during setup

| Tool | Version | Path | Verified by |
|---|---|---|---|
| Python | **3.12.10** | `C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe` | `python --version` |
| pip | **25.0.1** | (bundled) | `python -m pip --version` |
| Git | **2.55.0.windows.5** | `C:\Program Files\Git\cmd\git.exe` | `git --version` |
| Poppler | **25.07.0** | `…\WinGet\Packages\oschwartz10612.Poppler_…\poppler-25.07.0\Library\bin\` | `pdfinfo -v` |

Installed via `winget` in this order: `Python.Python.3.12`, `oschwartz10612.Poppler`,
`Git.Git`. All three were verified individually. Poppler provides `pdftoppm`,
`pdftotext`, `pdfinfo`.

**Not installed (deferred by instruction):** Node.js / npm.

**Note on PATH:** `winget` appends to the persistent PATH, but each
`PowerShell` invocation in this session starts a fresh process. Any command needing
these tools must re-read PATH from the registry first, or invoke them by absolute
path. This is a session artefact, not a system misconfiguration — a newly opened
terminal will see them normally.

### Python version conflict with Paper B — **must be decided**
`[PAPER]` Paper B trained on **Python 3.10.12 + PyTorch 2.1.0**. PyTorch 2.1.0 has
no `cp312` wheels; Python 3.12 support begins at torch 2.2. So the paper's exact
stack **cannot** be reproduced on the interpreter now installed.

| Option | Consequence |
|---|---|
| Keep Python 3.12, use torch ≥ 2.2 | Documented deviation; results are ours on a modern stack |
| Install Python 3.10 alongside | Matches the paper's stack; second interpreter to maintain |

**Recommended:** keep 3.12 and document the deviation. Exact patch-level library
matching rarely changes results materially, and maintaining two interpreters on a
7.7 GB machine is a poor trade. Note it in the deviations table either way.

---

## 2. Hardware

| Resource | Value | Consequence |
|---|---|---|
| CPU | **Intel Core i3-1005G1 @ 1.20 GHz** | 2 physical cores / 4 logical. Low clocks. This is the binding constraint |
| RAM | **7.7 GB** | Below the ~16 GB that trimodal end-to-end fine-tuning assumes |
| GPU | **Intel UHD (integrated, 1 GB)** | **No CUDA.** `nvidia-smi` not present. All training is CPU-only |
| Disk free (C:) | **71.6 GB** (67.4 GB used) | Adequate for code + features + weights; **not** adequate for full raw DAIC-WOZ video plus caches |
| CUDA | unavailable | `torch.cuda.is_available()` will be `False` |

**This is the single most consequential finding in this audit.** Paper B was trained
on NVIDIA V100 GPUs. We have no GPU at all.

---

## 3. Dependency audit

### 3.1 Declared (`requirements.txt`)
```
torch
numpy
pandas
scikit-learn
transformers   # only needed for feature extraction (text)
```

### 3.2 What the papers actually require

| Need | Paper | Package | Status |
|---|---|---|---|
| CNN-LSTM (A) | A | `torch` | missing |
| RoBERTa (B) | B | `transformers` | missing |
| Wav2Vec 2.0 (B) | B | `transformers`, `torchaudio` | missing |
| ResNet (B) | B | `torchvision` | missing |
| SHAP (B, XAI) | B | `shap` | missing |
| Fairness metrics | B | hand-rolled from `sklearn` | not needed as a package |
| Audio I/O, resampling, VAD | B | `torchaudio` or `soundfile` + `librosa` | missing |
| Metrics | both | `scikit-learn` | missing |
| Data handling | both | `numpy`, `pandas` | missing |
| Video decode | B | `opencv-python` (or `torchvision` video) | missing |
| PDF text extraction | — | Poppler (external) | ✅ installed |

### 3.3 Estimated install footprint (CPU-only wheels)
| Item | Approx. size |
|---|---|
| `torch` (CPU-only, Windows) | ~200–250 MB |
| `torchvision` | ~50 MB |
| `torchaudio` | ~30 MB |
| `transformers` + `tokenizers` | ~50 MB |
| `numpy`, `pandas`, `scikit-learn`, `scipy` | ~150 MB |
| `shap` | ~40 MB |
| `librosa` / `soundfile` | ~40 MB |
| `opencv-python` | ~60 MB |
| **Subtotal, deps** | **~0.7 GB** |
| Pre-trained weights (RoBERTa-base ~500 MB, Wav2Vec2-base ~380 MB, ResNet ~50 MB) | ~1 GB |
| **Total** | **~1.7 GB** |

Fits within 71.6 GB free with wide margin.

### 3.4 Explicitly **not** committed to Git
Per the master prompt, datasets, checkpoints and weights must not enter version
control. The repository was initialised with a baseline commit of the **existing 10
files only**. A `.gitignore` is still required before any dependency install or
training run, otherwise caches and weights become trackable. **This is a Phase 2
action item** — it was not created in Phase 1 because the instructions prohibited
modifying project configuration during this phase.

---

## 4. Dataset availability audit

| Dataset | Present on this machine? | Access route | Required by |
|---|---|---|---|
| **DAIC-WOZ** | ❌ **No** | USC ICT, data use agreement (`dcapswoz.ict.usc.edu`) | Paper A, Paper B |
| **E-DAIC** | ❌ **No** | USC ICT, separate application | Paper A, (Paper B Table 1 cites it) |
| **StudentSADD** | ❌ **No** | Public via the authors (Tlachac et al.) | Paper B |
| **Moodable** | ❌ **No** | Request from authors (Dogrucu et al.) | Paper B |
| **Synthetic** | ✅ generated in code | `make_synthetic()` in `src/data.py` | smoke tests only |

Searched: entire user profile to depth 5 for `DAIC|EDAIC|E-DAIC|StudentSADD|Moodable|OpenFace|COVAREP|CLNF` — **zero matches**. Desktop, Downloads, Documents, OneDrive contain no datasets.

**Consequence:** every experiment in the master prompt's §3 is blocked on data.
Until at least one dataset is present, only synthetic smoke tests are possible, and
synthetic metrics must never be reported as model performance.

### 4.1 Disk warning for DAIC-WOZ
Full DAIC-WOZ with raw video is on the order of hundreds of GB and will **not** fit
in 71.6 GB. Both papers use **pre-extracted features only** — Paper A states this
explicitly ("we used only the pre-extracted features provided by the datasets, rather
than the raw video files"). Requesting only the text/audio/landmark feature files
(transcripts, COVAREP, CLNF) keeps the footprint to a few GB.

---

## 5. Compute feasibility — honest verdict per experiment

These are **order-of-magnitude estimates with stated assumptions**, not benchmarks.
Nothing has been run. The assumption used is a CPU throughput of roughly
20 GFLOP/s for this 2-core, 4-thread part under PyTorch CPU kernels.

### 5.1 Paper A — DAIC-WOZ (feasible)
- Work: 189 sessions × 16 frames = **3,024 pseudo-images**, cached at 224×224×3.
- Cache size: ~**1.8 GB** float32, or ~0.45 GB as `uint8`.
- Model: TINY — 3 conv layers (16/32/64 channels), ~100 k parameters, plus a
  2×64 LSTM. Order 0.5 GFLOP per image forward.
- 50 epochs ≈ 3.1 hours per seed per loss configuration (weighted CE / focal /
  weighted focal), single-threaded-ish.
- **5 seeds × 3 configurations ≈ 45 hours.**
- ✅ **Feasible**, but should be staged: 1 seed, 1 config, first — then scale.

### 5.2 Paper A — E-DAIC (feasible only if sequence-based)
- The paper evaluates **frame-level**: 102,150 frames.
- As independent frames: 50 epochs ≈ **4+ days per seed**. ❌ Not practical here.
- As 16-frame sequences (6,384 sequences): comparable to §5.1, ✗ but this is a
  **deviation from the paper's stated evaluation unit** (see `unresolved_details.md` A9).
- ⚠️ **Conditional.** Requires an explicit decision on evaluation granularity.

### 5.3 Paper B — full trimodal end-to-end (feasible ❌)
- ~230 M trainable parameters across RoBERTa-base + Wav2Vec2-base + ResNet.
- Paper used batch 16, 20 epochs, V100, on three datasets.
- On this CPU: single-batch forward+backward is plausibly tens of seconds; a few
  thousand utterances per epoch ⇒ **tens of hours per epoch**, i.e. **weeks per
  dataset**, before ablations or seeds.
- Additionally, holding three models plus activations and optimizer state in
  **7.7 GB RAM** is a live OOM risk even at batch 4–8.
- ❌ **Not feasible on this machine.** This is a statement about hardware, not
  about the code.

### 5.4 Paper B — frozen-encoder feature extraction only (partially feasible)
- Precompute embeddings with frozen encoders (`torch.no_grad()`), then train only
  the fusion core on cached vectors.
- This is **not** what Paper B describes — it explicitly trains end-to-end with
  fine-tuning. It is a *scope reduction* and must be labelled as such.
- Even so, Wav2Vec 2.0 inference over a full corpus's audio on this CPU is a
  **multi-hour to multi-day** job on its own.
- ⚠️ **Conditional**, and only as a documented deviation.

### 5.5 Summary table

| Experiment | Feasible here? | Estimated cost | Note |
|---|---|---|---|
| Paper A, DAIC-WOZ, 1 seed | ✅ | ~3 h | Start here |
| Paper A, DAIC-WOZ, 5 seeds × 3 losses | ✅ | ~45 h | Staged |
| Paper A, E-DAIC frame-level | ❌ | ~4+ days/seed | Paper's stated protocol |
| Paper A, E-DAIC sequence-level | ⚠️ | ~6 h/seed | Deviation from A9 |
| Paper B, full end-to-end | ❌ | weeks | **No GPU** |
| Paper B, frozen features + fusion only | ⚠️ | days | Deviation from paper |
| Paper B, fairness + XAI modules | ✅ (code) | cheap | Training them is the cost, not writing them |
| Any smoke test on synthetic | ✅ | minutes | Not a result |

### 5.6 If Paper B results are required
The realistic options, in order of preference:
1. **Cloud GPU** (Colab / Kaggle / RunPod / institutional HPC). A single V100 or
   A100 session makes the paper's own configuration reproducible rather than
   approximated. This is the only route to results comparable to the paper's.
2. **Reduced-scope CPU run** — frozen encoders, subset of data, documented as a
   deviation. Produces a working pipeline and honest lower-bound numbers, not a
   reproduction.
3. **Implement fully, validate on tiny synthetic data, defer training.** Yields
   correct, tested code with no performance claim.

**Recommended:** (3) now for correctness, plus (1) if and when a GPU is available.

---

## 6. Reproducing this audit

```powershell
# versions
python --version ; python -m pip --version
git --version ; pdfinfo -v

# hardware
Get-CimInstance Win32_Processor | Select Name,NumberOfCores,NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)
Get-CimInstance Win32_VideoController | Select Name
Get-PSDrive C | Select @{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}}

# dataset search
Get-ChildItem "$env:USERPROFILE" -Recurse -Directory -Depth 5 -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -match "DAIC|EDAIC|E-DAIC|StudentSADD|Moodable|OpenFace|COVAREP|CLNF" }
```

---

## 7. Blockers carried into Phase 2

| # | Blocker | Owner |
|---|---|---|
| 1 | No dataset on the machine (DAIC-WOZ / E-DAIC / StudentSADD / Moodable) | **You** — data access |
| 2 | Python 3.12 vs Paper B's 3.10/PyTorch 2.1.0 | Decide: accept deviation (recommended) or install 3.10 |
| 3 | No GPU — Paper B training infeasible locally | Decide: cloud GPU, reduced scope, or code-only |
| 4 | `.gitignore` needed before installing deps / training | Phase 2 |
| 5 | Paper A's pseudo-image procedure undefined | Fetch authors' GitHub (recommended) or accept substitution |
