# Deviation Register

Living document. Every place where our implementation departs from the papers — or
where the papers depart from their own released code — is recorded here with a
reason. A number in a results table that depends on a deviation must cite its ID.

Status key: **OPEN** = still a live divergence · **RESOLVED** = the underlying
ambiguity was settled by evidence · **MOOT** = no longer relevant.

---

## A. Deviations forced by Paper A's own inconsistencies

| ID | Deviation | Evidence | Status |
|---|---|---|---|
| **D8** | Paper A implemented from its **released code**, not its paper text | The paper's architecture ("three conv layers each max-pooled, flattened into 128-d") is dimensionally impossible: 224→112→56→28 gives `784·C` features, and `784·C = 128` has no integer solution. The code uses `AdaptiveAvgPool2d((1,1))`. | **RESOLVED** (decision A10, 2026-10-13) |
| **D3** | Pseudo-images built with `cv2.resize(matrix, (224,224), INTER_LINEAR)` on the raw 68×3 landmark matrix | Paper §3.1.2 says "interpolated to 224×224" without defining it; the code treats a 68×3 matrix as a 2-D image and bilinearly stretches it. Geometrically meaningless, but defined and deterministic. | **RESOLVED** (A1) |
| **D4** | First 16 frames, zero-padded when shorter | Paper says "16 uniformly sampled" and "repeated"; the code takes `arr[0:16]` and zero-pads. | **RESOLVED** (A1) |
| **D5** | LSTM is 1 layer × 128 hidden, unidirectional | Paper §3.1.2 says 2 stacked × 64; §4.2.3 says bidirectional. The code is `nn.LSTM(128, 128)`. | **RESOLVED** (A3) |
| **D6** | Loss = class-weighted BCE **+** unweighted focal, summed | Paper's equation weights the focal term; `train_model.py` does not. | **RESOLVED** (A4) |
| **D7** | No test set existed in the reference code | `train_test_split(test_size=0.2, seed=42)` only; the paper's Table 1 "test set" is a validation split, and `evaluate_model.py` scores train+val together. | **RESOLVED** (A6) |
| **D9** | Official DAIC-WOZ participant splits used, not the code's random 80/20 | Paper §3.5 claims the official splits; the code uses a random stratified split. Ours follows the *stated* protocol, which is also leak-free by construction. | **RESOLVED** (decision A11) |
| **D10** | Our Paper A work is a **re-implementation**, not a reproduction | The reference repository cannot run as published: no `if __name__` entry point in any of its 14 files; `extract_landmarks` emits 2-D `(T,C)` arrays that `build_pseudo_images` rejects; no script produces `labels_daic.csv`; mixed relative/absolute imports. | **OPEN** — constrains how results may be worded |
| **D11** | No fold/seed loop exists in the reference code | The paper's "mean ± SD across folds" has no generating implementation; `torch.manual_seed` appears nowhere. We implement multi-seed ourselves and say so. | **OPEN** |

**Ablation arm.** `configs/paper_a_ablation_papertext.yaml` implements the paper
*text* instead (uniform sampling, repeat padding, 2×64 bidirectional, BatchNorm,
weighted focal), so the D3–D6 divergences are measurable rather than merely asserted.

---

## B. Deviations forced by our environment

| ID | Deviation | Reason | Status |
|---|---|---|---|
| **D1** | Python 3.12 + current PyTorch, not the paper's pinned `torch==2.0.1` / `numpy==1.23.5` | Those pins have no cp312 wheels. The pins belong to Paper A's repository, not ours; our own `requirements.txt` was already unpinned. Architecture is unaffected. | **OPEN** |
| **D2** | CPU-only execution | The machine has an Intel UHD iGPU, 2 cores at 1.2 GHz and 7.7 GB RAM; no CUDA. See `dependency_and_compute_audit.md` §5. | **OPEN** |
| **D12** | Frames/second and batch sizes may be reduced for local runs | Same as D2. Any reduction is recorded in the run manifest, never applied silently. | **OPEN** |

---

## C. Deviations in scope and data

| ID | Deviation | Reason | Status |
|---|---|---|---|
| **D13** | E-DAIC label filenames and columns are **unverified** | We do not hold the dataset. The loader discovers candidate files and refuses to proceed when discovery is ambiguous rather than guessing. | **OPEN** — resolve on data arrival |
| **D14** | StudentSADD's label space is **not defaulted** | Paper B's body text says PHQ-9; its Table 2 says DASS-21. The loader requires an explicit choice and records it on every session. | **OPEN** — see `unresolved_details.md` B12 |
| **D15** | Moodable loader is an interface that raises | Directory layout, label instrument, split protocol and modality formats are all unknown. A loader that guessed would look finished while reading the wrong thing. | **OPEN** |
| **D16** | The existing repo baseline (`src/model.py`, `src/train.py`, `src/data.py`) is kept as a **third** model | It implements neither paper (~15% Paper A, ~20% Paper B fidelity) but is working code, and the master prompt says to adapt rather than overwrite. Any result from it is labelled "repo baseline", never attributed to a paper. | **OPEN** |
| **D17** | Paper B's single-seed numbers are not treated as a target | Paper B reports one seed and claims 91.4% DAIC-WOZ F1 where published work clusters at 0.70–0.80. We will never tune toward its number. | **OPEN** |
| **D18** | E-DAIC evaluation granularity | Paper A reports it at frame level (support ~102k) vs participant level for DAIC-WOZ (support 33). Frame-level on this hardware is ~4 days/seed. | **OPEN** — decision needed before E7 |

---

## D. Additions to the existing repository

| ID | Change | Reason |
|---|---|---|
| **D19** | `requirements.txt` extended with `pyyaml`, `tqdm`, `opencv-python`, `pytest` | The original four lines are preserved verbatim; these are additions, not replacements. `requirements-lock.txt` records the exact resolved versions. |
| **D20** | `.gitignore` added before any dataset or dependency landed | Master prompt: do not commit datasets, private recordings or checkpoints. The patterns also cover DAIC-WOZ filename shapes in case a file is dropped at the repository root. |

No existing project file has been modified. The baseline commit `2a475e2` still holds
the pristine 10-file prototype.
