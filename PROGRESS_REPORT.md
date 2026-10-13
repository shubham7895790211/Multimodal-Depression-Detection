# Project Progress Report

**Project:** BT0639 — Robust Multimodal Depression Detection
**Repository:** `C:\Users\ASUS\Desktop\depression_mm`
**Report date:** 2026-10-13
**Prepared by:** implementation assistant
**Commit at time of writing:** `3f9d6f8` (Phase 2), on baseline `2a475e2`

---

## 1. Status at a glance

| Phase | Scope | Status |
|---|---|---|
| Setup | Toolchain install and verification | ✅ **Complete** |
| Phase 1 | Research audit of both papers | ✅ **Complete** — awaiting nothing |
| Phase 1b | Audit of Paper A's reference code | ✅ **Complete** — findings recorded |
| Phase 2 | Data pipeline, validation, tests | 🟡 **Built and tested; exit criteria not yet met** |
| — | DAIC-WOZ data acquisition | 🟡 **Metadata obtained; bulk download not started** |
| Phase 3 | Paper A CNN-LSTM implementation | ⬜ Not started |
| Phase 4 | Paper B modular implementation | ⬜ Not started |
| Phase 5 | Experiment suite (E1–E7) | ⬜ Not started |
| Phase 6 | FastAPI + React dashboard | ⬜ Not started |
| Phase 7 | Verification and final report | ⬜ Not started |

**There are no model results in this project yet.** No training run has been
executed, on real or synthetic data, and no accuracy, F1 or any other performance
number has been produced. Anyone reading this report should treat every empty result
table as empty rather than pending.

---

## 2. Objective

Implement two published methods faithfully — not build a generic AI application and
label it as a research implementation:

* **Paper A** — Jallaglag, Sabri, Yahyaouy, Aarab. *Lightweight Depression Detection
  Using 3D Facial Landmark Pseudo-Images and CNN-LSTM on DAIC-WOZ and E-DAIC.*
  BioMedInformatics 2026, 6(1), 8.
* **Paper B** — Khan, Khan, Aljubayri. *A Comprehensive Framework for Multi-Modal
  Depression Detection: Integrating Adaptive Fusion, Fairness Regularization, and
  Explainable AI.* Mathematics 2026, 14(4), 711.

Each is implemented as a separate model tree, sharing data plumbing and evaluation
code only. The existing prototype in `src/` is neither paper (~15% and ~20% fidelity
respectively) and is retained as a third baseline rather than overwritten.

---

## 3. Phase 1 — Research audit

Both papers were read end to end. Deliverables:

| Document | Contents |
|---|---|
| `docs/research_methodology.md` | Paper-by-paper extraction, tagged `[PAPER]` / `[INFERRED]` / `[UNRESOLVED]` |
| `docs/architecture_comparison.md` | Paper A vs Paper B vs existing repo, gap analysis |
| `docs/unresolved_details.md` | Register A1–A13 and B1–B13 with priorities and recommendations |
| `docs/dependency_and_compute_audit.md` | Environment and hardware feasibility |
| `docs/implementation_plan.md` | Phases 2–7, target tree, risk register, deviation register |

### 3.1 Principal findings

**Paper A's stated architecture is dimensionally impossible.** Three conv layers each
followed by max-pooling give 224 → 112 → 56 → 28, so flattening yields `784·C`
features. `784·C = 128` has no integer solution. The paper's own description cannot
produce its own stated output.

**Paper A's two headline numbers are not comparable.** DAIC-WOZ is reported at
participant level with a support of 33; E-DAIC at frame level with a support of
~102,150. Juxtaposing them without a granularity column is misleading, so every
results table in this project will carry one.

**Paper B ships no code and reports a single seed**, claiming 91.4% DAIC-WOZ F1 where
published work clusters at 0.70–0.80. Its StudentSADD target is PHQ-9 in the body text
and DASS-21 in Table 2.

**The existing repository implements neither paper.**

**Hardware is the binding constraint.** Intel i3-1005G1 (2 cores @ 1.2 GHz), 7.7 GB
RAM, Intel UHD graphics, **no CUDA**. Paper B end-to-end is not trainable here and
needs a cloud GPU or a formal scope reduction. Paper A on DAIC-WOZ is roughly 3 hours
per seed on CPU — feasible.

---

## 4. Phase 1b — Audit of Paper A's reference code

Paper A publishes its code. I cloned and read it (commit `1394ed2`, 14 files) —
read-only, never executed. Findings in `docs/paperA_reference_code_findings.md`.

### 4.1 Six blockers resolved

| ID | Question | Answer |
|---|---|---|
| A1 | Pseudo-image interpolation undefined | `cv2.resize(matrix, (224,224), INTER_LINEAR)` on the raw landmark matrix treated as a 2-D image |
| A2 | "Flattened into 128-d" impossible | `AdaptiveAvgPool2d((1,1))` after the third conv; channels 32/64/128 |
| A3 | Uni- or bidirectional LSTM? | Unidirectional, 1 layer, 128 hidden |
| A4 | Which loss? | `BCEWithLogits(pos_weight=N/N_pos) + FocalLoss(γ=2)`, summed; the focal term is **unweighted** |
| A6 | Validation/test conflation | There is no test split in the code. Table 1's "test set" is the validation set |
| A8 | E-DAIC and VGG16 | OpenFace only. "VGG" appears nowhere in the repository |

### 4.2 The code contradicts the paper

Nine divergences: no BatchNorm; LSTM 1×128 rather than 2×64; unidirectional;
first-16-frames rather than uniform sampling; zero-padding rather than repetition;
unweighted focal loss; a random stratified 80/20 split rather than the official
splits; a single-logit head rather than 2-way softmax; and the "mean ± SD across
folds" figure has **no generating code** — there is no fold loop and no seed control
anywhere in the repository.

### 4.3 The reference repository cannot run as published

Verified by reading, not by running:

* **No entry point in any of its 14 files** — a search for `if __name__` returns zero
  matches, so every command in its README executes nothing.
* `extract_landmarks.py` emits a 2-D `(T, C)` array; `build_pseudo_images.py` raises
  `ValueError` unless it receives 3-D. Nothing reshapes between them.
* No script produces the `labels_daic.csv` that both training and evaluation require.
* Mixed relative and absolute imports; the documented invocation satisfies neither.

**Consequence, recorded as deviation D10:** our Paper A work is a **re-implementation
guided by the paper and the code**, not a reproduction of a runnable artifact. Our
results will not be described as "reproduced".

---

## 5. Phase 2 — Data pipeline

Built and committed as `3f9d6f8`.

### 5.1 Deliverables

| Path | Purpose |
|---|---|
| `src/datasets/labels.py` | Label-space registry — PHQ-8 / PHQ-9 / DASS-21 kept distinct |
| `src/datasets/base.py` | `Session`, `DatasetLoader`, cross-dataset visual compatibility guard |
| `src/datasets/daic_woz.py` | DAIC-WOZ loader, official splits, layout auto-detection |
| `src/datasets/edaic.py` | E-DAIC loader — separate schema, refuses to guess filenames |
| `src/datasets/studentsadd.py` | Requires an explicit label space (Paper B contradicts itself) |
| `src/datasets/moodable.py` | Interface only — raises, listing what must be known first |
| `src/datasets/validation.py` | Severity-ranked validation reporting; nothing skipped silently |
| `src/preprocessing/landmarks.py` | CLNF parsing → `(T, 68, 3)` — the contract the reference repo lacked |
| `src/preprocessing/pseudo_images.py` | Pseudo-image generation; settles blocker A1 |
| `src/preprocessing/transcripts.py` | Participant spans, reusing the existing baseline implementation |
| `src/config.py`, `src/reproducibility.py` | YAML configs; seeding, environment fingerprint, run manifests |
| `configs/*.yaml` | Primary Paper A config plus the paper-text ablation arm |
| `scripts/check_dataset.py` | Validates a dataset tree before a training run |
| `tests/` | 8 test modules, synthetic fixtures for every dataset format |

### 5.2 Design decisions worth noting

**Label spaces are enforced, not documented.** `require_comparable()` raises when two
spaces are pooled. PHQ-8 (0–24), PHQ-9 (0–27) and DASS-21 (0–42) are distinct frozen
definitions; scores are range-validated, so a PHQ-9 score of 25 in a PHQ-8 column
fails loudly rather than silently redefining the target. Pooling requires an explicit
non-empty justification string, which lands in the run log.

**E-DAIC cannot silently borrow DAIC-WOZ's visual encoder.** The loaders declare
`clnf_3d_68` versus `openface_2.1.0_pose_gaze_au`, and `assert_visual_compatible()`
raises on a mismatch — implementing the prompt's "do not assume E-DAIC provides the
same input representation".

**`.gitignore` was added before anything else could land.** No dataset, venv or
checkpoint is committable, and the DAIC-WOZ filename patterns are excluded even at
the repository root.

### 5.3 Verification

```
95 passed, 8 skipped in 50.04s
```

The 8 skips are the real-data integration tests, correctly waiting for DAIC-WOZ. See
§9 for what remains unverified. One genuine defect was found and fixed during this
work: `assert_visual_compatible` accepted only loader instances, so passing classes
fell through to the wrong branch and produced a misleading message.

---

## 6. Data acquisition status

I am using the official USC ICT distribution at
`https://dcapswoz.ict.usc.edu/wwwdaicwoz/`.

### 6.1 Obtained so far (a few KB in total)

* `DAICWOZDepression_Documentation_AVEC2017.pdf` — the official data documentation
* `train_split_Depression_AVEC2017.csv`
* `dev_split_Depression_AVEC2017.csv`
* `full_test_split.csv`

### 6.2 What the documentation establishes

* **189 session folders**, session IDs 300–492. Sessions **342, 394, 398 and 460 are
  excluded** for technical reasons.
* Each session folder contains: `_CLNF_features.txt` (2-D landmarks),
  `_CLNF_features3D.txt`, `_CLNF_gaze.txt`, `_CLNF_hog.bin`, `_CLNF_pose.txt`,
  `_CLNF_AUs.csv`, `_AUDIO.wav` (16 kHz), `_COVAREP.csv`, `_FORMANT.csv`,
  `_TRANSCRIPT.csv`, plus the session video.
* **`_CLNF_features3D.txt` format confirmed**: `frame, timestamp, confidence,
  detection_success, X0…X67, Y0…Y67, Z0…Z67` — 208 columns, points in **millimetres
  in world coordinate space**. This matches the contract implemented in
  `src/preprocessing/landmarks.py`.
* **COVAREP is 100 Hz** with `VUV` (voiced/unvoiced) in column index 1 — matching the
  existing baseline's assumption and the Phase 2 test fixtures.
* Scrub handling: identifiable utterances are zeroed in audio and feature files;
  transcripts mark them with the keyword `scrubbed_entry`.
* Sessions **451, 458 and 480** are missing the interviewer's (Ellie's) transcript
  turns; session **402** has video cut ~2 minutes early; sessions **373 and 444**
  contain interruptions.

**The official splits account for all 189 sessions exactly:**

| Split file | Participants (excl. header) | Columns |
|---|---|---|
| `train_split_Depression_AVEC2017.csv` | 107 | ID, `PHQ8_Binary`, `PHQ8_Score`, Gender, + 8 item-level PHQ-8 responses |
| `dev_split_Depression_AVEC2017.csv` | 35 | same as train |
| `full_test_split.csv` | 47 | ID, `PHQ_Binary`, `PHQ_Score`, Gender — **no item-level responses** |
| **Total** | **189** | matches the session count precisely |

That the three files sum to exactly the documented session count is a useful
integrity check on the split CSVs themselves: no participant is unaccounted for, and
none is double-listed.

### 6.3 A significant discovery about the test split

The official `test_split_Depression_AVEC2017.csv` contains **participant IDs and
gender only — no PHQ-8 labels at all**. The separately published
`full_test_split.csv` does carry the labels.

Our loader already points at `full_test_split.csv` rather than
`test_split_Depression_AVEC2017.csv`, so it is unaffected. Had it used the latter, the
load would have failed loudly with "no column containing 'binary'" rather than
running with a silently empty test set — which is the intended behaviour.

A second, subtler finding: the two files use **different column names** for the same
concept — `PHQ8_Binary` / `PHQ8_Score` in the train and dev splits, but `PHQ_Binary` /
`PHQ_Score` in `full_test_split.csv`. The loader's substring matching absorbs this,
and a test covers it. This is exactly the kind of real-world schema inconsistency that
breaks a rigid loader.

### 6.4 Volume and the disk constraint

Individual participant archives range from roughly **191 MB to 980 MB**
(`300_P.zip` is 343 MB), and much of that is video and HOG data we do not need.

* Free space: **70.1 GB**
* Downloading all 189 archives intact would exceed available disk.
* A **selective-extraction plan** is therefore required: stream each archive, extract
  only the needed members, then delete the archive. Peak footprint ≈ 1 GB; retained
  features ≈ 19–25 GB before compaction, and considerably less once converted to
  compressed `.npz`.

**The bulk download has not been started.** I paused at the user's request while
investigating total archive sizes.

### 6.5 Licensing note

DAIC-WOZ is distributed under a Data Use Agreement. The endpoint currently responds
without credentials, but a lax server does not waive the agreement. Responsibility
for the DUA rests with the researcher requesting the data, and the terms govern any
redistribution or retention.

---

## 7. Environment

| Component | Version / value |
|---|---|
| Python | 3.12.10 (project virtualenv at `.venv/`) |
| PyTorch | 2.14.1+cpu |
| NumPy / pandas | 2.5.4 / 3.0.6 |
| scikit-learn / OpenCV | 1.9.1 / 5.0.0.93 |
| transformers / pytest | 5.19.0 / 9.1.1 |
| CPU | Intel i3-1005G1, 2 cores @ 1.2 GHz |
| RAM | 7.7 GB |
| GPU | Intel UHD only — **no CUDA** |
| Free disk | 70.1 GB |
| Git | `2a475e2` baseline → `3f9d6f8` Phase 2 |

Exact resolved versions are pinned in `requirements-lock.txt`. The environment is
fingerprinted automatically into every run manifest by `src/reproducibility.py`.

---

## 8. Decisions taken

| ID | Decision | Rationale |
|---|---|---|
| **A10** | Paper A follows the **released code**, not the paper text | The paper's architecture cannot produce its own stated output; the code is self-consistent. The paper-text variant is implemented as an ablation arm so the divergence is measurable. |
| **A11** | Use the **official DAIC-WOZ participant splits**, not the code's random 80/20 | Matches the paper's stated protocol, leak-free by construction, and comparable with other literature. The code's protocol is reported alongside. |

Both are recorded in `configs/paper_a_daic.yaml` and `configs/paper_a_ablation_papertext.yaml`,
and in the deviation register (`docs/deviations.md`, entries D8 and D9).

---

## 9. What is *not* verified

Stated plainly, because a progress report that omits this is not a progress report:

* **No model has been trained.** No performance figure exists.
* **No paper result has been reproduced**, and given D10 none will be described as such.
* **The loaders have never seen real DAIC-WOZ data.** They pass 95 tests against
  synthetic fixtures built to the documented format. Whether real files match those
  fixtures — encoding, whitespace, header quirks, missing sessions — is unverified
  until the integration tests run.
* **E-DAIC's label file names remain unverified.** The loader discovers and refuses to
  guess; the real names must be confirmed on arrival.
* **StudentSADD's and Moodable's schemas are unknown.** One loader requires an explicit
  choice; the other raises by design.
* **Paper B is unbuilt and, on this hardware, untrainable end to end.** A GPU route or a
  scope decision is still outstanding.

---

## 10. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Paper B infeasible on this CPU | **High** | Decide the GPU route before Phase 4; build code-first |
| Disk exhaustion during data acquisition | **High** | Selective extraction, one archive at a time, archive deleted after |
| Real files diverge from the documented format | Medium | Integration tests exist and are skipped-not-deleted; they will run on arrival |
| Results across the two papers compared incorrectly | Medium | Mandatory dataset / split / granularity / seed columns in every table |
| Multi-hour downloads on a slow connection | Medium | Resumable fetch, per-participant verification, progress reporting |
| Scope creep into a generic application | Medium | Phase gates; nothing runs before its phase's exit criteria |

---

## 11. Next steps

1. **Acquire the DAIC-WOZ features** using selective extraction, piloting on a single
   participant to confirm the archive's internal layout before scaling. Expected
   several hours of wall-clock time; the bulk download needs approval first.
2. **Run the Phase 2 exit criteria against real data** —
   `python scripts/check_dataset.py daic_woz data/raw/daic_woz` plus the 8 integration
   tests — and report split counts and any validation issues.
3. **Then begin Phase 3** (Paper A implementation), which is unblocked on design but
   needs real CLNF files to run against.

---

## 12. Document index

| Document | Purpose |
|---|---|
| `docs/research_methodology.md` | Full extraction from both papers |
| `docs/architecture_comparison.md` | Paper A vs Paper B vs existing repo |
| `docs/unresolved_details.md` | Open questions register, with status updates |
| `docs/paperA_reference_code_findings.md` | Reference-code audit; resolves A1–A8 |
| `docs/data_formats.md` | Loader contracts and dataset formats |
| `docs/deviations.md` | Every deviation, with reason |
| `docs/dependency_and_compute_audit.md` | Environment and feasibility |
| `docs/implementation_plan.md` | Phased plan (the approved programme) |
| `data/README.md`, `checkpoints/README.md`, `results/README.md` | Directory conventions |
| `PROGRESS_UPDATE.md` | Pre-existing note from the original prototype (unmodified) |
