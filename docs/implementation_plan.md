# Phased Implementation Plan (Phase 1, Deliverable 5)

Status: **proposal awaiting your approval. No code will be written until you approve.**

---

## 1. Guiding principles

1. **Preserve, do not overwrite.** The existing `src/*.py` runs a working
   gated-fusion baseline with sound evaluation plumbing. It stays. New work is
   added *alongside* it, never on top of it.
2. **Two paper implementations are separate model trees.** They share only data
   plumbing and evaluation code.
3. **Every deviation is recorded** in `docs/deviations.md`, with a reason.
4. **No fabricated numbers, ever.** Synthetic output is labelled synthetic.
5. **Approval gates.** No expensive run starts without your go-ahead.

---

## 2. Target repository structure

Adapted from the master prompt §5 to fit the existing repository. **`src/` existing
files are untouched**; they become the "repo baseline" and are imported by the
experiment harness where useful.

```
depression_mm/
  docs/                        # ← Phase 1 (created)
    research_methodology.md
    architecture_comparison.md
    unresolved_details.md
    dependency_and_compute_audit.md
    implementation_plan.md      # this file
    deviations.md               # ← Phase 2+ (living document)
  configs/                      # ← Phase 2  (yaml per experiment)
  data/
    raw/                        # ← you supply datasets here (git-ignored)
    processed/                  # ← cached features (git-ignored)
  src/
    data.py  model.py  train.py extract_features.py      # EXISTING — untouched
    landmark_cnn_lstm.py  __init__.py                    # EXISTING — untouched
    datasets/                   # ← Phase 2  paperA/paperB/studentsadd/moodable loaders
    preprocessing/              # ← Phase 2  pseudo-images, audio, text, alignment
    models/
      paper_a_cnn_lstm.py       # ← Phase 3
      paper_b_text_encoder.py   # ← Phase 4
      paper_b_audio_encoder.py  # ← Phase 4
      paper_b_visual_encoder.py # ← Phase 4
      dynamic_gating.py         # ← Phase 4
      multimodal_attention.py   # ← Phase 4
      fairness.py               # ← Phase 4
      explainability.py         # ← Phase 4
    training/                   # ← Phase 3
    evaluation/                 # ← Phase 3  metrics, fairness metrics
    experiments/                # ← Phase 5  one module per experiment
    api/                        # ← Phase 6  FastAPI
  frontend/                     # ← Phase 6  React + TypeScript
  tests/                        # ← every phase
  scripts/                      # ← reproducible entry points
  results/                      # ← git-ignored
  checkpoints/                  # ← git-ignored
  .gitignore                    # ← Phase 2 (FIRST thing to add)
  requirements.txt              # EXISTING — extend, do not replace
  README.md                     # EXISTING — extend, do not replace
```

**Git state:** baseline commit `2a475e2` holds the pristine 10-file prototype.
Every later phase lands as its own commit, so any regression is one `git revert` away.

---

## 3. Phases

### Phase 2 — Data pipeline
**Deliverable:** dataset loaders + schema validation + preprocessing + unit tests.
**Build:** `src/datasets/` per-dataset loaders (no shared schema assumption);
`src/preprocessing/` pseudo-image generation, audio segmentation, text tokenisation,
temporal alignment; label-mapping documents; `.gitignore`.
**Tests:** parsing, label mapping, participant-level split integrity, pseudo-image
shape, empty/corrupt-file handling, incompatible-schema rejection.
**Data needed:** DAIC-WOZ (at minimum `*_TRANSCRIPT.csv`, `*_COVAREP.csv`,
`*_CLNF_features3D.txt`, split CSVs). **I will ask you for this when we get here.**
**Compute:** negligible (seconds–minutes).
**Exit criteria:** loaders pass tests on **real** files; split integrity verified;
no participant appears in two splits.

### Phase 3 — Paper A
**Deliverable:** reproducible CNN-LSTM implementation + evaluation script.
**Build:** `models/paper_a_cnn_lstm.py` faithful to A1/A2/A3 decisions;
E-DAIC OpenFace path separately; training with class weights / focal loss /
threshold calibration; checkpointing.
**Tests:** tensor shapes B,T,3,224,224 → B,T,128 → logits B,2; sampler length
invariants; threshold calibration operates on validation only.
**Compute:** ~3 h for 1 seed on DAIC-WOZ; ~45 h for the full 5-seed × 3-loss grid.
**Exit criteria:** smoke test passes; 1-seed DAIC-WOZ run completes with saved
predictions; **only then** scale to multi-seed.

### Phase 4 — Paper B
**Deliverable:** modular trimodal implementation + tests.
**Build:** RoBERTa / Wav2Vec 2.0 / ResNet encoders; DGN (per B4/B5 decisions);
MHAN; adversarial fairness module (B7/B8/B9); XAI module (B10); unimodal heads.
**Tests:** gate weight ranges, attention tensor dims, missing-modality masks,
fairness loss correctness (including the GRL sign), SHAP attribution shapes.
**Compute:** writing/testing is cheap; **training is not feasible here** (see
`dependency_and_compute_audit.md` §5.3). Validation will use tiny synthetic batches.
**Exit criteria:** all modules pass shape/correctness tests on synthetic data;
a full forward+backward completes on a miniature fixture.

### Phase 5 — Experiments
**Deliverable:** experiment suite + results report.
**Build:** E1 Paper A replication (weighted CE vs focal; default vs calibrated
threshold); E2 unimodal baselines; E3 fusion baselines (early / intermediate /
late / DGN / DGN+MHAN); E4 missing-modality robustness (natural vs simulated,
reported separately); E5 fairness; E6 explainability; E7 cross-dataset.
**Compute:** E1–E4 feasible on CPU for Paper A. Paper B experiments depend on the
GPU decision.
**Exit criteria:** every reported number traceable to a saved config + predictions
file; results table carries split / granularity / seed columns (see X1).

### Phase 6 — Application
**Deliverable:** FastAPI backend + React/TypeScript dashboard.
**Build:** 12 dashboard panels per master prompt §6; validated endpoints; honest
labelling of checkpoint availability.
**Compute:** negligible. Node.js installed at the **start** of this phase.
**Exit criteria:** dashboard runs end-to-end against a real checkpoint and clearly
marks anything that is not backed by a trained model.

### Phase 7 — Verification
**Deliverable:** tested app, README, final report, limitations list.
**Build:** full test run, checkpoint-load inference verification, missing-modality
workflow, documentation pass.
**Exit criteria:** tests pass; setup instructions reproduce on a clean shell.

---

## 4. Immediate next actions (in order)

| # | Action | Blocked on |
|---|---|---|
| 1 | Fetch Paper A's GitHub repo and resolve A1/A2/A3 | nothing — **can start now** |
| 2 | Decide Python 3.12 vs 3.10 (`dependency_and_compute_audit.md` §1) | you |
| 3 | Decide the GPU route for Paper B (§5.6) | you |
| 4 | Add `.gitignore`, then install dependencies | Phase 2 start |
| 5 | Obtain DAIC-WOZ (features only) | **you** |
| 6 | Build Phase 2 loaders | 5 |

**Strong recommendation on action 1.** Paper A publishes its code. Reading it would
convert A1, A2 and A3 — the three highest-priority Paper A blockers — from guesses
into facts. It costs one `git clone` and a careful read. I have not done this yet
because Phase 1 was scoped to the two PDFs and the repository.

---

## 5. Deviation register (to be maintained in `docs/deviations.md`)

Pre-seeded with what we already know will deviate:

| ID | Deviation | Reason |
|---|---|---|
| D1 | Python 3.12 + modern PyTorch, not 3.10.12 + 2.1.0 | torch 2.1.0 has no cp312 wheels |
| D2 | CPU-only, no V100 | hardware; no GPU on this machine |
| D3 | Paper A pseudo-image procedure substituted (if A1 unresolved) | paper does not define it |
| D4 | Paper A 128-d head via global-pool + linear (if A2 unresolved) | paper's stated shapes are impossible |
| D5 | Repo baseline retained as a third baseline model | existing working code; not one of the papers |
| D6 | Multi-seed reporting for Paper B | paper reports a single seed |
| D7 | E-DAIC evaluation granularity (if sequence-level) | frame-level is ~4 days/seed here |

---

## 6. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Paper B infeasible on this hardware | **High** | Decide GPU route early; build code-first |
| Paper A's core preprocessing is undefined | **High** | Fetch the authors' code before Phase 3 |
| Datasets unavailable / DUA turnaround | **High** | Start the access request now; build against synthetic fixtures meanwhile |
| Paper B's 91.4% F1 is unreproducible | Medium | Report honestly; never tune toward the paper's number (X3) |
| 7.7 GB RAM OOM during trimodal work | Medium | Small batches; frozen-encoder mode; gradient checkpointing |
| Results across papers compared incorrectly | Medium | Enforce split/granularity/seed columns in every table |
| Scope creep into a generic app | Medium | Phase gates; nothing runs before its phase's exit criteria |

---

## 7. What I need from you to proceed

1. **Approval of this plan** (or amendments).
2. **Permission to fetch Paper A's public code repository** — highest-value single
   action available for fidelity.
3. **A decision on the GPU route** for Paper B (§5.6 of the compute audit).
4. **The DAIC-WOZ feature files** when we reach Phase 2 — I will ask explicitly at
   that point, per your instruction, and not before.
