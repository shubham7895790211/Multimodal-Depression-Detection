# Architecture Comparison and Implementation Gap Analysis (Phase 1, Deliverable 2)

Status: **Phase 1 baseline analysis (2026-10-13). Implementation & real DAIC-WOZ results are now complete** — see `PROGRESS_UPDATE.md`, `RESEARCH_ALIGNMENT.md`, and `results/summaries/`.
Companion documents: `research_methodology.md` (paper facts), `unresolved_details.md`
(contradictions), `dependency_and_compute_audit.md`, `implementation_plan.md`.

---

## 1. Paper A vs Paper B — structural comparison

| Dimension | **Paper A** (Jallaglag et al.) | **Paper B** (Khan et al.) |
|---|---|---|
| Task | Binary depression classification | Binary classification **and** PHQ regression |
| Modalities | Visual only (3D landmarks) | Text + audio + video (trimodal; audio+text on 2 of 3 datasets) |
| Stated motivation | Lightweight, privacy-preserving, interpretable | Adaptive fusion, fairness, explainability, generalisability |
| Visual input | 16 sampled frames → 68×3 landmarks → 224×224×3 pseudo-image | 32 frames @25 FPS → 224×224 RGB → ResNet |
| Text | none | RoBERTa, 128 tokens, 768-d |
| Audio | none | Wav2Vec 2.0, 16 kHz, 2 s windows, 768-d |
| Spatial encoder | 3× conv3×3 + BN + ReLU + maxpool | ResNet (pre-trained, partially frozen) |
| Temporal encoder | 2-layer LSTM, 64 units | (per-modality) + MHAN 2 layers, 8 heads |
| Fusion | **none** — single modality | concat → projection → DGN scalars → MHAN |
| Gating | none | DGN: MLP(128), sigmoid, scalar per modality |
| Attention | none | MHAN: transformer encoder, 8 heads, ffn 256 |
| Context input | none | session/speaker/turn/demographics → 64-d |
| Imbalance | class weights + focal loss + threshold calibration | not addressed for imbalance — addresses **fairness** instead |
| Fairness | not addressed | adversarial GRL, λ_fair, DPD/EOD reported |
| XAI | gate/attention weights (informal) | dedicated module: attention back-mapping + SHAP |
| Loss | weighted CE or focal | BCE + λ_fair · adversarial loss |
| Optimizer | Adam, lr 1e-4, batch 32, ≤50 epochs | AdamW (wd 0.01), lr 1e-5/1e-4, batch 16, 20 epochs |
| Data split | official dataset splits | subject-independent 70/15/15 |
| Eval unit | participant (DAIC-WOZ), **frame** (E-DAIC) | utterance → mean-pool → session |
| Seeds | mean ± SD across folds | **single seed** |
| Hardware | not stated | V100, PyTorch 2.1.0, CUDA 11.8 |
| Code | ✅ public GitHub link | ❌ none |
| Reported macro-F1 | 0.74 (DAIC-WOZ), 0.762 (E-DAIC) | 0.914 (DAIC-WOZ), 0.820 (SADD), 0.803 (Moodable) |

**Assessment.** These are not two variants of one architecture. Paper A is a
single-modality lightweight baseline explicitly designed to *avoid* multimodal
fusion. Paper B is a trimodal fusion framework. They share almost no architectural
surface beyond a generic CNN→sequence-model→classifier skeleton. The only
legitimate coupling is the master prompt's §Paper B instruction: reuse Paper A's
CNN-LSTM as a **separate visual baseline** with its own reported numbers, never
silently substituted into Paper B's visual path.

---

## 2. Where the two papers disagree on evaluation

This matters more than the architecture differences, because it determines whether
numbers from the two papers can ever be placed in the same table.

| Issue | Paper A | Paper B |
|---|---|---|
| Split protocol | original dataset splits (train/dev/test) | subject-independent 70/15/15 |
| Evaluation granularity | participant-level for DAIC-WOZ; **frame-level** for E-DAIC | utterance-level, mean-pooled to session |
| Reporting unit | mean ± SD across folds | single run |
| Thresholding | explicit, tuned on validation (0.306 / 0.489) | not mentioned |
| Binarisation cut-off | not stated | PHQ ≥ 10 |

**Consequence.** Paper A's E-DAIC F1 (0.762) is computed over **102,150 frames**,
not 275 participants. Frame-level F1 is not comparable to participant-level F1 and
will generally be optimistic, because many frames come from the same participant.
Our `results` tables must carry an explicit **granularity column**. This is a
reporting-integrity requirement, not a stylistic one.

---

## 3. Existing repository vs both papers

The repository currently contains six Python modules. Critically:

> **The existing code is not a faithful implementation of either paper.**

It is a *third* architecture — a gated-fusion model over hand-crafted per-modality
summary features — that is thematically inspired by both papers. The repository's
own `RESEARCH_ALIGNMENT.md` is honest about this. The mapping is:

### 3.1 What exists

| File | Contents |
|---|---|
| `src/data.py` | `MODS = ["text","audio","visual"]`; `FeatureDataset`; `_standardise` (train-split statistics only — leakage-safe); `load_daic` reading `labels.csv` + `<pid>.npz`; `make_synthetic` (smoke test); `feature_dims` |
| `src/extract_features.py` | DAIC-WOZ → K=16 chunked stats per modality. text: DistilRoBERTa mean-pooled, **768-d**. audio: COVAREP mean+std, **148-d**. visual: CLNF 3D landmark mean+std, **408-d**. Participant speech only; voiced / `success` filtering |
| `src/model.py` | `ModalityEncoder`: LayerNorm→Linear→GELU→Dropout→**BiGRU**→mean-pool. `RobustFusion`: learned missing-token, gate MLP over `[flatten(E); avail]` → **masked softmax, normalised over available modalities**, 1-layer `TransformerEncoder` (4 heads, d=128), masked mean-pool, `Linear(d,2)` |
| `src/train.py` | `focal_weighted_ce`, inverse-frequency class weights, AdamW lr 3e-4 wd 1e-2, batch 16, 30 epochs, grad-clip 1.0, dev-set macro-F1 threshold tuning, 7-subset modality ablation, multi-seed, checkpoint + threshold metadata |
| `src/landmark_cnn_lstm.py` | Paper-A-shaped scaffold: `uniform_sample(…, 16)`, `landmarks_to_pseudoimages` (**scatter-based**, 224×224×3), `LandmarkCNNLSTM` (conv 16/32/64 + BN + ReLU + maxpool, adaptive-avg-pool, `Linear(64,128)`, LSTM 2×64, dropout 0.5) |

### 3.2 Feature-level gaps

| Paper requirement | Paper | Implemented? | Note |
|---|---|---|---|
| Text: RoBERTa, 128 tokens, contextual embeddings | B | ⚠️ partial | Uses **DistilRoBERTa**, mean-pooled per utterance, then chunk-mean over 16 segments. Paper B is RoBERTa + utterance-level + pool. Different model and different pooling point |
| Audio: Wav2Vec 2.0, raw waveform, no handcrafted features | B | ❌ | Uses **COVAREP** 148-d hand-crafted features. Paper B explicitly states "without handcrafted feature extraction" |
| Visual: ResNet per frame + temporal layer | B | ❌ | Uses **CLNF 3D landmark** mean+std summary statistics |
| Visual: 68×3 landmarks → 224×224 pseudo-image → CNN | A | ⚠️ partial | Scaffold exists but is **scatter-based**, not the paper's undefined interpolation; not wired in |
| 16 uniformly sampled frames | A | ✅ | `uniform_sample` matches, including repeat-when-short |

### 3.3 Architecture-level gaps

| Paper requirement | Paper | Implemented? | Note |
|---|---|---|---|
| CNN-LSTM: 3 conv + 2×64 LSTM + dropout 0.5 | A | ⚠️ partial | Structure matches, but channel widths (16/32/64) are ours since the paper omits them; the paper's "flatten → 128-d" is dimensionally impossible (see `unresolved_details.md` A2) and we substitute adaptive-avg-pool + `Linear(64,128)` |
| Dynamic Gating Network, MLP(128), **sigmoid**, scalar per modality | B | ⚠️ partial | Gate exists but uses **masked softmax normalised over available modalities**, not independent sigmoids (B5), and sees no contextual embedding |
| Contextual embedding (session/speaker/turn/demographics), 64-d | B | ❌ | Absent entirely |
| MHAN: 2 layers, 8 heads, ffn 256 | B | ⚠️ partial | Present but 1 layer, 4 heads, ffn = 2·d — different configuration |
| Encoders: RoBERTa + Wav2Vec 2.0 + ResNet, frozen-low/fine-tuned-high | B | ❌ | Uses BiGRU over cached summary features |
| Fairness: adversarial GRL, λ_fair, DPD/EOD | B | ❌ | **Entire component absent** |
| XAI module: attention back-mapping + SHAP | B | ❌ | **Entire component absent** |
| Modality dropout | B | ✅ (ours, not theirs) | Implemented in `model.py`; Paper B names it as *future work*, so this is a deviation beyond the paper, not a replication of it |

### 3.4 Evaluation-level gaps

| Requirement | Implemented? | Note |
|---|---|---|
| Participant-level splits, no leakage | ✅ | Splits come from dataset-provided files; standardisation is train-only |
| Threshold tuned on validation only | ✅ | `best_threshold` on dev; leak-free |
| Multi-seed mean ± SD | ✅ | Paper B does not do this — our protocol is stricter |
| Modality ablation over 7 subsets | ✅ | Exceeds both papers |
| Expanded metrics (spec, bal-acc, ROC-AUC, PR-AUC) | ✅ | Exceeds Paper A |
| Fairness metrics (DPD, EOD) | ❌ | Absent |
| Regression metrics (CCC, RMSE) | ❌ | Absent — Paper B reports both classification and regression |
| Frame-level vs participant-level distinction | ❌ | Not modelled |
| Cross-dataset evaluation | ❌ | TODO in the repo |
| Real-data results | ❌ | **Nothing has ever been run** |

### 3.5 Honest summary of the delta

```
Paper A faithful implementation:   ~15%   (scaffold only; interpolation undefined in source)
Paper B faithful implementation:   ~20%   (fusion skeleton only; fairness + XAI + encoders missing)
Shared infrastructure reuse:       good   (data plumbing, splits, thresholds, metrics, ablations)
```

The reusable value in the existing repository is the **evaluation discipline** —
leakage-safe splits, validation-only thresholding, multi-seed reporting, subset
ablations. That is worth preserving and extending. The **models themselves are not
the papers' models**, and should not be presented as such.

---

## 4. Consequence for the build

Three consequences follow directly, and they shape `implementation_plan.md`:

1. **Paper A and Paper B need separate model trees.** The prompt's required
   structure already anticipates this (`models/paper_a_cnn_lstm.py`,
   `paper_b_*.py`). No shared encoder.
2. **The existing `src/` tree should be preserved, not overwritten.** It is a
   working gated-fusion baseline with sound evaluation plumbing, and per the master
   prompt it must be reviewed before replacement. Recommended disposition: keep it
   as a third reference baseline ("Repo baseline"), and build the two paper
   implementations alongside it.
3. **Fairness and XAI are net-new, not extensions.** Paper B's §E and §F are
   currently 0% present. They also depend on the two hardest blockers — the
   sensitive-attribute question (B7/B9) and the attention back-mapping (B10).
