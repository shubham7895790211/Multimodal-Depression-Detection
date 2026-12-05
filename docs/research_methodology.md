# Research Methodology Extraction (Phase 1, Deliverable 1)

Project: **BT0639 — Robust Multimodal Depression Detection**
Status of this document: **Phase 1 methodology extraction (2026-10-13). Subsequent implementation and real DAIC-WOZ results are recorded in `PROGRESS_UPDATE.md` and `results/summaries/`.**

Labels used throughout:

| Tag | Meaning |
|---|---|
| `[PAPER]` | Explicitly stated in the paper text, table, equation, or figure caption |
| `[INFERRED]` | Not stated; a reasonable reading or a standard practice we are filling in |
| `[UNRESOLVED]` | Genuinely ambiguous, self-contradictory, or absent — cannot be implemented faithfully without a decision |

---

## 0. Sources

Both papers are local PDFs (not in the repository):

| Label | File | Identity |
|---|---|---|
| **Paper A** | `C:\Users\ASUS\Downloads\biomedinformatics-06-00008.pdf` | Jallaglag, A.; Sabri, M.A.; Yahyaouy, A.; Aarab, A. *Lightweight Depression Detection Using 3D Facial Landmark Pseudo-Images and CNN-LSTM on DAIC-WOZ and E-DAIC.* BioMedInformatics **2026**, 6(1), 8. DOI 10.3390/biomedinformatics6010008. Received 23 Nov 2025; accepted 30 Jan 2026; published 4 Feb 2026. 22 pages. |
| **Paper B** | `C:\Users\ASUS\Downloads\mathematics-14-00711-v2.pdf` | Khan, L.; Khan, M.Z.; Aljubayri, I. *A Comprehensive Framework for Multi-Modal Depression Detection: Integrating Adaptive Fusion, Fairness Regularization, and Explainable AI.* Mathematics **2026**, 14(4), 711. DOI 10.3390/math14040711. Received 13 Jan 2026; accepted 15 Feb 2026; published 18 Feb 2026. 29 pages. |

Text extracted with `pdftotext -layout` (Poppler 25.07.0) to
`%LOCALAPPDATA%\Temp\mm_papers\`. Equations were verified against the extracted
linearised forms; no page was rendered as an image, so **figure interiors were not
inspected** — only figure captions. Figures 1–4 (A) and Figures 1–7 (B) are
architecture/result plots whose internal labels are `[UNRESOLVED]`.

---

## 1. Paper A — CNN-LSTM on 3D facial landmark pseudo-images

### 1.1 Claim and scope
`[PAPER]` A **purely visual**, non-multimodal pipeline. Input is a temporal series of
3D facial landmarks only — no raw video, no audio, no text, no fusion. The claimed
contribution is privacy preservation, low compute, and interpretability.

### 1.2 Datasets
| Item | Value | Tag |
|---|---|---|
| DAIC-WOZ interviews used | 189 | `[PAPER]` §3.1.6 |
| DAIC-WOZ label | PHQ-8 severity, binarised | `[PAPER]` |
| DAIC-WOZ feature source | `*_CLNF_features3D.txt` (3D facial landmarks) | `[PAPER]` §3.1.1 |
| E-DAIC interviews used | 275 | `[PAPER]` §3.1.6 |
| E-DAIC feature source | OpenFace 2.1.0 — head pose, gaze, facial action units | `[PAPER]` §3.1.1, §4.2.3 |
| Splits | "original training, validation, and test splits defined by the dataset authors" | `[PAPER]` §3.1.6 |
| Raw video used? | No — pre-extracted features only | `[PAPER]` §3.1.6 |

`[UNRESOLVED]` The binarisation cut-off for PHQ-8 is never stated for Paper A
(Paper B states PHQ ≥ 10 for its own work — see §2.2). Paper A only ever names
"depressed / non-depressed".

### 1.3 Preprocessing and input representation
`[PAPER]` Frame-level representation, Eq. (1)–(2):

```
x_t ∈ R^{N×3},  t = 1..T        (1)   N landmarks per frame, 3 coords each
X   = {x_1..x_T} ∈ R^{T×N×3}    (2)
```

`[PAPER]` Frame sampling (§3.1.1 "Temporal Segmentation and Frame Sampling"):
- **16 frames** uniformly sampled per participant sequence.
- Longer sequences: "evenly sub-sampled".
- Shorter sequences: **repeated** to reach 16.

`[PAPER]` Pseudo-image generation (§3.1.2, "Pseudo-Image Generation from 3D Facial Landmarks"):
- "Video frames are represented by a **68 × 3** matrix".
- "Each landmark matrix is **interpolated to the fixed resolution of 224 × 224**".
- "The representation is then **replicated three times** (channels)".
- Result: `224 × 224 × 3`, fed to the CNN.
- The paper acknowledges the RGB channels "are not orthogonal coordinates" — the
  encoding is traded for CNN compatibility.

`[UNRESOLVED]` **The interpolation procedure is not defined.** A `68 × 3` matrix is
being "interpolated to 224 × 224" — 68 rows × 3 columns → 224 rows × 224 columns.
No resampling axis (row-wise then column-wise? 2-D bilinear over a 68×3 grid?
zero-padding then resampling?) is specified, and N=68 in the text conflicts with
$N$ being a free symbol in Eq. (1). This is the single largest blocker to a faithful
Paper A replication. See `unresolved_details.md` A1.

### 1.4 Architecture
`[PAPER]` Two blocks (§3.1.2).

**CNN (spatial), one frame at a time:**
- 3 convolutional layers.
- Kernel size `3 × 3` everywhere.
- ReLU activation, `σ(x) = max(0, x)`.
- **Each** convolutional layer is followed by a max-pooling layer:
  `P(i,j,k) = max_{(u,v) ∈ {0,1}²} F(2i+u, 2j+v, k)` → 2×2, stride 2.
- Batch normalization described: `x̂ = (x − μ)/√(σ² + ε)`, `y = γx̂ + β`.
- "The output of the final convolutional layer is **flattened into a 128-dimensional
  feature vector**", passed to the LSTM.

`[UNRESOLVED]` A1/A2 — this architecture is dimensionally **inconsistent as written**.
224 → 112 → 56 → 28 after three 2×2/stride-2 pools. Flattening the 28×28 map gives
`784 · C` features, and `784 · C = 128` has no integer solution for the channel count
`C`. So "flattened into 128-d" cannot follow from "three conv layers each followed by
max-pooling" at 224×224 input. Resolution requires either an extra projection/global
pool (what our existing scaffold does), no pooling on the last layer, or a different
input size. **Not stated.**

`[UNRESOLVED]` The number of filters per convolutional layer is **never given**.
Only the 128-d output is specified.

`[UNRESOLVED]` BatchNorm placement (before/after ReLU, relative to pooling) is
not specified beyond "batch normalization as specified".

**LSTM (temporal):**
- `h_t^LSTM = LSTMCell(h_{t−1}^LSTM, h_t^CNN)`
- **2 stacked layers, 64 hidden units each.**
- Receives the 128-d per-frame vector at each step.
- Initial hidden state `h_0 = 0`; final hidden state `h_T` carries the sequence.
- Dropout **0.5**, "applied after CNN and LSTM layers" (§3.1.4).

**Classification head:**
- Fully connected layer + softmax, `C = 2`.
- `z = W·h_T^LSTM + b ∈ R^C`, `ŷ_i = e^{z_i} / Σ_j e^{z_j}`.

`[UNRESOLVED]` A3 — §4.2.3 states "we utilize a **bidirectional** LSTM to process
time-series data", while §3.1.2 defines a plain stacked `LSTMCell` with `h_T` as the
carrier. Unidirectional vs bidirectional is **not reconcilable from the text**.

`[INFERRED]` "TimeDistributed CNN" is named in §4.1.3 — a Keras idiom meaning the CNN
is applied independently per frame with shared weights. This agrees with the
per-frame `f^CNN(x_t)` formulation.

### 1.5 Class-imbalance handling
`[PAPER]` Three mechanisms.

Class weights, inverse frequency:
```
w_i = N / (C · N_i)          N_i = samples in class i, N = total, C = number of classes
```

Weighted cross-entropy:
```
L_WCE = − Σ_{i=1..C} w_i · y_i · log(ŷ_i)
```

Focal loss:
```
L_FL = − Σ_{i=1..C} w_i · (1 − ŷ_i)^γ · y_i · log(ŷ_i)      γ ≥ 0, "typically set to 2"
```

`[PAPER]` Threshold calibration: "the final classification threshold was calibrated
using the validation set only", "selected by maximizing the macro-averaged F1-score
on the validation set", explicitly to avoid leakage.

### 1.6 Training / optimisation
| Hyperparameter | Value | Tag |
|---|---|---|
| Optimizer | Adam | `[PAPER]` §3.1.4 |
| Learning rate | `1 × 10⁻⁴` | `[PAPER]` |
| Batch size | 32 | `[PAPER]` |
| Epochs | up to 50 | `[PAPER]` |
| Dropout | 0.5 (after CNN and LSTM layers) | `[PAPER]` |
| Focal γ | 2 | `[PAPER]` ("typically") |
| Tuning method | manual, validation-set driven; **no grid search** | `[PAPER]` |
| Early stopping | none — losses "converged before 50 epochs" | `[PAPER]` |
| Weight decay / LR schedule | **not stated** | `[UNRESOLVED]` |
| Loss init (class weights from which split) | **not stated** | `[UNRESOLVED]` |

### 1.7 Reported results — **reference values, not ours**
`[PAPER]` These are the paper's own numbers. **We are not entitled to claim them.**

**DAIC-WOZ** (Table 1; described as test set in the caption, "validation set" in §4.1 text — see `unresolved_details.md` A6):

| Metric | Class 0 (non-dep) | Class 1 (dep) | Overall |
|---|---|---|---|
| Precision | 0.85 | 0.62 | 0.77 |
| Recall | 0.77 | 0.73 | 0.76 |
| F1 | 0.81 | 0.67 | **0.74** |
| Support | 22 | 11 | 33 |

- Macro-F1 **0.74 ± 0.03**; accuracy **76%**; ROC-AUC **0.83**; AP **0.80**.
- Calibrated threshold **0.306**.
- Variants (Table 2): CNN 0.57 ± 0.02; CNN-LSTM 0.69 ± 0.03; CNN-LSTM + imbalance handling 0.74 ± 0.03.

**E-DAIC** (Table 4, explicitly **frame-level**):

| Metric | Class 0 | Class 1 | Overall |
|---|---|---|---|
| Precision | 0.918 | 0.59 | 0.754 |
| Recall | 0.85 | 0.74 | 0.795 |
| F1 | 0.883 | 0.641 | **0.762** |
| Support | 79,081 | 23,069 | **102,150** |

- Macro-F1 **0.762 ± 0.03**; accuracy **77%**; ROC-AUC **0.853**; AP **0.828**.
- Calibrated threshold **0.489**.
- Variants (Table 5): CNN 0.68; CNN-LSTM 0.74; CNN-LSTM + imbalance handling 0.762.

`[PAPER]` No statistical significance testing; variability across folds reported as
mean ± SD, explicitly **not** confidence intervals.

### 1.8 Stated limitations
`[PAPER]` Small dataset, no significance testing, DAIC-WOZ/E-DAIC privacy restrictions
prevent publishing raw frame sequences, results contextual not SOTA.

### 1.9 Available code
`[PAPER]` §Data Availability: `https://github.com/JALLAGLAG/lightweight-depression-detection-3d-landmarks/`.
**Not yet inspected.** This is the highest-value external artifact for Paper A
fidelity — it would resolve A1/A2/A3 directly. See `implementation_plan.md` §4.

---

## 2. Paper B — Adaptive fusion + fairness + XAI

### 2.1 Claim and scope
`[PAPER]` A full **text + audio + video** multimodal framework with four claimed
components: Dynamic Gating Network (DGN), Multi-Head Attention Network (MHAN),
adversarial fairness regularisation, and an XAI module.

### 2.2 Datasets
`[PAPER]` §3.1, Table 2:

| Dataset | Participants | Modalities | Data types | Label |
|---|---|---|---|---|
| DAIC-WOZ | 189 | Audio, Video, Text | WAV, MP4, transcripts | PHQ-8; demographic metadata available |
| StudentSADD | 300 | Audio, Text | WAV, transcripts | **conflicting** — §3.1 says PHQ-9; Table 2 says DASS-21 |
| Moodable | 200+ | Audio, Text | WAV, diary, HR, GSR, accel | multi-label mood annotations |

`[PAPER]` Binarisation: "PHQ ≥ 10 indicates depression, PHQ < 10 denotes non-depression" (§5.7).

`[UNRESOLVED]` B1 — StudentSADD is labelled **PHQ-9** in the body text and
**DASS-21** in Table 2. These are *not* interchangeable instruments. Per the master
prompt this must not be silently unified; it is directly relevant to whether
StudentSADD can be used as a comparable target at all.

`[UNRESOLVED]` B2 — Moodable is described as "multi-label mood annotations", and
Table 4 lists Moodable as Audio + Text only, yet the framework is presented as
trimodal throughout. How the multi-label Moodable target becomes the reported binary
F1 of 80.30 is not described.

`[PAPER]` ✓ Note the deliberately honest detail: only DAIC-WOZ has the demographic
attributes needed for the fairness analysis; §5.5 states this and restricts fairness
evaluation to DAIC-WOZ.

### 2.3 Preprocessing
| Modality | Steps | Tag |
|---|---|---|
| Video | 25 FPS uniform resample; `L_V = 32` consecutive frames (~1.28 s) per utterance; resize 224×224; ImageNet normalisation | `[PAPER]` §4.1.1 |
| Audio | 16 kHz; zero mean / unit variance; 2 s windows, 50% overlap; energy-based VAD silence removal; **no handcrafted features** | `[PAPER]` §4.1.2 |
| Text | lowercase; strip non-linguistic symbols and filler tokens; RoBERTa tokenizer; `L_T = 128`; truncate / pad | `[PAPER]` §4.1.3 |
| Alignment | all modalities aligned at **utterance** level; padding + masking when lengths differ | `[PAPER]` §4.1.4 |
| Audio aug | pitch shift, time stretch, noise injection, volume alteration | `[PAPER]` §3.2 |
| Video aug | scaling, rotation, colour jitter, temporal shift | `[PAPER]` §3.2 |
| Text aug | **not described** | `[UNRESOLVED]` §3.2 mentions augmentation "against individual modalities" but lists only audio and video |

### 2.4 Encoders
`[PAPER]` §4.2 — all three are pre-trained, fine-tuned end-to-end, with lower layers
frozen and higher layers fine-tuned (§4.6).

| Modality | Encoder | Symbol | Dim | Tag |
|---|---|---|---|---|
| Video | ResNet backbone per frame, then a temporal layer (e.g. 1D-CNN) | `E_V` | `d_V = 512` "after temporal pooling" | `[PAPER]` §4.2.1, §5.2 |
| Audio | Wav2Vec 2.0 (fine-tuned; pre-trained on 53,000 h) | `E_A` | `d_A = 768` | `[PAPER]` §4.2.2, §5.2 |
| Text | RoBERTa ([CLS] token, or mean pooling) | `E_T` | `d_T = 768` | `[PAPER]` §4.2.3, §5.2 |

`[PAPER]` Eqs. (1)–(3) declare all three as **sequences**:
`E_V ∈ R^{L_V×d_V}`, `E_A ∈ R^{L_A×d_A}`, `E_T ∈ R^{L_T×d_T}`.

`[UNRESOLVED]` B3 — §5.2 says `d_V = 512` "for video features **after temporal
pooling**", i.e. a *vector*, while Eq. (1) gives a `L_V × d_V` *sequence*. Which
ResNet variant, and which temporal layer type, are also unspecified ("e.g. 1D-CNN").
Wav2Vec 2.0 is a very large model family — **base vs large is not stated**
(`d_A = 768` implies base). RoBERTa variant is not stated either (`d_T = 768` implies base).

### 2.5 Fusion core
`[PAPER]` §4.3, Eqs. (4)–(16). Pipeline:

1. **Concatenate**: `E_Concat = [E_V ; E_A ; E_T] ∈ R^{d_V+d_A+d_T}` (Eq. 4).
2. **Project to shared space**: `E_fused_initial = ReLU(W_p [E_V; E_A; E_T] + b_p)` (Eq. 5 as printed is malformed — missing bracket).
3. **Contextual embedding**: `E_Context = Embedder_Context(Contextual Info) ∈ R^{d_Context}` (Eq. 6).
   Contextual info = session ID, speaker ID, conversational turn number, demographic indicators.
   `d_Context = 64`. `[PAPER]` §5.2.
4. **Dynamic Gating Network** (Eq. 7):
   ```
   H_gate = ReLU(W_gate1 [E_fused_initial ; E_Context] + b_gate1)
   [W_V, W_A, W_T] = Sigmoid(W_gate2 H_gate + b_gate2)
   ```
   `[PAPER]` §5.2: two-layer MLP, **hidden dim 128**, ReLU, **sigmoid output**.
   `[PAPER]` §4.3.3: produces "a single **scalar** weight per modality", not
   vector or temporal gates — a deliberate choice for complexity, stability and
   interpretability.
5. **Weighted embedding** (Eq. 8): `E_m^weighted = W_m · E_m` for `m ∈ {V, A, T}`.
6. **MHAN** (Eqs. 9–14): standard transformer self-attention over `E_weighted`.
   `[PAPER]` §5.2: **2 transformer encoder layers, 8 attention heads, FFN hidden dim 256**.
   Residual + LayerNorm: `H_Attn = LN(E_weighted + MultiHead(Q,K,V))`,
   `E_fused_deep = LN(H_Attn + FFN(H_Attn))`.
7. **Prediction head** (Eqs. 15–16): single dense layer + sigmoid for binary;
   linear for PHQ-8 regression.

`[UNRESOLVED]` B4 — **Eq. (4) is a vector concatenation** (`R^{d_V+d_A+d_T}`) but
Eqs. (1)–(3) produce sequences and Eq. (14) says `E_fused_deep ∈ R^{d_final_fused}`.
The paper switches between sequence-level and vector-level notation without
reconciling them. Whether the encoders pool before fusion, or whether fusion is
sequence-wise, is **not determinable**. This governs the whole fusion implementation.

`[UNRESOLVED]` B5 — the DGN output is **independent per-modality sigmoids**, so
`W_V + W_A + W_T ≠ 1`. But §4.3.4 and §5.7 discuss *relative* contribution
("Visual 14%, Audio 50.4%, Text 35.6%") which requires normalisation. Whether the
reported percentages are post-hoc normalised, or the gate is normalised and Eq. (7)
is wrong, is **not stated**. Note **our existing repo assumes normalisation** — see
`architecture_comparison.md` §3.

`[UNRESOLVED]` B6 — §4.3.4 expands DGN as "**Decision** Guidance Network";
§4.3.3 and everywhere else say "**Dynamic** Gating Network". Assumed to be a typo
for Dynamic Gating Network. `[INFERRED]`

### 2.6 Loss and fairness regularisation
`[PAPER]` §4.4, Eqs. (17)–(19):

```
L_Total = L_Task + λ_fair · L_Fairness                                   (17)
L_Task  = −(1/N) Σ_i [ y_i log ŷ_i + (1−y_i) log(1−ŷ_i) ]               (18)   BCE
L_Fairness = −E[ log D(E_fused_deep) ]                                   (19)   adversarial
```

`[PAPER]` Adversarial debiasing with a **gradient reversal layer (GRL)**:
- A separator network `D` predicts sensitive attributes from `E_fused_deep`.
- `D` is optimised to **minimise** `L_Fairness`; the main network **maximises** it via GRL.
- Sensitive attributes `S` (gender, age group, accent) enter **only** the fairness
  branch — never the feature extraction, fusion, or prediction path.
- The paper is explicit that this does **not** enforce identical predictions across
  groups; it reduces spurious reliance on `S`.

`[UNRESOLVED]` B7 — `λ_fair` "is tuned using a grid search (e.g., values from 0.01 to
1.0) on a **separate fairness validation set**". No such set is defined anywhere
else; §5.1 defines only a 70/15/15 subject-level split. Unclear whether "separate"
means the 15% validation split, or a further partition of it.

`[UNRESOLVED]` B8 — the architecture of `D` (depth, hidden size, per-attribute
multi-head or one-vs-rest) is **not stated**.

`[UNRESOLVED]` B9 — which sensitive attribute(s) were actually used for training
vs. only for evaluation is not stated. §5.5 reports gender only; §4.4 lists gender,
age group, and accent.

### 2.7 XAI module
`[PAPER]` §4.5:
- MHAN attention weights, **mapped back** to originating unimodal inputs, to
  identify influential video frames / acoustic segments / textual tokens.
- **SHAP** (Lundberg & Lee 2017) for feature-level attribution on the
  modality-aware prediction heads.
- Explicit statement that the module explains, and does not alter, predictions.

`[UNRESOLVED]` B10 — "attention scores are mapped back to their corresponding
unimodal representations" is a claim without a defined mapping. With late/deep
fusion and pooled representations, a well-defined reverse mapping to input tokens
requires alignment information that the paper does not specify. **This is the
component of Paper B most at risk of being nominally, not faithfully, implemented.**

`[INFERRED]` Attention weights are a salience signal, **not** a causal explanation.
The master prompt requires this distinction be preserved in any output we produce.

### 2.8 Training setup
| Hyperparameter | Value | Tag |
|---|---|---|
| Framework | PyTorch 2.1.0, CUDA 11.8 | `[PAPER]` §5.2 |
| Hardware | NVIDIA **V100** GPU | `[PAPER]` §5.2 |
| Python | 3.10.12 | `[PAPER]` §5.2 |
| Libraries | HuggingFace Transformers | `[PAPER]` §5.2 |
| LR (unimodal encoders) | `1 × 10⁻⁵` | `[PAPER]` §5.2 |
| LR (fusion module) | `1 × 10⁻⁴` | `[PAPER]` §5.2 |
| Batch size | 16 | `[PAPER]` §5.2 |
| Epochs | 20 | `[PAPER]` §5.2 |
| Optimizer | AdamW, weight decay 0.01 | `[PAPER]` §5.2 |
| Frozen layers | lower layers frozen, higher fine-tuned | `[PAPER]` §4.6 |
| Split | **subject-independent** 70 / 15 / 15 | `[PAPER]` §5.1 |
| Model selection | on validation set; final on held-out test | `[PAPER]` §5.1 |
| λ_fair | grid search 0.01–1.0 | `[PAPER]` §5.2 |
| Seeds | **single run, fixed random seed** | `[PAPER]` §5.4 |
| LR schedule / warmup | not stated | `[UNRESOLVED]` |
| Hyperparameter search space | "empirical validation-based tuning" | `[PAPER]` §5.2 |

`[UNRESOLVED]` B11 — exactly **which** layers are frozen per encoder, and the
learning-rate mechanism (separate param groups vs. one LR) is not specified.

### 2.9 Metrics
`[PAPER]` §5.3:
- Classification: F1, accuracy, precision, recall.
- Regression: CCC (concordance correlation coefficient), RMSE.
- Fairness: **DPD** (Demographic Parity Difference) and **EOD** (Equal Opportunity
  Difference), computed across subgroups of sensitive attributes.

### 2.10 Reported results — **reference values, not ours**
`[PAPER]` Table 3, "single run with a fixed random seed":

| Dataset | CCC / F1 (%) | Accuracy (%) | Precision (%) | Recall (%) | RMSE |
|---|---|---|---|---|---|
| DAIC-WOZ | 85.10 / **91.40** | 93.00 | 92.10 | 90.70 | 5.56 |
| StudentSADD | 74.90 / **82.00** | 83.70 | 83.10 | 81.00 | 6.34 |
| Moodable | 72.60 / **80.30** | 82.50 | 82.40 | 78.30 | 6.38 |

Ablation (Table 6, CCC/F1):

| Variant | DAIC-WOZ | StudentSADD | Moodable |
|---|---|---|---|
| Full | 85.10 / 91.40 | 74.90 / 82.00 | 72.60 / 80.30 |
| w/o DGN | 77.35 / 84.45 | 66.70 / 76.00 | 66.00 / 75.15 |
| w/o MHAN | 65.70 / 76.00 | 64.60 / 74.00 | 64.55 / 73.85 |
| w/o Contextual Embedding | 79.55 / 87.75 | 70.85 / 80.00 | 68.15 / 75.35 |
| w/o Fairness Regularisation | 84.55 / 90.75 | 73.80 / 81.10 | 71.75 / 79.60 |

Modality contribution (Table 7):

| Modality | DAIC-WOZ | StudentSADD | Moodable |
|---|---|---|---|
| Visual | 14% | — | — |
| Audio | 50.40% | 36.8% | 38.9% |
| Textual | 35.6% | 63.20% | 61.10% |

Fairness, DAIC-WOZ, gender (Table 5):

| Model | EOD (M vs F) | DPD (M vs F) |
|---|---|---|
| Baseline (static intermediate) | 0.12 | 0.08 |
| Proposed w/o L_Fairness | 0.09 | 0.06 |
| Proposed with L_Fairness | **0.03** | **0.02** |

`[PAPER]` Qualitative XAI evaluation (§5.8): three mental-health experts (one
clinical psychologist, two counselling specialists), 5-point Likert on clarity,
correctness, clinical plausibility. Table 8 shows six sample excerpts with ratings
3–5.

`[INFERRED]` **These results warrant unusually strong scrutiny.** A macro-F1 of
91.4% on binary DAIC-WOZ is far above the 0.70–0.80 band typical of published
DAIC-WOZ binary work, the paper reports a **single seed**, and no per-class
breakdown, per-split participant counts, or variance is given. Our own reproduction
should be treated as an independent check, not as confirmation.

### 2.11 Stated limitations
`[PAPER]` Needs larger/diverse corpora; utterance/session-level only; modality
dropout named as **future work** (i.e. not implemented); fairness only on DAIC-WOZ;
expert evaluation is small-n with no inter-rater statistic reported.

### 2.12 Available code
`[PAPER]` **None.** Paper B provides no repository link. Every architectural detail
must come from the text, which is why B3/B4/B7/B8/B10 are blockers rather than
inconveniences.

---

## 3. Direct Paper A ↔ Paper B conflicts

| Aspect | Paper A | Paper B |
|---|---|---|
| Modality scope | Visual only (3D landmarks) | Text + audio + video |
| Visual input | 68×3 landmarks → pseudo-image | ResNet over 224×224 RGB frames |
| Temporal model | 2-layer LSTM, 64 units | MHAN, 2 layers, 8 heads |
| Fusion | none | DGN + MHAN |
| Fairness | not addressed | adversarial GRL regulariser |
| XAI | attention/gate weights, no module | dedicated XAI module + SHAP |
| Learning rate | 1e-4 | 1e-5 (encoders) / 1e-4 (fusion) |
| Batch size | 32 | 16 |
| Epochs | 50 | 20 |
| Eval unit | participant (DAIC-WOZ); **frame** (E-DAIC) | utterance → mean-pooled to session |
| Seeds | variability across folds | single fixed seed |
| Code | public GitHub link | none |

`[INFERRED]` They are **not competing implementations of one method**. Paper A is a
single-modality lightweight baseline; Paper B is a trimodal framework. The only
legitimate integration point is the master prompt's instruction to reuse Paper A's
CNN-LSTM as *a separate visual baseline*, not as Paper B's visual encoder.

---

## 4. Verification performed for this document

- PDFs parsed for identity: title, authors, page count, DOI — all confirmed (`pdfinfo`).
- Full text read end to end for both papers (1080 + 1597 lines extracted).
- Equations transcribed from `pdftotext -layout` linearisation.
- Every hyperparameter in this document is quoted with a section/table citation.

**Not verified:** figure interiors (architecture diagrams), any external code
repository, and any of the reported numbers (they are the papers' claims).

**No implementation exists yet for either paper.** For the state of the existing
prototype relative to these two papers, see `architecture_comparison.md` §3.
