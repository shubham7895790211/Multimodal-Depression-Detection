# Unresolved Details and Contradictions Register (Phase 1, Deliverable 3)

Every item below is something the papers **do not settle**. None of these are
implementation bugs — they are gaps in the source material.

Each entry gives: what the papers say, why it blocks us, the options, and a
recommended default. **Recommendations are proposals, not decisions.** Nothing is
implemented until you choose.

Priority: **P1** = blocks the phase it sits in; **P2** = blocks a later phase;
**P3** = cosmetic / reporting only.

---

> ## ⚠️ STATUS UPDATE (2026-10-13) — read this first
>
> **A1, A2, A3, A4, A6 and A8 are now RESOLVED.** I cloned and read Paper A's
> published repository (`JALLAGLAG/lightweight-depression-detection-3d-landmarks`,
> commit `1394ed2`) and the code answers them directly. Full detail, including the
> paper-vs-code mismatch table, is in
> **[`paperA_reference_code_findings.md`](paperA_reference_code_findings.md)**.
>
> The entries below are left **as originally written** so the audit trail is
> intact. Where an entry has been superseded, it is marked `SUPERSEDED` inline.
>
> The resolution in one line each:
> - **A1** → `cv2.resize(matrix, (224,224), INTER_LINEAR)` on the raw TSV matrix.
>   Not "68×3", not "uniformly sampled" — **first 16 frames**, **zero-padded**.
> - **A2** → `AdaptiveAvgPool2d((1,1))` after conv3. Conv channels 32/64/128;
>   max-pool after conv1 and conv2 **only**.
> - **A3** → **unidirectional, 1 layer, 128 hidden.** Paper text wrong both ways.
> - **A4** → `BCEWithLogits(pos_weight=N/N_pos) + FocalLoss(gamma=2)` — summed;
>   the focal term is **unweighted**.
> - **A6** → **there is no test split.** Table 1's "test set" is the validation set.
> - **A8** → **OpenFace only.** "VGG16" appears nowhere in the repository.
>
> **New items arising from the code audit: A10, A11, A12, A13** — see the
> findings document, §5. **A10 and A11 need your decision.**
>
> **Headline caveat:** the reference repository is **not runnable as published**
> (no entry points in any of its 14 files; its two preprocessing scripts are
> mutually type-incompatible). Our Paper A work is a **re-implementation**, and
> must be reported as such.

---

## Paper A

### A1 — The pseudo-image interpolation is undefined — **P1** — `SUPERSEDED`
**Says:** "Each landmark matrix is interpolated to the fixed resolution of
224 × 224" (§3.1.2), from a stated `68 × 3` matrix.
**Problem:** Interpolating a 68-row × 3-column matrix to 224 × 224 has no unique
meaning. Which axis maps to which? Is it 2-D bilinear over the 68×3 grid, a
zero-padded scatter, or row-wise resampling then replication? The paper's claim
that this yields a "224 × 224 × 3" image via "replicating three times" is itself
confusing, because a 68×3 matrix has exactly 3 columns that could be the 3 channels.

**Options:**
1. **Scatter/plot baseline** — place the 68 landmarks at their normalised (x, y)
   pixel positions; x, y, z become three channels. *(What the current scaffold does.)*
2. **2-D bilinear resample** of the 68×3 matrix to 224×224, then map to 3 channels.
3. **Fetch the authors' code** and read the actual implementation.

**Recommended:** option 3 first — the repo is public and would resolve A1, A2 and A3
in one step. Fall back to option 1, documented as a labelled deviation. Option 2 is
defensible but arbitrary.

### A2 — "Flattened into 128-d" is dimensionally impossible — **P1** — `SUPERSEDED`
**Says:** three conv layers, **each** followed by a max-pooling layer (§3.1.2), input
224×224, final output "flattened into a 128-dimensional feature vector".
**Problem:** 224 → 112 → 56 → 28. Flatten gives `784 × C` features; `784·C = 128`
has no integer solution. The stated architecture cannot produce the stated output.

**Options:**
1. Global average pooling → `Linear(C, 128)` (what the scaffold does).
2. Drop the final max-pool and/or add an explicit dense projection.
3. Read the authors' code.

**Recommended:** same as A1 — resolve from code; otherwise option 1 as a documented,
clearly-labelled substitution. **Do not describe any of these as "the paper's
architecture."**

### A3 — Unidirectional or bidirectional LSTM? — **P1** — `SUPERSEDED`
**Says:** §3.1.2 defines a stacked `LSTMCell` with `h_T` as the carrier
(⇒ unidirectional). §4.2.3 says "we utilize a bidirectional LSTM".
**Conflict:** direct and unreconciled.

**Options:** (1) unidirectional (Methods section), (2) bidirectional (§4.2.3),
(3) both, as an ablation.
**Recommended:** treat as an **ablation axis** — it is cheap and turns an ambiguity
into a result. Default reporting config: unidirectional, since Methods usually
outrank Results prose.

### A4 — What loss was used in the headline run? — **P2** — `SUPERSEDED`
**Says:** class weighting **and** focal loss are both described (§3.1.3); Table 3
labels the best model "CNN-LSTM + class weighting + focal loss"; §4.1.2 describes
both. But whether the 0.74 figure used weighted CE, focal loss, or their sum is
**never stated**, and no ablation separates them.
**Recommended:** run weighted CE, focal (γ=2), and weighted focal separately; report
all three. This is exactly master-prompt Experiment 1 and costs little.

### A5 — BatchNorm placement — **P3** — `SUPERSEDED`
Says only "batch normalization as specified". Order relative to ReLU and pooling
unspecified. **Recommended:** conv → BN → ReLU → pool (most common for the stated
equation order). Document as an assumption.

### A6 — Validation/test conflation in the DAIC-WOZ result — **P3 (reporting)** — `SUPERSEDED`
**Says:** Table 1 is captioned "test set" (support 33); §4.1 says the 0.74 F1 was
reached "on the DAIC-WOZ validation set". Both refer to 0.74.
**Impact:** we cannot tell which split produced the headline number. **Recommended:**
report both dev and test for our runs, and note the paper is ambiguous.

### A7 — Tool mismatch for DAIC-WOZ landmarks — **P3** — `SUPERSEDED`
**Says:** feature source is `*_CLNF_features3D.txt` (§3.1.1) but §5 calls them "3D
facial landmarks derived from OpenFace". CLNF is OpenFace's landmark model, so these
are probably reconcilable. **Recommended:** use `*_CLNF_features3D.txt`, note the
paper's loose phrasing.

### A8 — E-DAIC: VGG16 appears from nowhere — **P2** — `SUPERSEDED`
**Says:** §3.1.1 and §3.2 describe E-DAIC as OpenFace features only. §4.2 then says
each frame was encoded with "a pretrained **VGG16** network" for "high-level
semantic features", alongside OpenFace descriptors. VGG16 is absent from Methods.
**Impact:** these are incompatible pipelines — one uses raw pixels, the other does
not — and the paper's own privacy/lightweight framing argues against VGG16.
**Recommended:** implement the **OpenFace-only** path (consistent with Methods and
with §4.2.3's AU/pose/gaze description), and document the VGG16 sentence as an
unreconciled contradiction.

### A9 — E-DAIC is evaluated at frame level — **P1 (reporting)**
**Says:** Table 4 support is 102,150 (79,081 / 23,069) — frames, not participants —
and the caption says "frame-level classification". DAIC-WOZ, by contrast, has
support 33 (participants).
**Impact:** the two headline numbers (0.74, 0.762) are computed on **different
units**. Presenting them side by side as comparable would be misleading.
**Recommended:** make evaluation granularity an explicit column in every results
table; do not compare across granularities. If we evaluate E-DAIC at participant
level for comparability, label it clearly as a deviation from the paper.

---

## Paper B

### B1 — StudentSADD label instrument contradicts itself — **P1**
**Says:** §3.1 "self-reported depression and suicidal ideation scores using
**PHQ-9**"; Table 2 "labeled using **DASS-21**".
**Impact:** PHQ-9 and DASS-21 are different instruments with different ranges and
cut-offs. The master prompt explicitly forbids silently treating them as equivalent.
**Recommended:** determine the true instrument from the StudentSADD dataset
documentation **before** any StudentSADD work begins. Until then, treat StudentSADD
labels as unverified.

### B2 — Moodable is multi-label but reported as binary — **P2**
**Says:** §3.1 "multi-label mood annotations"; Table 4 reports a single binary
F1 of 80.30. The reduction is never described.
**Recommended:** do not reproduce Moodable results until the reduction rule is
established; document as unresolved.

### B3 — Encoder output: sequence or pooled vector? — **P1**
**Says:** Eqs. (1)–(3) give sequences `E_m ∈ R^{L_m × d_m}`; §5.2 gives
`d_V = 512` "after temporal pooling". ResNet variant, temporal-layer type, and
Wav2Vec 2.0 / RoBERTa sizes are all unstated (`d_A = d_T = 768` implies *base*).
**Recommended:** base-sized encoders (RoBERTa-base, Wav2Vec2-base, ResNet-18 or
ResNet-50 from torchvision), keep sequence outputs through fusion, document each
choice. Flag that ResNet variant is a free parameter absent from the paper.

### B4 — Fusion operates on vectors in Eq. (4), sequences in Eqs. (1)–(3) — **P1**
**Says:** `E_Concat = [E_V; E_A; E_T] ∈ R^{d_V+d_A+d_T}` (Eq. 4) — vector
concatenation — while Eqs. (1)–(3) are per-timestep sequences and Eq. (14) returns
a single `d_final_fused` vector.
**Impact:** this decides the entire fusion core. Sequence-wise fusion with an
alignment mechanism (à la Multimodal Transformer) is a very different model from
pool-then-concatenate.
**Recommended:** implement **pool-then-concatenate** (matches Eq. 4 and Eq. 14
literally, and is the simpler reading), and record the alternative as a documented
open question. This is the single largest fidelity risk in Paper B.

### B5 — DGN sigmoid weights are unnormalised — **P1**
**Says:** Eq. (7) applies `Sigmoid` elementwise to a per-modality score, so weights
are independent and need not sum to 1. §4.3.4 and §5.7 discuss *relative*
contribution (14% / 50.4% / 35.6%), which implies normalisation.
**Impact:** a normalised gate (our repo's approach) and independent sigmoids produce
different gradients and different "modality weight" visualisations.
**Recommended:** implement **Eq. (7) literally — independent sigmoids** — since it is
the equation. Report modality contributions after normalising *for display only*,
and say so explicitly, to avoid claiming a property the model does not enforce.

### B6 — "Decision Guidance Network" vs "Dynamic Gating Network" — **P3**
§4.3.4 expands DGN differently from everywhere else. **Recommended:** treat as a
typo; use "Dynamic Gating Network".

### B7 — The "separate fairness validation set" does not exist — **P1**
**Says:** λ_fair is grid-searched "on a separate fairness validation set" (§5.2).
§5.1 defines only a 70/15/15 subject-level split.
**Recommended:** use the 15% validation split for λ_fair selection. **Document it**,
because the paper implies a distinct set we cannot construct from the description.

### B8 — Adversarial discriminator `D` is unspecified — **P2**
Depth, width, and whether it is multi-head or one-vs-rest per attribute are all
unstated. **Recommended:** small MLP (2 layers, hidden 128) matching the DGN's own
scale, with a GRL, documented as our design choice.

### B9 — Which sensitive attributes were trained on? — **P1**
§4.4 lists gender, age group, accent. §5.5 reports gender only. Whether age/accent
were used in training or only considered is unstated.
**Recommended:** train on what the dataset actually provides and document per
attribute; DAIC-WOZ provides gender and age. **Never invent demographic values** —
if an attribute is absent, it is absent.

### B10 — "Attention mapped back to unimodal inputs" has no defined mapping — **P1**
**Says:** §4.5 claims attention scores are mapped back to the originating unimodal
representations to surface influential frames / acoustic segments / tokens.
**Problem:** after concatenation and pooling, no defined inverse mapping exists from
fused-space attention to input tokens. As written this is not implementable
faithfully.
**Options:** (1) token-level cross-attention so the mapping is real (changes the
architecture); (2) modality-level attention only, and present token attribution via
**SHAP** alone, which *does* have a defined attribution path; (3) present attention
as a coarse salience signal with an explicit caveat.
**Recommended:** option 2 or 3. Either way, **attention weights must never be
described as causal clinical evidence** — the master prompt requires this
distinction and the papers do not always respect it.

### B11 — Frozen layers and LR mechanism unstated — **P2**
"Lower layers frozen, higher fine-tuned" with no boundary; LR of 1e-5 vs 1e-4 with
no param-group scheme. **Recommended:** freeze to the last transformer block for
RoBERTa/Wav2Vec2 and the last residual stage for ResNet; two AdamW param groups;
document.

### B12 — λ_fair values are reported nowhere — **P3**
Grid range 0.01–1.0 stated; the selected value is not. We cannot match it, only
re-search it. **Recommended:** report our own search trace.

### B13 — No code released for Paper B — **P1 (structural)**
There is no repository to consult. B3/B4/B7/B8/B10 therefore cannot be resolved by
inspection and must be decided by us and documented as deviations.

---

## Cross-cutting issues

### X1 — Results tables are not comparable across the two papers — **P1 (reporting)**
Different splits, different granularity, different reporting units, different seeds.
Any table placing 0.74 / 0.762 / 0.914 side by side must carry split, granularity,
and seed columns or it is misleading.

### X2 — Neither paper reports variance for Paper B — **P1 (reporting)**
Paper B is a single fixed seed. Reproducing it with a single seed would produce a
number we cannot distinguish from noise. **Recommended:** run ≥5 seeds and report
mean ± SD, explicitly noting the paper does not.

### X3 — Paper B's 91.4% DAIC-WOZ F1 is an outlier — **P2 (interpretation)**
Published DAIC-WOZ binary results cluster around 0.70–0.80. A single-seed 0.914 with
no per-class breakdown warrants scepticism, not emulation. **Recommended:** treat our
reproduction as an independent check; if we land materially lower, report it plainly
and investigate rather than tune toward the paper's number. **Do not select
hyperparameters to hit a target number.**

### X4 — Dataset access is unresolved — **P1 (blocking)**
None of DAIC-WOZ, E-DAIC, StudentSADD, or Moodable is present on this machine.
DAIC-WOZ and E-DAIC require a data use agreement. See `dependency_and_compute_audit.md` §4.

---

## Summary of decisions needed before Phase 3/4

| ID | Decision | Priority |
|---|---|---|
| A1, A2, A3 | Fetch authors' code for Paper A, or accept documented substitutions | **P1** |
| A8, A9 | E-DAIC pipeline choice and evaluation granularity | **P1** |
| B1 | Establish the true StudentSADD label instrument | **P1** |
| B3, B4 | Encoder pooling level and fusion-level notation | **P1** |
| B5 | Literal independent sigmoids vs normalised gate | **P1** |
| B7, B9 | λ_fair selection set; which sensitive attributes | **P1** |
| B10 | XAI: SHAP-only token attribution vs real cross-attention | **P1** |
| B13 | Accept that Paper B details are decided by us, documented as deviations | **P1** |
| X4 | Dataset acquisition route | **P1** |
