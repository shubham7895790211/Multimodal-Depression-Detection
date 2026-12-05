# Research alignment and implementation status

Project: **BT0639 — Robust Multimodal Depression Detection**

This document maps the current code to the two supplied papers and summarizes the completed DAIC-WOZ validation.

## Paper A — Khan et al. (Mathematics, 2026): multimodal adaptive fusion

Relevant ideas from the paper:
- Separate feature encoders for text, audio, and video.
- Dynamic gating to vary modality contribution rather than fixed concatenation.
- Multi-head attention for interactions among modalities.
- Robustness to missing/noisy modalities.
- Fairness-aware training and explanations.

Implemented in the current code:
- Separate text/audio/visual sequence encoders (`src/model.py`).
- Dynamic gate with normalized weights over available modalities.
- Transformer encoder over modality tokens.
- Modality dropout during training and masked handling at inference.
- Gate weights exposed as an inspectable model-level explanation.
- Raw per-seed ablation results and multi-seed summary files.

Not implemented / not yet validated:
- Fairness regularization: demographic/group labels are not currently loaded, so a fairness claim would be unsupported.
- Cross-dataset generalization between DAIC-WOZ and E-DAIC.
- Attention-map extraction and human evaluation of explanations.

## Paper B — Jallaglag et al. (BioMedInformatics, 2026): landmark-based CNN-LSTM

Relevant ideas from the paper:
- Uniformly sample 16 frames per session.
- Represent 3D facial landmark sequences in a CNN-compatible pseudo-image form.
- Use a lightweight CNN for spatial patterns and an LSTM for temporal dynamics.
- Address class imbalance with class weights / focal loss and tune a decision threshold on validation data only.

Implemented:
- Config-driven `PaperACNNLSTM` (`src/landmark_cnn_lstm.py`) and training runner (`src/train_paper_a.py`) using `src/preprocessing/pseudo_images.py` and `configs/paper_a_daic.yaml`, evaluated on real DAIC-WOZ (`seed=42`, `batch_size=1`, `f1_macro=0.550`, `auc=0.578`).
- Main training pipeline (`src/train.py`) supports inverse-frequency class weights, optional focal loss, and validation-only macro-F1 threshold selection.
- Added specificity, balanced accuracy, ROC-AUC, PR-AUC and confusion-matrix counts to evaluation output.

Important distinction:
- The current main visual feature cache uses segment-level landmark summary features and a BiGRU encoder. The new CNN-LSTM branch is experimental and is not yet connected to the multimodal pipeline.
- The pseudo-image rasterizer is a transparent baseline implementation; it should not be described as an exact reproduction of the paper's implementation.

## Evaluation protocol

1. Split by participant using the provided DAIC-WOZ train/dev/test split files.
2. Fit normalization statistics on training data only.
3. Select the operating threshold on the development set only.
4. Keep test set evaluation separate from model selection.
5. Run multiple seeds and report mean ± standard deviation.
6. Compare all seven non-empty modality subsets and compare modality-dropout vs no-dropout settings.
7. Do not report synthetic smoke-test metrics as evidence of depression-detection performance.

## Current status

Real DAIC-WOZ experiments are complete (`188 / 189` sessions; participant `440` absent from the local archive):
- **Paper B (`RobustFusion`):** 5-seed modality ablation (`with_dropout` 0.3 vs `no_dropout` 0.0) saved in `results/summaries/`.
- **Paper A (`PaperACNNLSTM`):** Visual-only pseudo-image CNN-LSTM evaluated on DAIC-WOZ (`seed=42`, `batch_size=1`) in `results/summaries/paper_a_daic_woz.csv`.
- **Verification:** `106` unit and real-data integration tests pass (`pytest`). This remains a research codebase, not a validated clinical screening or diagnostic system.
