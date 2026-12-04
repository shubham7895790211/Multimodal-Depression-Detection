# Research progress update (for supervisor review)

## Work completed in this iteration
1. Refined the multimodal fusion gate to produce normalized, availability-aware modality weights. Missing modalities receive zero weight and available modality weights sum to one.
2. Added input validation to prevent invalid all-missing modality batches.
3. Expanded evaluation beyond macro-F1 to include precision, recall, specificity, balanced accuracy, ROC-AUC, PR-AUC, and confusion-matrix counts.
4. Added raw per-seed ablation exports alongside aggregated mean/std summaries.
5. Added best-checkpoint persistence per seed, including the development-set decision threshold and model metadata.
6. Added a separate experimental CNN-LSTM branch for 3D facial landmark pseudo-images, following the high-level design of the supplied BioMedInformatics paper.
7. Added a research-to-code mapping document with clear boundaries between implemented work, experimental scaffolding, and remaining validation.

## Validation performed
- Full `pytest` suite passes on real DAIC-WOZ integration + unit tests: **103 passed** (`tests/ -q`).
- Stage 1 feature extraction completed on **188 / 189** official DAIC-WOZ sessions (`train`: 107, `dev`: 34, `test`: 47; participant `440` absent from the local archive and skipped cleanly).

## Real DAIC-WOZ Results (Participant Granularity, Test Split n=47)
### Paper B (`RobustFusion`, 5 seeds `0–4`, mean ± std)
| Subset | `with_dropout` (`0.3`) F1 | `no_dropout` (`0.0`) F1 | `with_dropout` AUC | `no_dropout` AUC |
| :--- | :---: | :---: | :---: | :---: |
| `audio` | 0.425 ± 0.025 | 0.426 ± 0.133 | 0.479 ± 0.020 | 0.453 ± 0.020 |
| `visual` | 0.498 ± 0.037 | 0.482 ± 0.066 | 0.544 ± 0.051 | 0.560 ± 0.045 |
| `text` | 0.582 ± 0.134 | 0.593 ± 0.039 | 0.681 ± 0.108 | 0.728 ± 0.047 |
| `audio+visual` | 0.500 ± 0.049 | 0.491 ± 0.040 | 0.503 ± 0.056 | 0.528 ± 0.043 |
| `text+audio` | 0.582 ± 0.071 | 0.562 ± 0.077 | 0.641 ± 0.084 | 0.667 ± 0.061 |
| `text+visual` | 0.546 ± 0.137 | 0.582 ± 0.034 | 0.660 ± 0.145 | 0.684 ± 0.075 |
| `text+audio+visual` | 0.555 ± 0.078 | 0.553 ± 0.035 | 0.636 ± 0.118 | 0.660 ± 0.066 |

### Paper A (`PaperACNNLSTM` on 3D landmark pseudo-images, `seed=42`, `batch_size=1`)
- `f1_macro`: **0.550**, `precision`: **0.364**, `recall`: **0.571**, `specificity`: **0.576**, `balanced_accuracy`: **0.574**, `auc`: **0.578**, `pr_auc`: **0.393** (early stop at epoch 11, dev macro-F1 = 0.514, threshold = 0.26).
- Aggregate summary CSVs archived in `results/summaries/`.

## Next research steps
- Optionally run multi-seed Paper A (`--seeds 0 1 2 3 4 --batch_size 1`) if `mean ± std` is required for the visual-only CNN-LSTM baseline.
- Add subgroup fairness evaluation only after trustworthy demographic/group metadata is available.
- Consider E-DAIC cross-dataset evaluation after the single-dataset pipeline is verified.

**Scope note:** This is evidence of engineering and research progress, not a validated clinical tool or a completed experimental study.
