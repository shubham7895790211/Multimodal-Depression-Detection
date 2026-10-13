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
- All Python modules pass syntax compilation.
- A short synthetic-data smoke test completed on CPU to check the training/evaluation pipeline and artifact writing.
- Synthetic smoke-test metrics are not research results and must not be reported as model performance.

## Next research steps
- Validate parsing and alignment against the actual DAIC-WOZ file variants.
- Run feature extraction on real data and inspect missing/corrupt sessions.
- Compare no-dropout and modality-dropout settings over multiple seeds.
- Integrate and evaluate the landmark CNN-LSTM branch against the current visual feature encoder.
- Add subgroup fairness evaluation only after trustworthy demographic/group metadata is available.
- Consider E-DAIC cross-dataset evaluation after the single-dataset pipeline is verified.

**Scope note:** This is evidence of engineering and research progress, not a validated clinical tool or a completed experimental study.
