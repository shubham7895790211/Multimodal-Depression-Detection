# BT0639 – Robust Multimodal Depression Detection (text + audio + visual)

Progress prototype. Based on:
- Khan et al., *Mathematics* 2026 – gated fusion (Dynamic Gating Network) + multi-head attention
- Jallaglag et al., *BioMedInformatics* 2026 – lightweight landmark-based visual branch, class-imbalance handling (class weights, focal loss, threshold tuning)

## Status

| Component | Status |
|---|---|
| Feature extraction from DAIC-WOZ (text / audio / visual) | written, **not yet run on real data** |
| Data loading, subject-level splits, train-only standardisation | written |
| Fusion model: per-modality encoders, gating, attention, classifier | written |
| Modality dropout + missing-modality handling | written |
| Training: weighted CE / focal loss, threshold tuning on dev set | written |
| Modality ablation (all 7 subsets) with multi-seed mean ± std | written |
| Normalized dynamic gate weights for available modalities | implemented |
| Expanded metrics (specificity, balanced accuracy, ROC-AUC, PR-AUC) | implemented |
| Best checkpoint saved per seed + validation threshold metadata | implemented |
| Experimental 3D-landmark pseudo-image CNN-LSTM branch | scaffolded, not integrated |
| Cross-dataset evaluation (DAIC-WOZ <-> E-DAIC) | **TODO** |
| Real DAIC-WOZ results | **TODO** |

Nothing has been executed yet (no experiments, no numbers). Next steps are below.

See [`RESEARCH_ALIGNMENT.md`](RESEARCH_ALIGNMENT.md) for the paper-to-code mapping and explicit limitations.\n\n## Design (CPU friendly)

1. `extract_features.py` runs once. It keeps only participant speech (not the interviewer's prompts) and builds K=16 segments per session:
   - text: DistilRoBERTa mean-pooled embeddings (768-d)
   - audio: COVAREP mean+std (148-d)
   - visual: CLNF 3D landmark mean+std (408-d)
2. `train.py` trains a small model on those cached features, so no GPU is needed.
3. Model (`model.py`): modality encoder (projection + BiGRU) -> gate weights per modality -> 1-layer attention over the 3 modality tokens -> classifier.
4. Robustness: during training each modality is dropped with probability `--mod_dropout`. A dropped modality is replaced by a learned "missing" token, its gate weight is set to 0 and attention ignores it.
5. Evaluation: after training, the model is tested with every subset of modalities (text, audio, visual, text+audio, ..., all three).

## Run

```bash
pip install -r requirements.txt

# 1) extract features once (DAIC-WOZ folder with <id>_P/ sessions and the label CSVs)
python -m src.extract_features --daic_dir /path/to/DAIC-WOZ --out_dir features

# 2) train + modality ablation, 5 seeds
python -m src.train --data daic --feature_dir features --mod_dropout 0.3 --seeds 0 1 2 3 4 --tag with_dropout
python -m src.train --data daic --feature_dir features --mod_dropout 0.0 --seeds 0 1 2 3 4 --tag no_dropout

# pipeline check without data
python -m src.train --data synthetic --epochs 15 --seeds 0 1
```

Comparing `with_dropout` against `no_dropout` on the missing-modality rows of `results/*_ablation.csv` is the main robustness result.

## Things to verify on the real data
- File and column names in DAIC-WOZ (transcript `speaker`/`start_time`/`stop_time`, COVAREP voiced flag in column 2, CLNF `timestamp`/`success`, label CSV column names).
- Some DAIC-WOZ sessions are known to have transcript timing problems or missing files; check the dataset notes and exclude them.
- The dev set is small (35 subjects), so threshold tuning is noisy. Report results over several seeds.

## Next steps
1. Run extraction on DAIC-WOZ and train unimodal baselines.
2. Run the full model, modality ablation and dropout comparison.
3. Add E-DAIC loader for cross-dataset evaluation.
4. Optional: swap in Wav2Vec 2.0 audio embeddings and the landmark CNN-LSTM visual branch from Jallaglag et al.
