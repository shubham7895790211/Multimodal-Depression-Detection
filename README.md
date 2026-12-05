# BT0639 – Robust Multimodal Depression Detection (text + audio + visual)

Progress prototype. Based on:
- Khan et al., *Mathematics* 2026 – gated fusion (Dynamic Gating Network) + multi-head attention
- Jallaglag et al., *BioMedInformatics* 2026 – lightweight landmark-based visual branch, class-imbalance handling (class weights, focal loss, threshold tuning)

## Status

| Component | Status |
|---|---|
| Feature extraction from DAIC-WOZ (text / audio / visual) | **complete** (188/189 sessions extracted; `440_P` absent) |
| Data loading, subject-level splits, train-only standardisation | **complete** |
| Fusion model: per-modality encoders, gating, attention, classifier | **complete** |
| Modality dropout + missing-modality handling | **complete** |
| Training: weighted CE / focal loss, threshold tuning on dev set | **complete** |
| Modality ablation (all 7 subsets) with multi-seed mean ± std | **complete** (5 seeds `0–4`) |
| Normalized dynamic gate weights for available modalities | **complete** |
| Expanded metrics (specificity, balanced accuracy, ROC-AUC, PR-AUC) | **complete** |
| Best checkpoint saved per seed + validation threshold metadata | **complete** |
| 3D-landmark pseudo-image CNN-LSTM branch (`src/train_paper_a.py`) | **complete** (`seed=42`, `batch_size=1` on DAIC-WOZ) |
| Local web UI + multimodal upload + screening chatbot (`src/app.py`) | **complete** |
| Real DAIC-WOZ results | **complete** (`results/summaries/`) |
| Cross-dataset evaluation (DAIC-WOZ <-> E-DAIC) | Future work (requires separate E-DAIC DUA) |

All 106 unit and real-data integration tests pass (`pytest`). Summary tables are archived in `results/summaries/` and detailed in [`PROGRESS_UPDATE.md`](PROGRESS_UPDATE.md).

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

## Completed Milestones & Optional Future Work
1. ✅ Extracted DAIC-WOZ features (`188/189` sessions) and verified `106` unit + integration tests.
2. ✅ Ran Paper B 5-seed modality ablation (`with_dropout` 0.3 vs `no_dropout` 0.0) and Paper A CNN-LSTM (`seed=42`, `batch_size=1`).
3. ✅ Built local web UI (`python -m src.app --port 8000`).
4. **Future Work (Optional):** Cross-dataset evaluation on E-DAIC (if acquired under a separate DUA) and modern audio embeddings (Wav2Vec 2.0 / eGeMAPS).
