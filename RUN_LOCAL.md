# Local Execution Guide — Robust Multimodal Depression Detection

This document provides complete, step-by-step instructions to set up, test, and run the **BT0639 Multimodal Depression Detection** project on your local machine.

---

## 1. System Requirements & Hardware Context

- **Operating System:** Windows 10/11, Linux, or macOS.
- **Python Version:** Python **3.10**, **3.11**, or **3.12** (Python 3.12.10 verified in `.venv`).
- **RAM:** Minimum 8 GB recommended (4 GB minimum for synthetic smoke tests).
- **GPU:** **Optional / Not required.** The pipeline is deliberately designed to be **CPU-friendly**:
  - Raw session data is pre-processed into lightweight 16-segment statistical feature caches (`.npz`).
  - Training runs quickly on multi-core CPUs without requiring CUDA or an NVIDIA GPU.

---

## 2. Environment Setup

### Step 2.1: Open Terminal in the Project Directory

Ensure your working directory is the project root:
```powershell
cd c:\Users\ASUS\Desktop\depression_mm
```

### Step 2.2: Activate or Create the Python Virtual Environment

A virtual environment (`.venv`) is already present in this project. 

#### On Windows (PowerShell):
```powershell
# If script execution is restricted, run:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

# Activate the existing virtual environment:
.\.venv\Scripts\Activate.ps1
```

#### On Windows (Command Prompt):
```cmd
.\.venv\Scripts\activate.bat
```

#### On Linux / macOS (or Git Bash):
```bash
source .venv/bin/activate
```

*(Note: If you ever need to create a fresh virtual environment from scratch, run `python -m venv .venv` and re-activate).*

### Step 2.3: Install Dependencies

Verify and install the required packages:
```powershell
pip install -r requirements.txt
```

*(For an exact bit-for-bit pin of all tested package versions, inspect [`requirements-lock.txt`](requirements-lock.txt)).*

---

## 3. Fast Verification & Smoke Testing (No Dataset Needed)

You do **not** need the raw clinical datasets to verify that the environment, models, and evaluation pipelines work.

### Step 3.1: Run the Unit & Integration Test Suite

Run `pytest` to execute all 103 unit and regression tests (tests requiring the real raw datasets will automatically skip cleanly):
```powershell
pytest
```
**Expected outcome:** `95 passed, 8 skipped` in ~35 seconds.

### Step 3.2: Run the Synthetic Data End-to-End Pipeline

Test the full training loop, gating network, multi-head attention, modality dropout, validation threshold calibration, and 7-subset modality ablation using synthetic data:

```powershell
python -m src.train --data synthetic --epochs 15 --seeds 0 1 --tag smoke_test
```

**What this verifies:**
1. Random synthetic multimodal sequences (`text=768-d`, `audio=148-d`, `visual=408-d`) are synthesized with train/dev/test splits.
2. Train-split-only standardisation is applied (guaranteeing zero data leakage).
3. The `RobustFusion` model (`src/model.py`) trains on CPU using AdamW with gradient clipping and inverse-frequency class weights.
4. Optimal classification thresholds are selected on the `dev` set only.
5. All 7 modality subsets (`audio`, `visual`, `text`, `audio+visual`, `text+audio`, `text+visual`, `text+audio+visual`) are evaluated on the test set across 2 seeds.
6. Results and model checkpoints are saved:
   - `results/smoke_test_ablation.csv` (aggregated mean ± std)
   - `results/smoke_test_ablation_raw.csv` (per-seed metrics)
   - `results/checkpoints/smoke_test_seed0.pt` (checkpoint with optimal threshold metadata)

---

## 4. Working with Real Datasets (DAIC-WOZ)

> **Important:** Datasets like DAIC-WOZ and E-DAIC are distributed under Data Use Agreements (DUA) from USC ICT and are strictly git-ignored. Never commit raw participant files.

### Step 4.1: Dataset Directory Layout

Place the DAIC-WOZ release in `data/raw/daic_woz/`. The loader expects:

```text
data/raw/daic_woz/
  train_split_Depression_AVEC2017.csv
  dev_split_Depression_AVEC2017.csv
  full_test_split.csv
  300_P/
    300_TRANSCRIPT.csv
    300_COVAREP.csv
    300_CLNF_features3D.txt
  301_P/
    ...
```

*Note: Raw video files (`.mp4`) are NOT needed and should NOT be placed here — the visual branch operates directly on the 3D landmark features (`_CLNF_features3D.txt`).*

### Step 4.2: Pre-flight Dataset Integrity Check

Before running any expensive feature extraction or training, validate the dataset structure:
```powershell
python scripts/check_dataset.py daic_woz data/raw/daic_woz
```

This verifies:
- Participant IDs and split integrity (no subject overlap across train/dev/test).
- Presence of required modalities per participant.
- Score ranges (PHQ-8 between 0 and 24).
- Formatting of transcripts, COVAREP audio frames, and 3D landmark coordinates.

---

## 5. End-to-End Workflow with Real Data

### Stage 1: Feature Extraction (Run Once)

Extract segments and cache them to disk:
```powershell
python -m src.extract_features --daic_dir data/raw/daic_woz --out_dir data/processed/daic_features --K 16
```

**Options:**
- `--K 16`: Number of temporal segments per interview (default: 16).
- `--text_model distilroberta-base`: Pre-trained transformer for utterance embeddings (default: `distilroberta-base`, lightweight and fast on CPU).
- `--no_text`: Skip text feature extraction if you only want to process audio and visual modalities first.

**Outputs:**
- `data/processed/daic_features/<pid>.npz`: Cached arrays for `text` (16, 768), `audio` (16, 148), and `visual` (16, 408).
- `data/processed/daic_features/labels.csv`: Participant metadata (`pid`, `split`, `label`, `score`).

### Stage 2: Train the Fusion Model & Run Modality Ablation

Run multi-seed training across the 7 modality subsets:

#### 1. Robust Model (with Modality Dropout = 0.3):
```powershell
python -m src.train --data daic --feature_dir data/processed/daic_features --mod_dropout 0.3 --seeds 0 1 2 3 4 --tag with_dropout
```

#### 2. Baseline Model (without Modality Dropout = 0.0):
```powershell
python -m src.train --data daic --feature_dir data/processed/daic_features --mod_dropout 0.0 --seeds 0 1 2 3 4 --tag no_dropout
```

#### Key Hyperparameter Flags:
- `--epochs 30`: Training epochs (early convergence observed around 15–25 epochs).
- `--batch 16`: Batch size.
- `--lr 0.0003`: Learning rate for AdamW.
- `--d 128`: Hidden representation dimension.
- `--focal_gamma 2.0`: Focal loss parameter (`0.0` uses class-weighted cross-entropy; `2.0` enables focal loss).
- `--seeds 0 1 2 3 4`: Random seeds for statistical reliability (mean ± std).

### Stage 3: Evaluating Robustness Under Missing Modalities

Compare the generated CSV files:
- `results/with_dropout_ablation.csv`
- `results/no_dropout_ablation.csv`

The critical research finding is measured by the performance gap on unimodal and bimodal subsets (e.g. `text`, `audio`, `text+audio`) when trained with modality dropout versus without.

---

## 6. Experimental Visual Branch (Paper A CNN-LSTM)

For evaluating 3D facial landmark pseudo-images via CNN-LSTM:
- Landmark parsing and pseudo-image interpolation logic: [`src/preprocessing/pseudo_images.py`](src/preprocessing/pseudo_images.py)
- Model architecture: [`src/landmark_cnn_lstm.py`](src/landmark_cnn_lstm.py)
- Configuration file: [`configs/paper_a_daic.yaml`](configs/paper_a_daic.yaml)

Test landmark pseudo-image generation:
```powershell
pytest tests/test_pseudo_images.py tests/test_landmarks.py
```

---

## 7. Performance & Troubleshooting Tips

### 1. CPU Thread Allocation
If running on a dual-core or quad-core processor and system responsiveness slows down, limit PyTorch threads in PowerShell before launching:
```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
```

### 2. PowerShell Script Execution Error
If activating `.venv` gives `File ... cannot be loaded because running scripts is disabled on this system`, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

### 3. Out of Memory (OOM) on Transformers
If extracting text embeddings causes memory pressure on 8 GB systems, ensure batch size in `src/extract_features.py` is kept at default (32 utterances), or run extraction with `--no_text` first.

### 4. Missing DAIC-WOZ Files Warning
DAIC-WOZ has several known incomplete interviews (e.g., corrupted transcripts or missing tracker files). The loader automatically skips incomplete sessions and writes clean `labels.csv` containing only verified participants.
