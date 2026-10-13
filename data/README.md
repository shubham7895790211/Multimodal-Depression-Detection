# Datasets

**Nothing in this directory is committed to git.** Every dataset this project uses
is distributed under a data-use agreement (DAIC-WOZ / E-DAIC via USC ICT, StudentSADD
and Moodable via their respective authors). The `.gitignore` excludes `data/*` on
purpose, and also excludes the giveaway filename patterns at the repository root in
case a file is dropped there by mistake.

## Where to put things

```
data/
  raw/
    daic_woz/        <- DAIC-WOZ 2017 release
    edaic/           <- E-DAIC 2019 release
    studentsadd/     <- (not obtained yet)
    moodable/        <- (not obtained yet)
  processed/         <- cached features written by src/extract_features.py
```

## What the DAIC-WOZ loader expects

Put the release directly in `data/raw/daic_woz/` so that it looks like this:

```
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

* The three session files are the minimum. The loader records `_FORMANT.csv`,
  `_CLNF_features.txt` and `_AUDIO.wav` if present but does not require them.
* **The full video files are not needed** and must not be copied here — they do not
  fit in the free space on this machine and nothing in Paper A's or Paper B's
  pipeline reads pixels. Our visual branch operates on the CLNF/OpenFace features.
* A flattened layout (all `<pid>_*` files directly under `daic_woz/`) is also
  supported and auto-detected, but the nested one above is preferred.
* The `*_P/` directories must keep the uppercase `_P` suffix.

## Location-independent runs

Configs resolve paths relative to the repository root, not the current working
directory, so scripts behave the same however they are launched:

```
configs/base.yaml -> paths.data_raw: data/raw
configs/paper_a_daic.yaml -> dataset_root: data/raw/daic_woz
```

## Verifying a dataset before trusting it

```
python scripts/check_dataset.py daic_woz data/raw/daic_woz
```

It prints per-split counts and every validation issue it finds, and exits non-zero
if anything worse than a warning was reported. Or, from Python:

```python
from src.datasets import build_loader
loader = build_loader("daic_woz", "data/raw/daic_woz")
print(loader.summary())
print(loader.validate())
```

`summary()` prints per-split counts and warns about unlabelled sessions.
`validate()` lists every missing file, out-of-range score and malformed row without
skipping any of them silently.
