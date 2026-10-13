# Data Formats and Loader Contracts

Everything a loader guarantees, and everything each dataset must look like. Written
down because the reference implementation for Paper A did not run end-to-end for
exactly this reason: `extract_landmarks.py` produced a 2-D array that
`build_pseudo_images.py` rejected with `ValueError("Expected 3D array")`, and nothing
in that repository defined the contract between them.

---

## 1. DAIC-WOZ

### 1.1 Tree

```
<root>/
  train_split_Depression_AVEC2017.csv
  dev_split_Depression_AVEC2017.csv
  full_test_split.csv
  <pid>_P/<pid>_TRANSCRIPT.csv
  <pid>_P/<pid>_COVAREP.csv
  <pid>_P/<pid>_CLNF_features3D.txt
  <pid>_P/<pid>_FORMANT.csv          (optional)
  <pid>_P/<pid>_CLNF_features.txt    (optional, 2-D — NOT usable as 3-D)
  <pid>_P/<pid>_AUDIO.wav            (optional, not read by our pipeline)
```

A flattened layout (all `<pid>_*` directly under `<root>`) is auto-detected and
supported. `detect_layout()` returns `"nested"`, `"flat"` or `"unknown"`, and a
`"unknown"` result is reported as a validation warning because the file paths that
follow would be guesses.

### 1.2 Split CSVs

Required columns (matched case-insensitively, by substring):

| substring | role |
|---|---|
| `participant` | participant id |
| `binary` | the 0/1 target, used **verbatim** |
| `score` | PHQ-8 total, validated against the 0–24 range |

The binary label is taken as given. It is **not** re-derived from the score —
re-thresholding would silently redefine the target and break comparability with
published work. Scores outside 0–24 raise, because that is the PHQ-8 range (PHQ-9
goes to 27; a 25 in this column means the wrong file was supplied).

A missing split file is fatal, and so is a partial split set: training on train+dev
while believing a test set exists is how leakage happens.

### 1.3 TRANSCRIPT.csv

Tab-separated, with columns `start_time`, `stop_time`, `speaker`, `value`. Times are
in **seconds**. Only rows with `speaker == "participant"` (case-insensitive) are used,
matching the existing `src/extract_features.py`.

A transcript with **no participant utterances raises**. The baseline implementation
in `src/extract_features.py` returns an empty frame there, which becomes an all-zero
feature block downstream — indistinguishable from real data once it is cached in a
`.npz`. Failing loudly keeps the bug visible.

`segment_spans()` additionally rejects spans with `stop < start`.

### 1.4 COVAREP.csv

Headerless numeric matrix at **100 Hz**, 74 columns. Column index 1 is the
voiced/unvoiced flag and is compared against `1`.

### 1.5 CLNF_features3D.txt — the contract this project defines

Whitespace-separated, with a header row and a leading metadata block

| column | meaning |
|---|---|
| `frame` | frame index |
| `timestamp` | seconds |
| `confidence` | tracker confidence |
| `success` | 1 if the tracker locked on, else 0 |
| `x0..x67`, `y0..y67`, `z0..z67` | 204 landmark coordinates |

**Guaranteed output of `load_clnf_landmarks`:** `float32` array of shape
`(T, 68, 3)`, one `(x, y, z)` per landmark, landmark-index order, with
`success != 1` frames dropped (`require_success=True` by default).

Rejected with a clear message rather than silently mishandled:

* a 2-D (`x`, `y` only) file → `"missing landmark axis columns"` — this is the exact
  file that breaks Paper A's released pipeline;
* a landmark count other than 68 → `"expected 68 landmarks per axis"`;
* a missing `success` column when filtering is requested.

`NaN`/`inf` are replaced with 0 after a warning-free `nan_to_num`.

---

## 2. E-DAIC

**Not** DAIC-WOZ with different filenames. Four differences that change the code:

1. **Visual representation is OpenFace 2.1.0 pose/gaze/AUs, not CLNF 3-D landmarks.**
   Different feature space, different dimensionality. Declared as
   `EDAICLoader.visual_feature_space = "openface_2.1.0_pose_gaze_au"` versus
   `DAICWOZLoader.visual_feature_space = "clnf_3d_68"`, so
   `assert_visual_compatible()` refuses to let one encoder serve both.
2. **Different label file.** Names are UNVERIFIED until we hold the data; the loader
   tries `train_split.csv`, `dev_split.csv`, `test_split.csv` and the
   `*_AVEC2017.csv` variants, and raises if it cannot identify all of them.
3. **Different participant set and split boundaries.**
4. **Different evaluation granularity** — frame-level in Paper A, with a support of
   ~102,150 versus 33 participants for DAIC-WOZ.

Pass `split_files={...}` explicitly as soon as the real filenames are known, and the
loader stops discovering entirely.

---

## 3. StudentSADD

The label instrument is **contradictory in Paper B** — PHQ-9 in the body text,
DASS-21 in Table 2. The loader therefore has **no default label space**:

```python
StudentSADDLoader(root, label_space="phq9_studentsadd")   # or "dass21_depression"
```

Any other value raises. The chosen space is recorded on every `Session` and printed
by `validate()`, so a StudentSADD number can never be reported without its target
definition attached.

Expected label CSV: any `*.csv` whose name contains `label` or `phq` (or pass
`label_file=` explicitly). The id column is matched on `id`/`participant`; the score
column on `phq`/`dass`/`score`; the split column on `split`.

---

## 4. Moodable

**Not implemented, deliberately.** Unknown: directory layout, label file, label
instrument, split protocol, modality formats. `load_index()` raises
`NotImplementedError` listing exactly what must be established first. See
`MoodableLoader.REQUIRED_KNOWLEDGE`.

---

## 5. Label spaces

Declared in `src/datasets/labels.py` and enforced by `require_comparable()`.

| key | instrument | range | binarisation |
|---|---|---|---|
| `phq8_daic` | PHQ-8 | 0–24 | provided by the dataset |
| `phq8_edaic` | PHQ-8 | 0–24 | provided by the dataset |
| `phq9_studentsadd` | PHQ-9 | 0–27 | score ≥ 10 |
| `dass21_depression` | DASS-21 depression subscale | 0–42 | score ≥ 10 *(placeholder — Paper B does not state its binarisation)* |

`require_comparable(a, b)` raises unless the two spaces are the same instrument with
the same range and binarisation. Pooling `phq8_daic` with `phq8_edaic` is allowed
(same instrument); pooling PHQ-8 with PHQ-9 or DASS-21 requires an explicit
non-empty `justification=` string, so the reason ends up in the experiment log rather
than in someone's memory.

---

## 6. Pseudo-images

`build_pseudo_images(landmarks, frames=16, image_size=224, sample="first", pad="zero")`

* input: `(T, 68, 3)` float32 — anything else raises with a message naming the
  expected shape;
* output: `(16, 224, 224, 3)` float32, channels **replicated**, not distinct;
* `to_chw()` converts to `(16, 3, 224, 224)` for PyTorch.

Defaults reproduce Paper A's released behaviour (`sample="first"`, `pad="zero"`).
`sample="uniform"` and `pad="repeat"` implement the paper text and exist for the
ablation arm in `configs/paper_a_ablation_papertext.yaml`.
