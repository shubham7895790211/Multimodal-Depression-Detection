# Results

Ignored by git except this file and `summaries/`.

```
results/
  <experiment>/<run_name>/
    predictions.csv      per-participant scores + labels (git-ignored: large, and
                         participant-level)
    metrics.json         the metrics computed from those predictions
  summaries/
    *.md / *.csv         aggregate tables that back a number in a report
                         -- TRACKED, so every reported figure is traceable
```

The split exists because a reported number must be traceable to the run that produced
it, while per-participant predictions are subject to the dataset's data-use terms and
should not be committed.

Every results table in this project carries four columns that make the numbers
comparable — or visibly non-comparable:

| column | why |
|---|---|
| `dataset` | DAIC-WOZ and E-DAIC are different data |
| `split` | train / dev / official test |
| `granularity` | participant-level vs frame-level. Paper A reports DAIC-WOZ at participant level (support 33) and E-DAIC at frame level (support ~102,150); those two numbers are not comparable and must never be juxtaposed without this column |
| `seed` | single-seed results get reported as single-seed results |

And one standing rule: **synthetic smoke-test output is labelled synthetic.** It is
never written here as though it were a model result.
