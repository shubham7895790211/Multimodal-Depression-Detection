# Checkpoints

Ignored by git except this file.

Layout written by the training code (Phase 3 onwards):

```
checkpoints/
  <experiment>/<run_name>/
    best.pt              model weights + optimiser state + epoch
    run.json             seed, config, package versions, hardware, git commit
```

Two rules, both from the master prompt:

1. **A checkpoint is only evidence if it is paired with a `run.json`.** A `.pt` file
   whose originating config and seed are unknown cannot back a reported number, so
   `write_run_metadata` (in `src/reproducibility.py`) writes the manifest at the same
   time the weights are saved.
2. **Large checkpoints are never committed.** `*.pt`, `*.pth`, `*.ckpt` and
   `*.safetensors` are all in `.gitignore`; the checkpoint directory itself is
   excluded wholesale.

Because this machine is CPU-only and Paper A is small, individual checkpoints are a
few megabytes. Paper B's encoders are much larger and are expected to be trained
elsewhere — see `docs/dependency_and_compute_audit.md`.
