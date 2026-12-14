# Experiment 2: Uncertainty-aware prediction and deferral

This experiment wraps RareSight's existing PathMNIST prototype and retrieval
inference with three actions:

- **ACCEPT:** return the model prediction automatically.
- **REVIEW:** show the model suggestion for clinician confirmation.
- **DEFER:** suppress the model suggestion and route the case for independent
  clinician assessment.

The ACCEPT cutoff is calibrated on validation data to maximize automatic
coverage while keeping validation accepted-case error at or below 5%. The OOD
distance threshold is set from the validation distance distribution. The test
labels are loaded only after the thresholds are fixed and label-free decisions
have been saved. The 5% limit is a validation selection rule, not a guarantee
of test error.

## Open-set sample notebook

`notebooks/open_set_deferral_sample.ipynb` uses the existing classes_7 model on
a reproducible 100-image subset: 25 each from classes 3 and 6 (seen in
training) and classes 5 and 8 (held out from training). The sample is drawn
from the classes_9 test manifest with seed 42. The class-3 and class-6 indices
were checked against the classes_7 test manifest.

The model-facing manifest is
`data/test_inference_classes_3_6_known_5_8_unknown_seed42.csv`; it contains
sample IDs, indices, and split only. Ground truth is in the separate
`data/test_targets_classes_3_6_known_5_8_unknown_seed42.csv` sidecar and is
opened in the notebook only after `test_decisions_label_free.csv` is written.
Sampling details and the source-manifest SHA-256 are in
`data/sample_manifest_metadata.json`.

The notebook calibrates on the full classes_7 validation set, runs inference
on the sampled test images, and reports known-class recognition for classes
3/6 separately from held-out detection and clinician routing for classes 5/8.
Set `CLASSES_7_CHECKPOINT` or edit the notebook's path cell when the checkpoint
is available. The default path is under
`experiments/01_annotation/results/models/`.

## Full deferral runner

```powershell
python experiments/02_reliability/src/deferral.py `
  --config classes_3 `
  --checkpoint experiments/01_annotation/results/models/classes_3_efficientnet_b3_seed42.pt `
  --raresight-root C:\Users\shriya\rare-sight
```

The runner embeds only manifest-selected rows in batches. The local Adaptive
project currently has the classes_3 checkpoint; classes_7 and classes_9 runs
need their respective checkpoints. Outputs are saved under
`results/classes_N/`. Clinician feedback logging is audit-only and does not
update model weights or prototypes.
