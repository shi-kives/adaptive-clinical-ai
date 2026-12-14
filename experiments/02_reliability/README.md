# Experiment 2: Uncertainty-aware prediction and deferral

This experiment wraps RareSight's existing PathMNIST prototype and retrieval
inference with three actions:

- **ACCEPT:** return the model prediction automatically.
- **REVIEW:** show the model suggestion for clinician confirmation.
- **DEFER:** suppress the model suggestion and route the case for independent
  clinician assessment.

Before uncertainty assessment, a lightweight open-set recognition (OSR) layer compares each embedding with class-conditional prototype-distance radii. The radii are calibrated on validation data with a maximum 5% known false-reject rate; each validation class is also omitted in turn to simulate an unknown class. Classes held out from training are absent from both the prototype and retrieval indexes. OSR UNKNOWN immediately maps to DEFER. OSR KNOWN passes through the existing uncertainty and deferral policy unchanged. A five-neighbor retrieval-distance rule is included as a non-primary ablation. The validation simulation is not a guarantee of held-out test performance; results are reported separately.

## Reproducible open-set evaluation

`notebooks/open_set_deferral_2000.ipynb` uses the existing classes_7 model and
the fixed 2,000-image manifest: 500 examples each from classes 3/6 (known) and
5/8 (held out). The model-facing manifest contains only IDs, indices, and split;
targets remain in a separate sidecar until after label-free decisions are saved.
The OSR layer and uncertainty policy are calibrated on validation data before
test inference. The notebook reports prototype-distance OSR as primary and a
five-neighbor retrieval-distance rule as an ablation.

Run `src/evaluate_open_set_osr.py` to reproduce validation calibration and
rescore the already-saved label-free test predictions without opening test
labels until decisions are written. `notebooks/visualize_open_set_results.ipynb`
and `src/make_osr_charts.py` regenerate the stakeholder figures. Paths default
to the classes_7 checkpoint under `experiments/01_annotation/results/models/`;
set `CLASSES_7_CHECKPOINT` when it is stored elsewhere.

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


## OSR evaluation results

The 2,000-image sample contains 500 images each from known classes 3/6 and held-out classes 5/8. Per-class prototype distance retained 95.57% of validation known samples; leave-one-class-out pseudo-unknown rejection was 96.71%. On actual held-out test classes, OSR unknown recall was 11.8% (known false-reject rate 9.1%). The retrieval k-NN distance ablation had 12.3% unknown recall and 4.0% known false rejects. This validation-to-test gap indicates that pseudo-unknown simulation did not represent classes 5/8 well. See `results/open_set_sample_classes_7_seed42_2000/sample_metrics.json` and `results/stakeholder_charts/open-set-deferral-osr.png`.
