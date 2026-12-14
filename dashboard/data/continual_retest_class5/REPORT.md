# Continual learning: class-5 incremental update

Checkpoint: `C:\Users\shriya\rare-sight\results\models\best_model_efficientnet_b3_run2.pt` (SHA256 `e78fda40280c873ba994e9bdaee245ff4870a0fd95dc55b8072f4bb92d6b9897`)
Test: **900** balanced independent images (150 per class: [1, 2, 3, 7, 8, 5]). Validation: 600 images.
Supports: 3 fixed class-5 Herding images. Fisher: 200 old training images, 28.1s. Replay: 5 herded train examples per original class.

| Method | Old accuracy before | Old accuracy after | Forgetting | Class-5 precision / recall | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Naive fine-tuning | 0.971 | 0.859 (0.839–0.879) | +0.112 (0.095–0.131) | 0.431 (0.374–0.484) / 0.460 (0.380–0.540) | 0.792 (0.771–0.813) | 0.796 (0.775–0.815) |
| EWC | 0.971 | 0.859 (0.839–0.879) | +0.112 (0.095–0.131) | 0.431 (0.374–0.484) / 0.460 (0.380–0.540) | 0.792 (0.771–0.813) | 0.796 (0.775–0.815) |
| Replay | 0.971 | 0.864 (0.843–0.883) | +0.107 (0.089–0.125) | 0.404 (0.343–0.462) / 0.393 (0.313–0.473) | 0.786 (0.763–0.806) | 0.789 (0.767–0.808) |
| EWC + Replay | 0.971 | 0.864 (0.843–0.883) | +0.107 (0.089–0.125) | 0.404 (0.343–0.462) / 0.393 (0.313–0.473) | 0.786 (0.763–0.806) | 0.789 (0.767–0.808) |

## Per-class accuracy / recall

| Method | 1 | 2 | 3 | 7 | 8 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Naive fine-tuning | 1.000 | 0.980 | 0.960 | 0.453 | 0.900 | 0.460 |
| EWC | 1.000 | 0.980 | 0.960 | 0.453 | 0.900 | 0.460 |
| Replay | 1.000 | 0.980 | 0.960 | 0.487 | 0.893 | 0.393 |
| EWC + Replay | 1.000 | 0.980 | 0.960 | 0.487 | 0.893 | 0.393 |

## Old-task retention with a five-class decision

This isolates representation forgetting from class-5 competing for predictions. The primary table above reports old test cases under the full six-class decision.

| Method | Old-task accuracy before | Old-task accuracy after (5-way) | Old-task forgetting (5-way) |
|---|---:|---:|---:|
| Naive fine-tuning | 0.971 | 0.971 | +0.000 (-0.004–0.004) |
| EWC | 0.971 | 0.971 | +0.000 (-0.004–0.004) |
| Replay | 0.971 | 0.968 | +0.003 (0.000–0.007) |
| EWC + Replay | 0.971 | 0.968 | +0.003 (0.000–0.007) |

## Interpretation

- **Naive fine-tuning:** caused measured old-class forgetting (+0.112).
- **EWC:** did not reduce forgetting versus naive fine-tuning (+0.112 vs +0.112); class-5 recall was 0.460.
- **Replay:** reduced forgetting versus naive fine-tuning (+0.107); class-5 recall was 0.393.
- **EWC + replay versus replay:** balanced accuracy 0.786 vs 0.786; old-class accuracy 0.864 vs 0.864; class-5 recall 0.393 vs 0.393.
- **Best overall balance by six-class balanced accuracy (macro F1 tie-break):** Naive fine-tuning (BA 0.792, old accuracy 0.859, class-5 recall 0.460).

The comparison uses the same checkpoint, fixed support images, replay samples, and held-out test images. EWC strengths were chosen by validation macro F1 only. Bootstrap intervals describe test-sample uncertainty, not between-seed uncertainty.

## Limitations

- One random seed was run; confidence intervals describe test-sample bootstrap uncertainty, not between-seed variability.
- Class 5 is represented by the currently selected three Herding supports.
- Prototype classification is used consistently for pre/post evaluation because the model emits embeddings rather than a fixed linear classifier.
