# Class-5 support selection and registration

## Protocol

- Checkpoint: `best_model_efficientnet_b3_run2.pt` (128-dimensional frozen embeddings).
- Class 5 is held out from the checkpoint's training split and is added using candidate supports from the classes_9 train manifest.
- Candidate pool: 50 class-5 images; validation: 100 images per class (900 total); test: 150 per class (1,350 total).
- Five selectors were evaluated at 1, 3, 5, 10, 15, 20, 30, 40, and 50 supports.
- Validation labels select the operating point; test labels are read only after the selection rule and support IDs are frozen.
- Objective: highest validation accuracy, allowing at most a 0.25 percentage-point gap from the best score; then choose the fewest supports. Ties prefer class-5 recall, balanced accuracy, macro F1, then fixed strategy order.

## Best validation point by selector

| Strategy | Budget | Accuracy | Balanced accuracy | Macro F1 | Class-5 recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| diversity_representation | 40 | 73.44% | 73.44% | 73.03% | 43.0% |
| herding | 40 | 73.56% | 73.56% | 73.19% | 45.0% |
| kcenter | 50 | 73.33% | 73.33% | 72.96% | 44.0% |
| kmeans | 40 | 73.44% | 73.44% | 72.99% | 42.0% |
| random | 20 | 73.44% | 73.44% | 73.08% | 45.0% |

## Selected operating point and held-out test result

Selected **Herding with 5 supports**. Its validation accuracy was 73.33%, 0.222 percentage points below the best observed validation accuracy (73.56%).

| Metric | Test result |
| --- | ---: |
| Accuracy | 64.59% |
| Balanced accuracy | 64.59% |
| Macro F1 | 65.06% |
| Class-5 recall | 38.0% |
| Class-5 precision | 35.4% |
| Known-class balanced accuracy | 67.92% |

## Direct Herding 3-versus-5 comparison

The choice is based on validation accuracy, never test labels. The held-out test comparison is shown as a final diagnostic:

| Supports | Validation accuracy | Validation class-5 recall | Test accuracy | Test class-5 recall |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 72.67% | 42.0% | 64.37% | 40.0% |
| 5 | 73.33% | 44.0% | 64.59% | 38.0% |

Five supports improve test accuracy only slightly over three in this run, while class-5 test recall is lower. The validation improvement motivated the five-support choice, but it did not yield a test recall gain.

The cached test embeddings were re-scored after the validation rule selected the strategy and budget. No model weights were refit for this selector comparison.

## Registration status

`prototype_registration.json` remains the record of the earlier three-support Chroma registration. This reselection updates the experiment's recommended support set and test evaluation; it does not mutate RareSight's persistent Chroma index. The separate CPU/T4 timing run remains the previously measured three-support benchmark.

See `validation_strategy_comparison.csv` for the complete grid, `selected_strategy.json` for frozen IDs, and `selected_strategy_test_metrics.json` for per-class results.
