# Class-5 support selection and registration

## Protocol

- Checkpoint: `best_model_efficientnet_b3_run2.pt` (128-dimensional frozen embeddings).
- Checkpoint split omits class 5; the supplied split also lists class 5 under
  `add_classes`.
- Candidate pool: 50 class-5 images from the classes_9 train manifest.
- Existing prototypes: 10 support images for each of the eight known classes.
- Validation: 100 images per class (900 total).
- Final test: 150 images per class (1,350 total).
- All five selectors were scored at 1, 3, 5, 10, 15, 20, 30, 40, and 50
  supports. The test labels were kept separate and loaded only after the
  validation choice was frozen.
- Selection criterion: fewest supports within 1.0 percentage point of the
  best validation balanced accuracy; tie-break on validation balanced
  accuracy, macro F1, then fixed strategy order.

## Best validation operating point per selector

| Strategy | Best budget | Validation balanced accuracy | Class-5 recall |
| --- | ---: | ---: | ---: |
| Random | 20 | 73.44% | 45.0% |
| Herding | 40 | 73.56% | 45.0% |
| K-Means | 40 | 73.44% | 42.0% |
| K-Center | 50 | 73.33% | 44.0% |
| Diversity Representation | 20 | 73.44% | 42.0% |

## Chosen strategy and held-out test result

The best validation score was Herding with 40 supports at 73.56%. Herding with
3 supports scored 72.67% (0.89 percentage points lower), so the pre-set
accuracy tolerance selected **Herding with 3 supports** to reduce clinician
labeling from 40 images to 3.

| Metric | Test result |
| --- | ---: |
| Accuracy | 64.37% |
| Balanced accuracy | 64.37% |
| Macro F1 | 64.82% |
| Class-5 recall | 40.00% |
| Class-5 precision | 36.81% |
| Balanced accuracy on the eight existing classes | 67.42% |

The class-5 confusion row has 60/150 correct predictions, 80 predictions as
class 7, and 10 as class 4. Adding the prototype is operationally successful,
but these results show that the current checkpoint and three-shot prototype
do not yet classify class 5 reliably.

## Chroma and API verification

RareSight now stores the three selected support images under `data/support/class_5`
and records their IDs and selector provenance in `data/support_manifest.json`.
The persistent `chroma_store` has 9 prototypes and 83 support-image rows. The
class-5 prototype is `proto_PathMNIST_class_5`, with `herding`, support budget
3, and the selected sample IDs in its metadata. The API defaults to the same
run2 checkpoint, rebuilds embeddings from this support manifest at startup,
and preserves the selection metadata.

The live API check passed health, authentication/session restore, class listing
(including Smooth Muscle), static image serving, and diagnosis with five
retrieved cases. The frontend's production build also passed.

For detailed per-class metrics, see `selected_strategy_test_metrics.json`; the
confusion counts are in `selected_strategy_test_confusion_matrix.csv`. All
45 validation comparisons are in `validation_strategy_comparison.csv`.
