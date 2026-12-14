# Experiment 3/a: Support-set selection

## Implemented methods

The selectors use frozen EfficientNet-B3 embeddings and never receive query
examples or labels:

- **Random Selection:** a seeded permutation.
- **Herding:** greedily matches the mean of the selected embeddings to the
  candidate-pool mean.
- **K-Means:** fits one cluster per support slot and chooses a real candidate
  nearest each center.
- **K-Center:** farthest-first selection that covers the candidate pool by
  maximizing distance to the nearest selected point.
- **Diversity Representation:** farthest-first selection that maximizes the
  average distance from the selected set (max-sum diversity).

Distance-based methods use the raw 128-dimensional embeddings and Euclidean
distance. Prototype classification uses squared Euclidean distance, matching
RareSight's Chroma `hnsw:space=l2` configuration.

## Reproducing the class-5 comparison

Run `src/run_support_selection_experiment.py` with RareSight's Python
environment. It reads the existing `classes_9` manifests and image caches,
re-embeds only those manifest samples in batches, and streams the selected
validation images to a temporary disk-backed map. It uses the 50 class-5 train
images as candidates, 100 images per class for validation, and 150 per class
for the held-out test.

Validation scores choose the selector and budget. The rule is to use the
smallest budget whose validation balanced accuracy is within one percentage
point of the best score; ties prefer higher balanced accuracy, then macro F1,
then the fixed strategy order. Test labels are loaded only after this choice
has been frozen.

## Result from the supplied run2 checkpoint

Class 5 is held out by the checkpoint split. The comparison evaluated all five
strategies at budgets 1, 3, 5, 10, 15, 20, 30, 40, and 50. The best validation
balanced accuracy was 73.56% (Herding, 40 supports). The selected operating
point was **Herding, 3 supports**: 72.67% validation balanced accuracy, 72.29%
validation macro F1, and 42.0% class-5 recall. Its validation balanced
accuracy was 0.89 percentage points below the maximum while using 37 fewer
support images.

On the untouched test split, the selected 3-image support set reached 64.37%
accuracy/balanced accuracy, 64.82% macro F1, 40.0% class-5 recall, and 67.42%
balanced accuracy over the eight existing classes. Class 5 remained difficult:
its test precision was 36.81%, and 80 of 150 class-5 queries were predicted as
class 7. Prototype registration succeeded technically, but this result does
not support claiming reliable class-5 classification.

The experiment is a 9-class prototype comparison using the RareSight support
manifest's 10 supports for each of the eight known classes. It is not directly
comparable to the checkpoint's reported 3-way, 5-shot accuracy.

## Artifacts

`results/class_5_run2/` contains label-free candidate/query manifests,
separate validation and test target files, the comparison table, selected
strategy and sample IDs, confusion matrix, inference embeddings, and run
configuration. The final Chroma registration record is
`results/class_5_run2/prototype_registration.json`.
