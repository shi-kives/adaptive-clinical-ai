# Experiment 3/b: Prototype registration

`src/prototype_registration.py` exposes helpers to create RareSight-compatible
`prototypes` and `support_images` collections, register one chosen support set,
replace stale supports for the same class, and remove a registered class.
`src/register_class5_in_raresight.py` applies the selected Experiment 3/a
result to the RareSight checkout.

The class-5 run selected **Herding with 3 images** using validation data. The
registration script copied those images into `rare-sight/data/support/class_5`,
added their IDs and selection provenance to `support_manifest.json`, and
rebuilt the reference index with
`best_model_efficientnet_b3_run2.pt`. It then upserted the class-5 prototype
and three support rows using RareSight's IDs and metadata conventions:

- prototype: `proto_PathMNIST_class_5`
- supports: `support_PathMNIST_class_5_0` through `_2`
- dataset/class metadata: `PathMNIST` / `class_5`
- selected strategy/budget: `herding` / 3

The persistent store now contains 9 prototypes and 83 support-image records.
RareSight's API defaults to the same run2 checkpoint and preserves the
selection/sample IDs in Chroma metadata when it refreshes the index on startup.
The final API check returned the display name **Smooth Muscle**, served the
registered reference image, and returned five retrieved cases for diagnosis.

The registration output and test metrics are recorded in
`../001_set_selection/results/class_5_run2/prototype_registration.json`.
