import json
from pathlib import Path
import numpy as np
import pandas as pd

from raresight.data.datasets import PathMNISTDataset, build_class_index

SEED = 42
SAMPLES_PER_CLASS = {
    "train": 50,
    "val": 100,
    "test": 150,
}

CONFIGURATIONS = {
    "classes_3": 3,
    "classes_7": 7,
    "classes_9": 9,
}

OUTPUT_ROOT = Path("experiments/01_annotation/results") / "manifests"
print("initalized ....")

def load_split_class_index(split):
    dataset = PathMNISTDataset(split=split, transform=None)
    print("dataset loaded")

    class_index = build_class_index(dataset)
    print("class index built")

    if len(dataset.base.labels) != len(dataset):
        raise ValueError(f"{split}: number of labels ({len(dataset.base.labels)}) does not match dataset length ({len(dataset)}).")

    return dataset, class_index


def sample_indices(class_index, sample_count, rng, split):
    sampled = {}
    print("sampling indices ....")
    for class_id in sorted(class_index):
        available_indices = np.asarray(class_index[class_id], dtype=np.int64)

        if len(available_indices) < sample_count:
            raise ValueError(
                f"{split}: class {class_id} has {len(available_indices)} "
                f"samples, but {sample_count} were requested."
            )

        selected = rng.choice(available_indices, size=sample_count, replace=False,)
        sampled[int(class_id)] = np.sort(selected).tolist()

    return sampled


def build_manifest_rows(config_name, split, selected_classes, sampled_indices):
    rows = []

    print("building manifest rows ....")
    for class_id in selected_classes:
        for sample_index in sampled_indices[class_id]:
            rows.append({
                "config": config_name,
                "split": split,
                "class_id": int(class_id),
                "sample_index": int(sample_index),
                "sample_id": f"{split}_{int(sample_index)}",
            })

    return rows


def run_sampling(seed=SEED, output_root=OUTPUT_ROOT):
    print("running sampling ....")
    output_root = Path(output_root)
    rng = np.random.default_rng(seed)

    split_indices = {}
    split_datasets = {}

    for split in SAMPLES_PER_CLASS:
        dataset, class_index = load_split_class_index(split)
        split_datasets[split] = dataset
        split_indices[split] = class_index

    train_classes = set(split_indices["train"])

    class_order = rng.permutation(sorted(train_classes)).tolist()

    selected_classes_by_config = {
        config_name: class_order[:class_count]
        for config_name, class_count in CONFIGURATIONS.items()
    }

    sampled_by_split = {}

    for split, class_index in split_indices.items():
        split_rng = np.random.default_rng(seed + {"train": 0, "val": 1, "test": 2}[split])
        sampled_by_split[split] = sample_indices(class_index=class_index, sample_count=SAMPLES_PER_CLASS[split], rng=split_rng, split=split)

    summary = {
        "seed": int(seed),
        "class_order": [int(class_id) for class_id in class_order],
        "configurations": {},
    }

    for config_name, selected_classes in selected_classes_by_config.items():
        config_dir = output_root / config_name
        config_dir.mkdir(parents=True, exist_ok=True)

        config_metadata = {
            "seed": int(seed),
            "config": config_name,
            "selected_classes": [int(class_id) for class_id in selected_classes],
            "samples_per_class": SAMPLES_PER_CLASS,
            "splits": {},
        }

        for split in SAMPLES_PER_CLASS:
            rows = build_manifest_rows(
                config_name=config_name,
                split=split,
                selected_classes=selected_classes,
                sampled_indices=sampled_by_split[split],
            )

            manifest = pd.DataFrame(rows)
            manifest_path = config_dir / f"{split}.csv"
            manifest.to_csv(manifest_path, index=False)

            config_metadata["splits"][split] = {
                "manifest": str(manifest_path),
                "total_samples": int(len(manifest)),
                "samples_per_class": int(SAMPLES_PER_CLASS[split]),
            }

        metadata_path = config_dir / "metadata.json"
        metadata_path.write_text(json.dumps(config_metadata, indent=2))

        summary["configurations"][config_name] = {
            "selected_classes": [int(class_id) for class_id in selected_classes],
            "train_samples": len(selected_classes) * SAMPLES_PER_CLASS["train"],
            "val_samples": len(selected_classes) * SAMPLES_PER_CLASS["val"],
            "test_samples": len(selected_classes) * SAMPLES_PER_CLASS["test"],
        }

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sampling_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Manifests saved under: {output_root.resolve()}")
    for config_name, details in summary["configurations"].items():
        print(
            f"{config_name}: classes={details['selected_classes']}, "
            f"train={details['train_samples']}, "
            f"val={details['val_samples']}, "
            f"test={details['test_samples']}"
        )

    return summary


if __name__ == "__main__":
    run_sampling()
