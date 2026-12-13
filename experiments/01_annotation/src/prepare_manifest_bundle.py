"""Pack only manifest-selected PathMNIST rows into a Colab-friendly PT file.

The source NPZ is streamed one split at a time. Its full image arrays are never
materialized in RAM. Test labels are checked against the test manifest, then
discarded; they are deliberately absent from the saved bundle.
"""

import argparse
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RARE_SIGHT_ROOT = REPO_ROOT.parent / "rare-sight"
DEFAULT_MANIFEST_ROOT = REPO_ROOT / "experiments" / "01_annotation" / "results" / "manifests"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "pathmnist_manifest_subset.pt"
SPLITS = ("train", "val", "test")
CONFIGS = ("classes_3", "classes_7", "classes_9")


def load_manifest_indices(manifest_root):
    """Union manifest rows, never reading test labels."""
    selected = {split: {} for split in SPLITS}
    for config in CONFIGS:
        for split in SPLITS:
            path = Path(manifest_root) / config / f"{split}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing manifest: {path}")
            columns = ["sample_id", "sample_index"]
            if split in ("train", "val"):
                columns.append("class_id")
            frame = pd.read_csv(path, usecols=columns)
            if frame.empty:
                raise ValueError(f"Manifest is empty: {path}")
            if frame["sample_index"].duplicated().any():
                raise ValueError(f"Duplicate sample_index in {path}")
            for row in frame.itertuples(index=False):
                index = int(row.sample_index)
                sample_id = str(row.sample_id)
                class_id = int(row.class_id) if split in ("train", "val") else None
                prior = selected[split].get(index)
                current = (class_id, sample_id)
                if prior is not None and prior != current:
                    raise ValueError(
                        f"Conflicting manifest rows for {split} index {index}: {prior} vs {current}"
                    )
                selected[split][index] = current

    return {
        split: {
            "indices": np.asarray(sorted(rows), dtype=np.int64),
            "labels": (
                np.asarray([rows[index][0] for index in sorted(rows)], dtype=np.int64)
                if split in ("train", "val") else None
            ),
            "sample_ids": [rows[index][1] for index in sorted(rows)],
        }
        for split, rows in selected.items()
    }


def _read_exact(stream, byte_count):
    chunks = []
    remaining = byte_count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f"Unexpected end of NPY member with {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_selected_npy_rows(archive, member_name, indices, chunk_bytes=32 * 1024**2):
    """Stream a compressed NPY member and retain only the requested row indices."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0):
        raise ValueError(f"Invalid selected indices for {member_name}")
    if np.any(indices[1:] <= indices[:-1]):
        raise ValueError("Selected indices must be sorted and unique")

    with archive.open(member_name) as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran_order, dtype = np.lib.format._read_array_header(stream, version)
        if not shape or fortran_order:
            raise ValueError(f"Expected a C-order array with a leading sample axis: {member_name}")
        if indices[-1] >= shape[0]:
            raise IndexError(
                f"Index {indices[-1]} exceeds {member_name} row count {shape[0]}"
            )

        row_shape = tuple(shape[1:])
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        rows_per_chunk = max(1, chunk_bytes // max(1, row_bytes))
        chosen_chunks = []
        cursor = 0
        start = 0
        while start < shape[0] and cursor < len(indices):
            count = min(rows_per_chunk, shape[0] - start)
            raw = _read_exact(stream, count * row_bytes)
            block = np.frombuffer(raw, dtype=dtype).reshape((count, *row_shape))
            stop = start + count
            end_cursor = int(np.searchsorted(indices, stop, side="left"))
            if end_cursor > cursor:
                offsets = indices[cursor:end_cursor] - start
                chosen_chunks.append(block[offsets].copy())
                cursor = end_cursor
            start = stop

        if cursor != len(indices):
            raise RuntimeError(f"Did not extract all requested rows from {member_name}")
    return np.concatenate(chosen_chunks, axis=0)


def build_bundle(npz_path, manifest_root, output_path):
    npz_path = Path(npz_path)
    output_path = Path(output_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"PathMNIST NPZ not found: {npz_path}")
    selected = load_manifest_indices(manifest_root)
    splits = {}

    with zipfile.ZipFile(npz_path) as archive:
        available = set(archive.namelist())
        for split in SPLITS:
            image_member = f"{split}_images.npy"
            label_member = f"{split}_labels.npy"
            if image_member not in available:
                raise ValueError(f"NPZ is missing {image_member}")
            if split in ("train", "val") and label_member not in available:
                raise ValueError(f"NPZ is missing {label_member}")

            indices = selected[split]["indices"]
            images = read_selected_npy_rows(archive, image_member, indices)
            split_data = {
                "images": torch.from_numpy(np.ascontiguousarray(images, dtype=np.uint8)),
                "sample_indices": torch.from_numpy(indices.copy()),
                "sample_ids": selected[split]["sample_ids"],
            }
            if split in ("train", "val"):
                source_labels = read_selected_npy_rows(archive, label_member, indices).reshape(-1)
                expected_labels = selected[split]["labels"]
                if not np.array_equal(source_labels.astype(np.int64), expected_labels):
                    mismatch = int(np.flatnonzero(source_labels.astype(np.int64) != expected_labels)[0])
                    raise ValueError(
                        f"Manifest label mismatch in {split} at sample_index {int(indices[mismatch])}"
                    )
                split_data["labels"] = torch.from_numpy(expected_labels.copy())
            # The test image bundle intentionally contains no labels.
            splits[split] = split_data
            print(
                f"{split}: packed {len(indices):,} images, shape={tuple(images.shape[1:])}, "
                f"test labels {'omitted' if split == 'test' else 'included'}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        torch.save({"format_version": 1, "splits": splits}, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Saved bundle: {output_path.resolve()}")
    print(f"Bundle size: {output_path.stat().st_size / 1024**3:.2f} GiB")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Stream only the manifest-selected PathMNIST images into a PT bundle."
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=DEFAULT_RARE_SIGHT_ROOT / "data" / "raw" / "pathmnist_224.npz",
        help="Path to the existing PathMNIST NPZ file.",
    )
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_bundle(args.npz, args.manifest_root, args.output)


if __name__ == "__main__":
    main()
