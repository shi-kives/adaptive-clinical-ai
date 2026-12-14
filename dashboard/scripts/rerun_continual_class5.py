"""Controlled one-class incremental-learning evaluation for RareSight.

Reads the RareSight checkpoint and PathMNIST archive, writes all new outputs
inside Adaptive Clinical AI/dashboard/data/continual_retest_class5.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[2]
RARE = Path(r"C:\Users\shriya\rare-sight")
EXP3 = ROOT / "experiments/03_rapid_onboarding/001_set_selection/results/class_5_run2"
OUT = ROOT / "dashboard/data/continual_retest_class5"
BASE = [1, 2, 3, 7, 8]
INCOMING = 5
LABELS = BASE + [INCOMING]
SEED = 42
METHODS = ("naive", "ewc", "replay", "ewc_replay")
DISPLAY = {"naive": "Naive fine-tuning", "ewc": "EWC", "replay": "Replay", "ewc_replay": "EWC + Replay"}


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_model(checkpoint: Path, rare_root: Path):
    sys.path.insert(0, str(rare_root))
    from src.models.embedding_generator import EmbeddingGenerator
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    if cfg.get("backbone") != "efficientnet_b3" or int(cfg.get("embed_dim", -1)) != 128:
        raise ValueError(f"Unexpected checkpoint configuration: {cfg}")
    model = EmbeddingGenerator("efficientnet_b3", embed_dim=128, pretrained=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload


def read_npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    if fortran:
        raise ValueError("Fortran-order PathMNIST image arrays are unsupported")
    return shape, np.dtype(dtype)


def extract_selected_from_npz(npz_path: Path, member: str, indices: set[int]) -> dict[int, np.ndarray]:
    """Stream-decompress an NPY member while retaining only requested rows."""
    wanted = sorted(indices)
    result: dict[int, np.ndarray] = {}
    with zipfile.ZipFile(npz_path) as archive, archive.open(member) as stream:
        shape, dtype = read_npy_header(stream)
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        wanted_set = set(wanted)
        for row_index in range(shape[0]):
            row = stream.read(row_bytes)
            if len(row) != row_bytes:
                raise IOError(f"Unexpected end of {member} at row {row_index}")
            if row_index in wanted_set:
                result[row_index] = np.frombuffer(row, dtype=dtype).reshape(shape[1:]).copy()
            if row_index in wanted and len(result) == len(wanted):
                break
    missing = set(wanted) - result.keys()
    if missing:
        raise IndexError(f"Missing {len(missing)} requested rows from {member}")
    return result


def load_targets(manifest_file: str, targets_file: str, split: str, classes: list[int]) -> pd.DataFrame:
    manifest = pd.read_csv(EXP3 / manifest_file)
    targets = pd.read_csv(EXP3 / targets_file)
    data = manifest.merge(targets, on="sample_id", validate="one_to_one")
    data = data[data.class_id.isin(classes)].copy().sort_values(["class_id", "sample_index"])
    per_class = data.class_id.value_counts().to_dict()
    if set(per_class) != set(classes) or len(set(per_class.values())) != 1:
        raise ValueError(f"Expected a balanced {split} manifest for {classes}; found {per_class}")
    data["split"] = split
    return data.reset_index(drop=True)


def load_image_transform():
    sys.path.insert(0, str(RARE))
    from src.data.preprocessing import get_transform
    return get_transform("path", "test")


def to_tensor(raw_image: np.ndarray, transform) -> torch.Tensor:
    return transform(image=np.asarray(raw_image))['image'].float()


def batch_embeddings(model, images: list[np.ndarray], transform, batch_size=16) -> torch.Tensor:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([to_tensor(img, transform) for img in images[start:start + batch_size]])
            outputs.append(model(batch).detach().cpu())
    return torch.cat(outputs) if outputs else torch.empty((0, 128))


def metric_pack(y_true, y_pred, labels=LABELS) -> dict:
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    precisions = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "class5_precision": float(precision_score(y_true, y_pred, labels=[5], average="macro", zero_division=0)),
        "class5_recall": float(recall_score(y_true, y_pred, labels=[5], average="macro", zero_division=0)),
        "old_class_accuracy": float(np.mean(np.asarray(y_true)[np.isin(y_true, BASE)] == np.asarray(y_pred)[np.isin(y_true, BASE)])),
        "per_class": {str(c): {"precision": float(p), "recall": float(r)} for c, p, r in zip(labels, precisions, recalls)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def class_prototypes(model, support_images: dict[int, list[np.ndarray]], transform) -> torch.Tensor:
    vectors = []
    for class_id in LABELS:
        embeddings = batch_embeddings(model, support_images[class_id], transform)
        vectors.append(embeddings.mean(dim=0))
    return torch.stack(vectors)


def predict(model, images: list[np.ndarray], support_images: dict[int, list[np.ndarray]], transform, batch_size=16):
    prototypes = class_prototypes(model, support_images, transform)
    yhat = []
    scores = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([to_tensor(img, transform) for img in images[start:start + batch_size]])
            emb = model(batch)
            d = torch.cdist(emb, prototypes.to(emb.device), p=2)
            scores.extend((-d).cpu().tolist())
            yhat.extend([LABELS[i] for i in d.argmin(dim=1).cpu().tolist()])
    return yhat, scores


def configure_trainable(model):
    model.freeze_backbone()
    model.unfreeze_last_block()
    return [p for p in model.parameters() if p.requires_grad]


def make_loss(model, new_images: torch.Tensor, replay_images: torch.Tensor | None,
              replay_labels: torch.Tensor | None, fixed_old_prototypes: torch.Tensor,
              lambda_ewc: float, anchor: dict, fisher: dict, use_ewc: bool):
    new_emb = model(new_images)
    if replay_images is None:
        new_center = new_emb.mean(dim=0, keepdim=True)
        prototypes = torch.cat([fixed_old_prototypes.detach(), new_center], dim=0)
        distances = torch.cdist(new_emb, prototypes)
        local_y = torch.full((len(new_emb),), len(BASE), dtype=torch.long)
        task_loss = F.cross_entropy(-distances, local_y)
        replay_loss = new_emb.new_zeros(())
    else:
        old_emb = model(replay_images)
        all_emb = torch.cat([old_emb, new_emb], dim=0)
        all_y = torch.cat([replay_labels, torch.full((len(new_emb),), INCOMING, dtype=torch.long)])
        unique = torch.tensor(LABELS, dtype=torch.long)
        prototypes = torch.stack([all_emb[all_y == c].mean(dim=0) for c in unique.tolist()])
        dist = torch.cdist(all_emb, prototypes)
        local_y = torch.tensor([LABELS.index(int(y)) for y in all_y.tolist()], dtype=torch.long)
        per_sample = F.cross_entropy(-dist, local_y, reduction="none")
        replay_loss = per_sample[:len(old_emb)].mean()
        task_loss = per_sample[len(old_emb):].mean()
    penalty = new_emb.new_zeros(())
    if use_ewc:
        for name, param in model.named_parameters():
            if name in fisher and param.requires_grad:
                penalty = penalty + (fisher[name].to(param) * (param - anchor[name].to(param)).square()).sum()
        penalty = .5 * float(lambda_ewc) * penalty
    return task_loss + .5 * replay_loss + penalty, task_loss, replay_loss, penalty


def adapt(base_state, class5_images, replay_images, replay_labels, old_prototypes, fisher, anchor,
          method: str, lambda_ewc: float, transform, epochs: int, lr: float, seed: int):
    seed_everything(seed)
    model, _ = load_model(CKPT, RARE)
    model.load_state_dict(copy.deepcopy(base_state), strict=True)
    trainable = configure_trainable(model)
    optimizer = torch.optim.Adam(trainable, lr=lr)
    new = torch.stack([to_tensor(im, transform) for im in class5_images])
    replay = None if method in {"naive", "ewc"} else torch.stack([to_tensor(im, transform) for im in replay_images])
    labels = None if replay is None else torch.tensor(replay_labels, dtype=torch.long)
    history = []
    started = time.perf_counter()
    for _ in range(epochs):
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, task_loss, replay_loss, penalty = make_loss(
            model, new, replay, labels, old_prototypes, lambda_ewc,
            anchor, fisher, method in {"ewc", "ewc_replay"},
        )
        loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 1.0); optimizer.step()
        history.append({"total": float(loss.detach()), "incoming": float(task_loss.detach()),
                        "replay": float(replay_loss.detach()), "ewc": float(penalty.detach())})
    elapsed = time.perf_counter() - started
    return model.eval(), history, elapsed


def estimate_fisher(model, images: list[np.ndarray], labels: list[int], old_prototypes: torch.Tensor, transform):
    trainable = configure_trainable(model)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    params = [p for p in model.parameters() if p.requires_grad]
    fisher = {name: torch.zeros_like(param, device="cpu", dtype=torch.float32) for name, param in zip(names, params)}
    model.eval()
    for idx, (image, label) in enumerate(zip(images, labels), 1):
        x = to_tensor(image, transform).unsqueeze(0)
        model.zero_grad(set_to_none=True)
        emb = model(x)
        distance = torch.cdist(emb, old_prototypes)
        target = torch.tensor([BASE.index(int(label))])
        loss = F.cross_entropy(-distance, target)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        for name, grad in zip(names, grads):
            if grad is not None:
                fisher[name].add_(grad.detach().float().cpu().square())
        if idx % 50 == 0:
            print(f"Fisher samples: {idx}/{len(images)}", flush=True)
    for value in fisher.values():
        value.div_(len(images))
    if not all(torch.isfinite(v).all() and (v >= 0).all() for v in fisher.values()):
        raise ValueError("Fisher estimate has non-finite or negative values")
    mean_raw = torch.cat([v.flatten() for v in fisher.values()]).mean().item()
    if not mean_raw > 0:
        raise ValueError("Fisher estimate has zero mean")
    scale = 1.0 / mean_raw
    raw_fisher = {k: v.clone() for k, v in fisher.items()}
    fisher = {k: v * scale for k, v in fisher.items()}
    anchor = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in fisher}
    return fisher, raw_fisher, anchor, {"sample_count": len(images), "parameter_tensors": len(fisher),
                            "raw_mean": mean_raw, "normalization_scale": scale,
                            "normalized_mean": float(torch.cat([v.flatten() for v in fisher.values()]).mean()),
                            "finite_nonnegative": True}


def main():
    global CKPT, RARE
    parser = argparse.ArgumentParser()
    parser.add_argument("--rare-root", type=Path, default=RARE)
    parser.add_argument("--fisher-samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    RARE = args.rare_root.resolve(); CKPT = RARE / "results/models/best_model_efficientnet_b3_run2.pt"
    if not CKPT.is_file():
        raise FileNotFoundError(CKPT)
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint: {CKPT}", flush=True)
    print(f"Device: CPU; threads={args.threads}; Fisher target={args.fisher_samples}; adaptation epochs={args.epochs}", flush=True)
    start_total = time.perf_counter()

    # Immutable, stratified manifests: six groups, 100 val and 150 test per class.
    val_df = load_targets("val_manifest_label_free.csv", "val_targets.csv", "val", LABELS)
    test_df = load_targets("test_manifest_label_free.csv", "test_targets.csv", "test", LABELS)
    val_df[["sample_id", "split", "sample_index"]].to_csv(OUT / "validation_manifest_label_free.csv", index=False)
    val_df[["sample_id", "class_id"]].to_csv(OUT / "validation_targets.csv", index=False)
    test_df[["sample_id", "split", "sample_index"]].to_csv(OUT / "test_manifest_label_free.csv", index=False)
    test_df[["sample_id", "class_id"]].to_csv(OUT / "test_targets.csv", index=False)
    val_targets = val_df.class_id.astype(int).tolist(); test_targets = test_df.class_id.astype(int).tolist()
    npz_path = RARE / "data/raw/pathmnist_224.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    with np.load(npz_path) as archive:
        train_labels = np.asarray(archive["train_labels"]).reshape(-1)

    rng = np.random.default_rng(SEED)
    class_candidates = {}
    fisher_ids = []
    extract_ids: set[int] = set()
    for c in BASE:
        pool = np.flatnonzero(train_labels == c)
        need = max(50, int(np.ceil(args.fisher_samples / len(BASE))))
        chosen = np.sort(rng.choice(pool, size=need, replace=False))
        class_candidates[c] = chosen.tolist()
        extract_ids.update(chosen.tolist())
        fisher_ids.extend(rng.choice(chosen, size=min(len(chosen), int(np.ceil(args.fisher_samples / len(BASE)))), replace=False).tolist())
    # Add saved old-class reference supports and the selected 3-image incoming set.
    support_manifest = json.loads((RARE / "data/support_manifest.json").read_text(encoding="utf-8"))
    support_ids = {int(item["source_index"]): int(cid) for cid, records in support_manifest["classes"].items() for item in records}
    for index, cid in support_ids.items():
        if cid in BASE or cid == INCOMING:
            extract_ids.add(index)
    if len(fisher_ids) < args.fisher_samples:
        raise ValueError(f"Only {len(fisher_ids)} Fisher examples available")
    fisher_ids = fisher_ids[:args.fisher_samples]
    print(f"Streaming only {len(extract_ids)} selected train images from PathMNIST NPZ; this scans the compressed train member without loading it into RAM.", flush=True)
    scan_start = time.perf_counter()
    train_raw = extract_selected_from_npz(npz_path, "train_images.npy", extract_ids)
    train_scan_seconds = time.perf_counter() - scan_start
    train_label_by_index = {idx: int(train_labels[idx]) for idx in extract_ids}
    support_images: dict[int, list[np.ndarray]] = {c: [train_raw[i] for i, label in train_label_by_index.items() if label == c and i in support_ids and support_ids[i] == c] for c in LABELS}
    if any(not support_images[c] for c in LABELS):
        raise ValueError({c: len(support_images[c]) for c in LABELS})
    class5_indices = [idx for idx, label in support_ids.items() if label == INCOMING]
    if len(class5_indices) != 3:
        raise ValueError(f"Expected selected 3-image class-5 Herding support set, found {len(class5_indices)}")
    class5_images = [train_raw[i] for i in class5_indices]

    transform = load_image_transform()
    val_indices = set(val_df.sample_index.astype(int).tolist())
    val_raw = extract_selected_from_npz(npz_path, "val_images.npy", val_indices)
    val_images = [val_raw[i] for i in val_df.sample_index.astype(int)]
    test_images_array = np.load(RARE / "data/cache/pathmnist_224_12629854322_1785174475605311200/test_images.npy", mmap_mode="r")
    test_images = [test_images_array[int(i)] for i in test_df.sample_index.astype(int)]

    base_model, checkpoint_payload = load_model(CKPT, RARE)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    checkpoint_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    initial_prototypes = class_prototypes(base_model, support_images, transform)
    # Baseline: class 5 is represented by the fixed, selected support prototype, before gradient adaptation.
    base_val_pred, _ = predict(base_model, val_images, support_images, transform)
    base_test_pred, base_test_scores = predict(base_model, test_images, support_images, transform)
    baseline_metrics = metric_pack(test_targets, base_test_pred)
    old_mask = np.isin(test_targets, BASE)
    baseline_old_accuracy = float(np.mean(np.asarray(base_test_pred)[old_mask] == np.asarray(test_targets)[old_mask]))

    # Correct per-example Fisher on 200 balanced old-task train images.
    fisher_images = [train_raw[i] for i in fisher_ids]
    fisher_labels = [train_label_by_index[i] for i in fisher_ids]
    fisher_model, _ = load_model(CKPT, RARE)
    old_only_prototypes = torch.stack([initial_prototypes[LABELS.index(c)] for c in BASE])
    fisher_start = time.perf_counter()
    fisher, raw_fisher, anchor, fisher_info = estimate_fisher(fisher_model, fisher_images, fisher_labels, old_only_prototypes, transform)
    fisher_seconds = time.perf_counter() - fisher_start
    fisher_model.cpu(); del fisher_model
    torch.save({"fisher_raw": raw_fisher, "fisher_normalized": fisher, "anchor": anchor, "metadata": fisher_info}, OUT / "fisher_state.pt")

    # Build one fixed class-balanced 5-per-class replay buffer by herding 50 old-task candidates.
    candidate_images = [train_raw[i] for c in BASE for i in class_candidates[c]]
    candidate_emb = batch_embeddings(base_model, candidate_images, transform)
    replay_images, replay_labels, replay_ids = [], [], []
    offset = 0
    for c in BASE:
        ids = class_candidates[c]
        emb = candidate_emb[offset:offset + len(ids)]
        offset += len(ids)
        target = emb.mean(0); chosen=[]; remaining=set(range(len(ids))); running=torch.zeros_like(target)
        for step in range(5):
            best=min(remaining, key=lambda i:(torch.linalg.vector_norm((running+emb[i])/(step+1)-target).item(), i))
            chosen.append(best); remaining.remove(best); running += emb[best]
        for j in chosen:
            replay_ids.append({"class_id": c, "sample_index": int(ids[j]), "selection": "herding"})
            replay_images.append(train_raw[ids[j]]); replay_labels.append(c)
    pd.DataFrame(replay_ids).to_csv(OUT / "replay_buffer_manifest.csv", index=False)
    torch.save({"images_uint8": replay_images, "labels": replay_labels, "class_ids": BASE, "per_class_capacity": 5}, OUT / "replay_buffer.pt")

    # Tune each EWC variant using validation macro F1 only; test set remains untouched.
    lambda_candidates = [0.1, 1.0, 10.0, 100.0]
    lambda_selection = {}
    for method in ("ewc", "ewc_replay"):
        trials = []
        for lam in lambda_candidates:
            tuned, _, seconds = adapt(base_state, class5_images, replay_images, replay_labels,
                                      old_only_prototypes, fisher, anchor, method, lam,
                                      transform, args.epochs, 1e-5, SEED)
            pred, _ = predict(tuned, val_images, support_images, transform)
            pack = metric_pack(val_targets, pred)
            trials.append({"lambda": lam, "validation_macro_f1": pack["macro_f1"],
                           "validation_balanced_accuracy": pack["balanced_accuracy"], "seconds": seconds})
            del tuned
        best = sorted(trials, key=lambda row: (row["validation_macro_f1"], row["validation_balanced_accuracy"], -row["lambda"]), reverse=True)[0]
        lambda_selection[method] = {"selected_lambda": best["lambda"], "selection_metric": "validation macro F1; balanced accuracy tie-break", "trials": trials}
        print(f"Selected lambda for {method}: {best['lambda']} (validation macro F1 {best['validation_macro_f1']:.4f})", flush=True)

    method_lambdas = {"naive": 0.0, "ewc": lambda_selection["ewc"]["selected_lambda"],
                      "replay": 0.0, "ewc_replay": lambda_selection["ewc_replay"]["selected_lambda"]}
    all_results = {}; pred_rows = []; val_pred_rows = []; runtime = {}
    for method in METHODS:
        model, history, elapsed = adapt(base_state, class5_images, replay_images, replay_labels,
                                        old_only_prototypes, fisher, anchor, method, method_lambdas[method],
                                        transform, args.epochs, 1e-5, SEED)
        val_pred, _ = predict(model, val_images, support_images, transform)
        test_pred, test_scores = predict(model, test_images, support_images, transform)
        metrics = metric_pack(test_targets, test_pred)
        metrics["old_class_accuracy_before"] = baseline_old_accuracy
        metrics["forgetting"] = baseline_old_accuracy - metrics["old_class_accuracy"]
        metrics["validation"] = metric_pack(val_targets, val_pred)
        metrics["lambda_ewc"] = method_lambdas[method]
        metrics["epochs"] = args.epochs
        metrics["adaptation_seconds"] = elapsed
        metrics["final_loss"] = history[-1]
        all_results[method] = metrics
        runtime[method] = elapsed
        for row, truth, pred, score in zip(test_df.itertuples(index=False), test_targets, test_pred, test_scores):
            pred_rows.append({"method": method, "sample_id": row.sample_id, "sample_index": int(row.sample_index),
                              "true_class_id": int(truth), "predicted_class_id": int(pred), "distance_scores_json": json.dumps(score)})
        for row, truth, pred in zip(val_df.itertuples(index=False), val_targets, val_pred):
            val_pred_rows.append({"method": method, "sample_id": row.sample_id, "true_class_id": int(truth), "predicted_class_id": int(pred)})
        model.cpu(); del model
        print(f"Completed {DISPLAY[method]}: BA={metrics['balanced_accuracy']:.4f}; old={metrics['old_class_accuracy']:.4f}; class5 recall={metrics['class5_recall']:.4f}", flush=True)

    for row, truth, pred, score in zip(test_df.itertuples(index=False), test_targets, base_test_pred, base_test_scores):
        pred_rows.append({"method": "pre_adaptation", "sample_id": row.sample_id, "sample_index": int(row.sample_index),
                          "true_class_id": int(truth), "predicted_class_id": int(pred), "distance_scores_json": json.dumps(score)})
    pd.DataFrame(pred_rows).to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame(val_pred_rows).to_csv(OUT / "validation_predictions.csv", index=False)

    # Paired stratified bootstrap over the fixed six-class test set.
    boot_rng = np.random.default_rng(SEED)
    boot = {method: {key: [] for key in ("accuracy", "balanced_accuracy", "macro_f1", "old_class_accuracy", "class5_recall", "forgetting")} for method in all_results}
    baseline_old_boot = []
    y = np.asarray(test_targets)
    by_class = {c: np.flatnonzero(y == c) for c in LABELS}
    for _ in range(1000):
        sample_idx = np.concatenate([boot_rng.choice(by_class[c], size=len(by_class[c]), replace=True) for c in LABELS])
        base_old = float(np.mean(np.asarray(base_test_pred)[sample_idx][np.isin(y[sample_idx], BASE)] == y[sample_idx][np.isin(y[sample_idx], BASE)]))
        baseline_old_boot.append(base_old)
        for method in all_results:
            yh = np.asarray([r["predicted_class_id"] for r in pred_rows if r["method"] == method])
            pack = metric_pack(y[sample_idx], yh[sample_idx])
            for key in boot[method]:
                if key != "forgetting": boot[method][key].append(pack[key])
            boot[method]["forgetting"].append(base_old - pack["old_class_accuracy"])
    intervals = {m: {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in vals.items()} for m, vals in boot.items()}
    baseline_old_ci = [float(np.quantile(baseline_old_boot, .025)), float(np.quantile(baseline_old_boot, .975))]
    for method, metrics in all_results.items(): metrics["bootstrap_95ci"] = intervals[method]
    payload = {
        "protocol": "single incoming class 5; fixed 3 Herding supports; five base classes; 5 exemplar/class fixed replay; 200 balanced old-task samples for per-example Fisher; CPU; one controlled seed",
        "checkpoint": str(CKPT), "checkpoint_sha256": checkpoint_sha,
        "checkpoint_config": checkpoint_payload["config"], "base_classes": BASE, "incoming_class": INCOMING,
        "test_classes": LABELS, "test_images": len(test_df), "test_images_per_class": int(test_df.class_id.value_counts().iloc[0]),
        "validation_images": len(val_df), "validation_images_per_class": int(val_df.class_id.value_counts().iloc[0]),
        "selected_support_ids": [f"train_{i}" for i in class5_indices],
        "fisher": {**fisher_info, "seconds": fisher_seconds, "balanced_per_class": int(args.fisher_samples // len(BASE)), "storage": "fisher_state.pt"},
        "lambda_selection": lambda_selection,
        "replay_buffer": {"images": len(replay_images), "per_class": 5, "selection": "deterministic herding from 50 train candidates/class", "manifest": "replay_buffer_manifest.csv"},
        "baseline": baseline_metrics,
        "baseline_old_class_accuracy": baseline_old_accuracy,
        "baseline_old_class_accuracy_bootstrap_95ci": baseline_old_ci,
        "methods": {m: {"display_name": DISPLAY[m], **all_results[m]} for m in METHODS},
        "runtime": {"train_scan_seconds": train_scan_seconds, "fisher_seconds": fisher_seconds, "total_seconds": time.perf_counter()-start_total, "adaptation_seconds_by_method": runtime},
        "limitations": ["One random seed was run; confidence intervals describe test-sample bootstrap uncertainty, not between-seed variability.", "Class 5 is represented by the currently selected three Herding supports.", "Prototype classification is used consistently for pre/post evaluation because the model emits embeddings rather than a fixed linear classifier."],
    }
    (OUT / "continual_metrics_600.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame([{"method": DISPLAY[m], "old_accuracy_before": baseline_old_accuracy,
                   "old_accuracy_after": all_results[m]["old_class_accuracy"], "forgetting": all_results[m]["forgetting"],
                   "class5_precision": all_results[m]["class5_precision"], "class5_recall": all_results[m]["class5_recall"],
                   "accuracy": all_results[m]["accuracy"], "balanced_accuracy": all_results[m]["balanced_accuracy"],
                   "macro_f1": all_results[m]["macro_f1"], "n_test": all_results[m]["n"],
                   "adaptation_seconds": all_results[m]["adaptation_seconds"]} for m in METHODS]).to_csv(OUT / "continual_summary.csv", index=False)
    (OUT / "REPORT.md").write_text(render_report(payload), encoding="utf-8")
    latest_metrics_path = ROOT / "dashboard/data/raresight_continual_metrics.json"
    latest_metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    module_summary_path = ROOT / "dashboard/data/raresight_module_evaluation.json"
    if module_summary_path.is_file():
        module_summary = json.loads(module_summary_path.read_text(encoding="utf-8"))
        module_summary["continual_smoke_test"] = module_summary.get("continual", {})
        module_summary["continual"] = payload
        module_summary_path.write_text(json.dumps(module_summary, indent=2), encoding="utf-8")
    make_plots(payload)
    print(f"Saved metrics to {OUT / 'continual_metrics_600.json'}", flush=True)


def render_report(payload: dict) -> str:
    rows = ["# Continual learning: class-5 incremental update", "", f"Checkpoint: `{payload['checkpoint']}` (SHA256 `{payload['checkpoint_sha256']}`)",
            f"Test: **{payload['test_images']}** balanced independent images ({payload['test_images_per_class']} per class: {payload['test_classes']}). Validation: {payload['validation_images']} images.",
            f"Supports: {len(payload['selected_support_ids'])} fixed class-5 Herding images. Fisher: {payload['fisher']['sample_count']} old training images, {payload['fisher']['seconds']:.1f}s. Replay: 5 herded train examples per original class.", "",
            "| Method | Old accuracy before | Old accuracy after | Forgetting | Class-5 precision / recall | Balanced accuracy | Macro F1 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for key, data in payload["methods"].items():
        ci_map = data.get("bootstrap_95ci", {})
        def fmt(value, key_name, signed=False):
            ci_value = ci_map.get(key_name)
            point = f"{value:+.3f}" if signed else f"{value:.3f}"
            return point if not ci_value else f"{point} ({ci_value[0]:.3f}–{ci_value[1]:.3f})"
        rows.append(f"| {data['display_name']} | {data['old_class_accuracy_before']:.3f} | {fmt(data['old_class_accuracy'], 'old_class_accuracy')} | {fmt(data['forgetting'], 'forgetting', True)} | {fmt(data['class5_precision'], 'class5_precision')} / {fmt(data['class5_recall'], 'class5_recall')} | {fmt(data['balanced_accuracy'], 'balanced_accuracy')} | {fmt(data['macro_f1'], 'macro_f1')} |")
    rows += ["", "## Per-class accuracy / recall", "", "| Method | " + " | ".join(map(str, payload["test_classes"])) + " |", "|---|" + "---:|"*len(payload["test_classes"])]
    for _, data in payload["methods"].items(): rows.append("| " + data["display_name"] + " | " + " | ".join(f"{data['per_class'][str(c)]['recall']:.3f}" for c in payload["test_classes"]) + " |")
    rows += ["", "## Old-task retention with a five-class decision", "", "This isolates representation forgetting from class-5 competing for predictions. The primary table above reports old test cases under the full six-class decision.", "", "| Method | Old-task accuracy before | Old-task accuracy after (5-way) | Old-task forgetting (5-way) |", "|---|---:|---:|---:|"]
    for _, data in payload["methods"].items():
        old_ci = data.get("old_task_forgetting_5way_bootstrap_95ci")
        interval = f" ({old_ci[0]:.3f}–{old_ci[1]:.3f})" if old_ci else ""
        rows.append(f"| {data['display_name']} | {data['old_class_accuracy_before']:.3f} | {data['old_task_accuracy_5way']:.3f} | {data['old_task_forgetting_5way']:+.3f}{interval} |")
    m = payload["methods"]
    naive_forgetting = m["naive"]["forgetting"]
    ewc_reduces = m["ewc"]["forgetting"] < naive_forgetting
    replay_reduces = m["replay"]["forgetting"] < naive_forgetting
    combo = m["ewc_replay"]; replay = m["replay"]
    best = max(payload["methods"], key=lambda key: (m[key]["balanced_accuracy"], m[key]["macro_f1"]))
    rows += ["", "## Interpretation", "",
             f"- **Naive fine-tuning:** {'caused' if naive_forgetting > 0 else 'did not show'} measured old-class forgetting ({naive_forgetting:+.3f}).",
             f"- **EWC:** {'reduced' if ewc_reduces else 'did not reduce'} forgetting versus naive fine-tuning ({m['ewc']['forgetting']:+.3f} vs {naive_forgetting:+.3f}); class-5 recall was {m['ewc']['class5_recall']:.3f}.",
             f"- **Replay:** {'reduced' if replay_reduces else 'did not reduce'} forgetting versus naive fine-tuning ({m['replay']['forgetting']:+.3f}); class-5 recall was {m['replay']['class5_recall']:.3f}.",
             f"- **EWC + replay versus replay:** balanced accuracy {combo['balanced_accuracy']:.3f} vs {replay['balanced_accuracy']:.3f}; old-class accuracy {combo['old_class_accuracy']:.3f} vs {replay['old_class_accuracy']:.3f}; class-5 recall {combo['class5_recall']:.3f} vs {replay['class5_recall']:.3f}.",
             f"- **Best overall balance by six-class balanced accuracy (macro F1 tie-break):** {m[best]['display_name']} (BA {m[best]['balanced_accuracy']:.3f}, old accuracy {m[best]['old_class_accuracy']:.3f}, class-5 recall {m[best]['class5_recall']:.3f}).",
             "", "The comparison uses the same checkpoint, fixed support images, replay samples, and held-out test images. EWC strengths were chosen by validation macro F1 only. Bootstrap intervals describe test-sample uncertainty, not between-seed uncertainty.", "", "## Limitations", ""]
    rows.extend(f"- {text}" for text in payload["limitations"])
    return "\n".join(rows) + "\n"


def make_plots(payload: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    target = OUT / "figures"
    target.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#E5DED5", "grid.color": "#E5DED5", "figure.facecolor": "white"})
    order = list(METHODS)
    names = [DISPLAY[m] for m in order]
    palette = ["#81738E", "#B98287", "#7894A8", "#D8CBB8"]
    metrics = payload["methods"]
    forgetting = [metrics[m]["old_task_forgetting_5way"] for m in order]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    bars = ax.bar(names, forgetting, color=palette)
    ax.axhline(0, color="#393943", linewidth=1)
    ax.set_ylabel("Old-task accuracy change (positive = forgetting)")
    ax.set_title("Five-class old-task forgetting after class-5 addition", loc="left", weight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    for bar, value in zip(bars, forgetting):
        ax.annotate(f"{value:+.1%}", (bar.get_x()+bar.get_width()/2, value), xytext=(0, 5 if value >= 0 else -15), textcoords="offset points", ha="center")
    fig.savefig(target / "continual_forgetting_comparison.png", dpi=220, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6), constrained_layout=True)
    for method, name, color in zip(order, names, palette):
        old = metrics[method]["old_task_accuracy_5way"]
        rec = metrics[method]["class5_recall"]
        ax.scatter(old, rec, s=100, color=color, label=name)
        ax.annotate(name, (old, rec), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}")); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlabel("Old-task accuracy after adaptation (five-way)"); ax.set_ylabel("Class-5 recall (six-way)")
    ax.set_title("Stability versus class-5 acquisition", loc="left", weight="bold")
    ax.legend(frameon=False, loc="best")
    fig.savefig(target / "continual_retention_vs_class5_recall.png", dpi=220, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
