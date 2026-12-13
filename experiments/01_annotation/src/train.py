import json
import random
from contextlib import nullcontext
from pathlib import Path
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from evaluate import evaluate

from raresight.data.datasets import PathMNISTDataset
from raresight.data.preprocessing import get_transform
from raresight.models.episodic_sampler import sample_episode
from raresight.models.embedding_generator import EmbeddingGenerator
from raresight.models.proto_net import prototypical_forward


CONFIG = {
    "backbone": "efficientnet_b3",
    "embed_dim": 128,
    "k_shot": 5,
    "q_query": 15,
    "episodes_per_epoch": 100,
    "val_episodes": 50,
    "n_epochs": 30,
    "lr_head": 1e-3,
    "lr_backbone": 1e-5,
    "unfreeze_epoch": 5,
    "grad_clip": 1.0,
}

VALIDATION_EPISODE_SEED = 31415

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_manifest_class_index(manifest_path):
    manifest = pd.read_csv(manifest_path)
    class_index = {int(class_id): group["sample_index"].astype(int).tolist() for class_id, group in manifest.groupby("class_id")}
    return class_index, sorted(class_index)


def calculate_metrics(true_labels, pred_labels, class_ids):
    recalls = recall_score(true_labels, pred_labels, labels=class_ids, average=None, zero_division=0)

    return {
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, pred_labels)),
        "macro_f1": float(f1_score(true_labels, pred_labels, labels=class_ids, average="macro", zero_division=0)),
        "per_class_recall": {int(class_id): float(value) for class_id, value in zip(class_ids, recalls)},
        "confusion_matrix": confusion_matrix(true_labels, pred_labels, labels=class_ids),
        "class_labels": [int(class_id) for class_id in class_ids],
    }


def log_metrics(prefix, metrics, epoch):
    mlflow.log_metric(f"{prefix}_balanced_accuracy", metrics["balanced_accuracy"], step=epoch)
    mlflow.log_metric(f"{prefix}_macro_f1", metrics["macro_f1"], step=epoch)
    mlflow.log_metrics({f"{prefix}_recall_class_{class_id}": value for class_id, value in metrics["per_class_recall"].items()}, step=epoch)

def train(train_manifest, val_manifest, save_path, seed=42, config=None, log_mlflow=True):
    run_config = {**CONFIG, **(config or {})}
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    train_dataset = PathMNISTDataset(split="train", transform=get_transform("path", "train"))
    val_dataset = PathMNISTDataset(split="val", transform=get_transform("path", "val"))

    train_class_index, train_classes = load_manifest_class_index(train_manifest)
    val_class_index, val_classes = load_manifest_class_index(val_manifest)
    n_way = len(train_classes)

    if train_classes != val_classes:
        raise ValueError(f"Train classes {train_classes} do not match validation classes {val_classes}.")

    run_config.update({
        "n_way": n_way,
        "training_seed": seed,
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "selected_classes": train_classes,
        "validation_episode_seed": VALIDATION_EPISODE_SEED,
    })

    print(f"Selected classes: {train_classes} | N-way: {n_way}")

    model = EmbeddingGenerator(run_config["backbone"], run_config["embed_dim"]).to(device)
    model.freeze_backbone()

    optimizer = torch.optim.Adam(model.projection.parameters(), lr=run_config["lr_head"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = -1.0
    train_rng = np.random.default_rng(seed)

    if log_mlflow:
        mlflow.set_experiment("/active-learning-training")
        run_context = mlflow.start_run(run_name=f"classes_{n_way}_{run_config['backbone']}_seed_{seed}")
    else:
        run_context = nullcontext()

    with run_context:
        if log_mlflow:
            mlflow.log_params({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in run_config.items()})
            mlflow.set_tags({"run_type": "active_learning_initial_training", "training_seed": str(seed), "selected_classes": ",".join(map(str, train_classes))})

        for epoch in range(run_config["n_epochs"]):
            if epoch == run_config["unfreeze_epoch"]:
                model.unfreeze_last_block()
                backbone_params = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]

                if backbone_params:
                    optimizer.add_param_group({"params": backbone_params, "lr": run_config["lr_backbone"]})

                print(f"Unfroze final backbone block at epoch {epoch + 1}.")

            model.train()
            epoch_losses = []
            train_true = []
            train_pred = []

            for _ in tqdm(range(run_config["episodes_per_epoch"]), desc=f"Epoch {epoch + 1}/{run_config['n_epochs']}"):
                support, query, labels, episode_classes = sample_episode(train_dataset, train_class_index, train_classes, n_way, run_config["k_shot"], run_config["q_query"], device, return_classes=True, rng=train_rng)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss, _, _, _, predictions = prototypical_forward(model, support, query, labels, n_way, run_config["k_shot"])

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), run_config["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                epoch_losses.append(loss.detach().item())
                local_true = labels.detach().cpu().numpy()
                local_pred = predictions.detach().cpu().numpy()
                train_true.extend(np.asarray(episode_classes)[local_true].tolist())
                train_pred.extend(np.asarray(episode_classes)[local_pred].tolist())

            train_loss = float(np.mean(epoch_losses))
            train_accuracy = float(np.mean(np.asarray(train_true) == np.asarray(train_pred)))
            train_metrics = calculate_metrics(train_true, train_pred, train_classes)

            val_accuracy, val_ci, val_metrics = evaluate(model=model, dataset=val_dataset, class_index=val_class_index, available_classes=val_classes, n_way=n_way, k_shot=run_config["k_shot"], q_query=run_config["q_query"], n_episodes=run_config["val_episodes"], device=device, seed=VALIDATION_EPISODE_SEED)

            val_metrics["balanced_accuracy"] = float(np.mean(list(val_metrics["per_class_recall"].values())))

            print(f"\n--- Epoch {epoch + 1}/{run_config['n_epochs']} ---")
            print(f"Train loss: {train_loss:.4f} | Accuracy: {train_accuracy:.4f} | Balanced accuracy: {train_metrics['balanced_accuracy']:.4f} | Macro F1: {train_metrics['macro_f1']:.4f}")
            print(f"Train per-class recall: {train_metrics['per_class_recall']}")
            print(f"Train confusion matrix:\n{train_metrics['confusion_matrix']}")
            print(f"Validation accuracy: {val_accuracy:.4f} ± {val_ci:.4f} | Balanced accuracy: {val_metrics['balanced_accuracy']:.4f} | Macro F1: {val_metrics['macro_f1']:.4f}")
            print(f"Validation per-class recall: {val_metrics['per_class_recall']}")
            print(f"Validation confusion matrix:\n{val_metrics['confusion_matrix']}")

            if log_mlflow:
                mlflow.log_metrics({"train_loss": train_loss, "train_accuracy": train_accuracy, "train_balanced_accuracy": train_metrics["balanced_accuracy"], "train_macro_f1": train_metrics["macro_f1"], "val_accuracy": float(val_accuracy), "val_ci_half_width": float(val_ci), "val_balanced_accuracy": val_metrics["balanced_accuracy"], "val_macro_f1": val_metrics["macro_f1"]}, step=epoch)
                log_metrics("train", train_metrics, epoch)
                log_metrics("val", val_metrics, epoch)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = float(val_accuracy)
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "config": run_config,
                    "selected_classes": train_classes,
                    "train_manifest": str(train_manifest),
                    "val_manifest": str(val_manifest),
                    "epoch": epoch + 1,
                    "best_val_accuracy": best_val_accuracy,
                    "training_seed": seed,
                    "validation_episode_seed": VALIDATION_EPISODE_SEED,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                }
                torch.save(checkpoint, save_path)
                print(f"Saved best checkpoint: {save_path} | Validation accuracy: {best_val_accuracy:.4f}")

        if log_mlflow:
            mlflow.log_artifact(str(save_path), artifact_path="checkpoints")

    return str(save_path)


if __name__ == "__main__":
    train(train_manifest="results/manifests/classes_3/train.csv", val_manifest="results/manifests/classes_3/val.csv", save_path="experiments/01_active_learning/results/models/classes_3.pt", seed=42)
