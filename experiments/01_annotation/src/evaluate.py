
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from raresight.models.episodic_sampler import sample_episode
from raresight.models.proto_net import prototypical_forward


def evaluate(model, dataset, class_index, available_classes, n_way, k_shot, q_query, n_episodes, device, seed=42):
    rng = np.random.default_rng(seed)
    class_ids = sorted(available_classes)

    all_true = []
    all_pred = []
    episode_accuracies = []

    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for _ in range(n_episodes):
                support, query, labels, episode_classes = sample_episode(dataset, class_index, available_classes, n_way, k_shot, q_query, device, return_classes=True, rng=rng)

                _, accuracy, _, _, predictions = prototypical_forward(model, support, query, labels, n_way, k_shot)

                episode_accuracies.append(accuracy)

                local_true = labels.cpu().numpy()
                local_pred = predictions.cpu().numpy()
                episode_classes = np.asarray(episode_classes)

                all_true.extend(episode_classes[local_true].tolist())
                all_pred.extend(episode_classes[local_pred].tolist())

    finally:
        model.train(was_training)

    accuracy = float(np.mean(episode_accuracies))
    confidence_interval = float(1.96 * np.std(episode_accuracies, ddof=1) / np.sqrt(n_episodes)) if n_episodes > 1 else 0.0

    balanced_accuracy = balanced_accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, labels=class_ids, average="macro", zero_division=0)
    recalls = recall_score(all_true, all_pred, labels=class_ids, average=None, zero_division=0)
    precisions = precision_score(all_true, all_pred, labels=class_ids, average=None, zero_division=0)

    metrics = {
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1),
        "per_class_recall": {int(class_id): float(value) for class_id, value in zip(class_ids, recalls)},
        "per_class_precision": {int(class_id): float(value) for class_id, value in zip(class_ids, precisions)},
        "confusion_matrix": confusion_matrix(all_true, all_pred, labels=class_ids),
        "class_labels": class_ids,
    }

    return accuracy, confidence_interval, metrics
