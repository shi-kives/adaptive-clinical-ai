from collections import Counter
from pathlib import Path
import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

current_dir = Path(__file__).resolve().parents
ROOT = current_dir[3]

DS_PATH = ROOT / "data" / "pathmnist_224.npz"
EMB_DIR = ROOT / "experiments" / "04_split_quality" / "results" / "artifacts"

EMB_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 9
BATCH_SIZE = 32

def class_composition(labels):
    labels = np.asarray(labels).ravel()

    if len(labels) == 0:
        raise ValueError("Labels cannot be empty.")

    if np.any((labels < 0) | (labels >= NUM_CLASSES)):
        raise ValueError("Labels must be between 0 and 8.")

    counts = Counter(labels.tolist())

    class_distribution = {cls: counts.get(cls, 0) for cls in range(NUM_CLASSES)}
    class_shares = {key: round((value / len(labels)) * 100, 2) for key, value in class_distribution.items()}

    print("class distribution: ", class_distribution)
    print("class shares (%): ", class_shares)

    return class_distribution, class_shares


def run_feature_extraction(images, labels, sample_ids=None, batch_size=BATCH_SIZE):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model("efficientnet_b3", pretrained=True, num_classes=0).to(device)
    model.eval()

    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    images = np.asarray(images)

    if images.ndim != 4:
        raise ValueError("Images must have shape (N, H, W, C) or (N, C, H, W).")

    images = images.float()

    dataset = TensorDataset(images)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_features = []

    with torch.no_grad():
        for (batch,) in dataloader:
            batch = batch.to(device)
            batch = torch.stack([transform(image.cpu()) for image in batch])
            batch = batch.to(device)
            features = model(batch)

            all_features.append(features.cpu())

    features = torch.cat(all_features, dim=0)

    labels = np.asarray(labels).ravel()

    if sample_ids is None:
        sample_ids = np.arange(len(images))

    if len(labels) != len(features) or len(sample_ids) != len(features):
        raise ValueError("Images, labels, and sample IDs must have matching lengths.")

    save_path = EMB_DIR / 'eb3_embeddings.pt'

    torch.save({
        "embeddings": features,
        "labels": torch.as_tensor(labels, dtype=torch.long),
        "feature_dim": features.shape[1],
        "num_samples": features.shape[0]
    }, save_path)

    print(f"extracted embeddings shape: {features.shape}")
    print(f"saved embeddings to: {save_path}")

    return features


def feature_space_composition(embeddings=None, labels=None):
    emb_path = Path(EMB_DIR / 'eb3_embeddings.pt')

    if not emb_path.exists():
        print("file not found!")
        return

    if embeddings is None or labels is None:
        saved_data = torch.load(emb_path, map_location="cpu", weights_only=False)
        embeddings = saved_data["embeddings"].numpy()
        labels = saved_data["labels"].numpy()

    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels).ravel()

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must have shape (N, D).")

    if len(embeddings) != len(labels):
        raise ValueError("Embeddings and labels must have matching lengths.")

    if len(labels) == 0:
        raise ValueError("Embeddings and labels cannot be empty.")

    # ---- 1. within-class feature dispersion ----
    num_classes = NUM_CLASSES
    num_features = embeddings.shape[1]

    class_sums = np.zeros((num_classes, num_features), dtype=np.float64)
    np.add.at(class_sums, labels, embeddings)

    class_counts = np.bincount(labels, minlength=num_classes)
    valid_classes = class_counts > 0

    centroids = np.full((num_classes, num_features), np.nan, dtype=np.float64)
    centroids[valid_classes] = class_sums[valid_classes] / class_counts[valid_classes, None]

    assigned_centroids = centroids[labels]

    distances = np.linalg.norm(embeddings - assigned_centroids, axis=1)

    class_dist_sums = np.bincount(labels, weights=distances, minlength=num_classes)

    mean_class_distances = np.full(num_classes, np.nan, dtype=np.float64)
    mean_class_distances[valid_classes] = class_dist_sums[valid_classes] / class_counts[valid_classes]

    # ---- 2. between class centroid distances ----
    pairwise_centroid_distances = np.full((num_classes, num_classes), np.nan, dtype=np.float64)

    valid_centroids = centroids[valid_classes]

    pairwise_centroid_distances[np.ix_(valid_classes, valid_classes)] = np.linalg.norm(valid_centroids[:, None, :] - valid_centroids[None, :, :], axis=2)

    # ---- 3. inter-class similarity ----
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids_norm = centroids / np.maximum(norms, 1e-12)

    pairwise_similarity = centroids_norm @ centroids_norm.T

    pairwise_similarity[~valid_classes, :] = np.nan
    pairwise_similarity[:, ~valid_classes] = np.nan

    print("Within-Class Feature Dispersion (avg distance of samples from centroid):\n ", mean_class_distances)
    print("Between Class Centroid Distances (distance between one class centroid to another):\n", pairwise_centroid_distances)
    print("Inter-Class Similarity (cosine similarity between centroids of one class and another):\n", pairwise_similarity)

    return mean_class_distances, pairwise_centroid_distances, pairwise_similarity


def run_visualizations(embeddings=None, labels=None):
    emb_path = Path(EMB_DIR / 'eb3_embeddings.pt')

    if embeddings is None or labels is None:
        if not emb_path.exists():
            print("file not found!")
            return

        saved_data = torch.load(emb_path, map_location="cpu", weights_only=False)
        embeddings = saved_data["embeddings"].numpy()
        labels = saved_data["labels"].numpy()

    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels).ravel()

    samples_per_class = 400
    rng = np.random.default_rng(42)

    sampled_indices = []

    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        n_select = min(samples_per_class, len(cls_indices))
        sampled_indices.append(rng.choice(cls_indices, size=n_select, replace=False))

    sampled_indices = np.concatenate(sampled_indices)

    sub_embeddings = embeddings[sampled_indices]
    sub_labels = labels[sampled_indices]

    pca_components = min(50, sub_embeddings.shape[0] - 1, sub_embeddings.shape[1])

    pca_features = PCA(n_components=pca_components, random_state=42).fit_transform(sub_embeddings)

    tsne_2d = TSNE(n_components=2, perplexity=min(30, len(pca_features) - 1), init="pca", learning_rate="auto", random_state=42).fit_transform(pca_features)

    umap_2d = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42).fit_transform(pca_features)

    classes = np.unique(sub_labels)
    cmap = plt.get_cmap("tab10")

    SAVE_PATH = ROOT / "experiments" / "04_split_quality" / "results" / "visualizations"
    SAVE_PATH.mkdir(parents=True, exist_ok=True)

    plots = [
        (tsne_2d, "t-SNE on EfficientNet-B3 Embeddings", SAVE_PATH / "eb3_tsne.png"),
        (umap_2d, "UMAP on EfficientNet-B3 Embeddings", SAVE_PATH / "eb3_umap.png"),
    ]

    for coords, title, filename in plots:
        fig, ax = plt.subplots(figsize=(10, 8))

        for i, cls in enumerate(classes):
            mask = sub_labels == cls
            ax.scatter(coords[mask, 0], coords[mask, 1], color=cmap(i), label=f"Class {cls}", s=12, alpha=0.75)

        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.legend(title="Classes", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"Visualizations saved to: {SAVE_PATH}")