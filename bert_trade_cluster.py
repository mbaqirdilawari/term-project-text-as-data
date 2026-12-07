# Clustering the contextual meanings of "trade"

import re
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

trade_pattern = re.compile(r"\b(trade|trades|traded|trading)\b", re.IGNORECASE)


def trade_is_last_word(context):
    words = context.split()
    position = 0
    for j, w in enumerate(words):
        if trade_pattern.search(w):
            position = j
            break
    return position == len(words) - 1


# Loading the embeddings
with open(Path("data") / "trade_embeddings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

embeddings = np.array(data["embeddings"])
metadata = data["metadata"]
print(f"Loaded {len(embeddings)} 'trade' embeddings. Shape: {embeddings.shape}\n")

# Choosing k with the silhouette score
k_range = range(2, 8)
sil_scores = []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)
    sil_scores.append(silhouette_score(embeddings, labels))
    print(f"  k={k}: silhouette={sil_scores[-1]:.3f}")

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), sil_scores, "ro-")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Choosing the number of clusters for 'trade' embeddings")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("trade_cluster_selection.png", dpi=150, bbox_inches="tight")
plt.show()

K = list(k_range)[np.argmax(sil_scores)]
print(f"\nBest k by silhouette: {K}")

# Final clustering
km = KMeans(n_clusters=K, random_state=42, n_init=10)
cluster_labels = km.fit_predict(embeddings)

print(f"\nCluster sizes (k={K}):")
for c in range(K):
    print(f"  Cluster {c}: {(cluster_labels == c).sum()} contexts")

# PCA picture of the clusters
pca = PCA(n_components=2)
reduced = pca.fit_transform(embeddings)

plt.figure(figsize=(10, 8))
cmap = plt.cm.Set2
for c in range(K):
    mask = cluster_labels == c
    plt.scatter(
        reduced[mask, 0],
        reduced[mask, 1],
        c=[cmap(c)],
        s=15,
        alpha=0.5,
        label=f"Cluster {c} (n={mask.sum()})",
        edgecolors="black",
        linewidths=0.1,
    )
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
plt.title(f"Contextual embeddings of 'trade' (k={K})")
plt.legend()
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("trade_embeddings_pca.png", dpi=150, bbox_inches="tight")
plt.show()

# Distinctive words per cluster (TF-IDF, cluster versus the rest)
contexts = [m["context"] for m in metadata]
vectorizer = TfidfVectorizer(
    min_df=5, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b"
)
tfidf_matrix = vectorizer.fit_transform(contexts)
feature_names = np.array(vectorizer.get_feature_names_out())

# Places found by the fine-tuned spaCy model
with open(Path("data") / "trade_places_tuned.json", "r", encoding="utf-8") as f:
    tuned_places = json.load(f)
place_occ = set(p["occ_index"] for p in tuned_places)

random.seed(42)
for c in range(K):
    in_cluster = cluster_labels == c
    out_cluster = cluster_labels != c
    indices = [i for i in range(len(metadata)) if cluster_labels[i] == c]

    print("\n" + "=" * 70)
    print(f"CLUSTER {c}: {len(indices)} contexts")
    print("=" * 70)

    mean_in = tfidf_matrix[in_cluster].mean(axis=0).A1
    mean_out = tfidf_matrix[out_cluster].mean(axis=0).A1
    diff = mean_in - mean_out
    top_idx = diff.argsort()[-15:][::-1]
    print("Distinctive words: " + ", ".join(feature_names[top_idx]))

    forms = Counter(metadata[i]["match"] for i in indices)
    print("Word forms: " + ", ".join(f"{w} {n}" for w, n in forms.most_common()))

    docs = Counter(metadata[i]["filename"] for i in indices)
    print("Top documents: " + ", ".join(f"{d} {n}" for d, n in docs.most_common(5)))

    with_place = sum(1 for i in indices if metadata[i]["occ_index"] in place_occ)
    print(f"Contexts with a place (tuned spaCy): {with_place / len(indices):.1%}")

    last_word = sum(1 for i in indices if trade_is_last_word(metadata[i]["context"]))
    print(f"Contexts where 'trade' is the last word: {last_word / len(indices):.1%}")

    print("\nRandom examples:")
    for i in random.sample(indices, min(8, len(indices))):
        print(f"  [{metadata[i]['filename']}] ...{metadata[i]['context']}...")

# Borderline cases: distance to the nearest versus second-nearest centroid
centroids = km.cluster_centers_
distances = np.array(
    [[np.linalg.norm(emb - centroid) for centroid in centroids] for emb in embeddings]
)
sorted_distances = np.sort(distances, axis=1)
ambiguity = sorted_distances[:, 1] - sorted_distances[:, 0]
closest_two = np.argsort(distances, axis=1)[:, :2]

print("\n" + "=" * 70)
print("MOST AMBIGUOUS USES (between two clusters)")
print("=" * 70)
for idx in np.argsort(ambiguity)[:10]:
    c1, c2 = closest_two[idx]
    print(
        f"\nAssigned to {cluster_labels[idx]}, torn between {c1} and {c2} (gap {ambiguity[idx]:.4f})"
    )
    print(f"  [{metadata[idx]['filename']}] ...{metadata[idx]['context']}...")

print("\n" + "=" * 70)
print("MOST CLEAR-CUT USES")
print("=" * 70)
for idx in np.argsort(ambiguity)[-5:][::-1]:
    print(f"\nCluster {cluster_labels[idx]} (gap {ambiguity[idx]:.4f})")
    print(f"  [{metadata[idx]['filename']}] ...{metadata[idx]['context']}...")

# Saving
output = [
    {
        "occ_index": metadata[i]["occ_index"],
        "cluster": int(cluster_labels[i]),
        "ambiguity": float(ambiguity[i]),
    }
    for i in range(len(metadata))
]
with open(Path("data") / "trade_clusters.json", "w", encoding="utf-8") as f:
    json.dump({"K": K, "clusters": output}, f, indent=2)

print(
    "\nSaved data/trade_clusters.json, trade_cluster_selection.png and trade_embeddings_pca.png"
)
