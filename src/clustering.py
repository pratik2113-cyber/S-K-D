"""
clustering.py  (Unit IV)
K-Means with the Elbow Method, cluster profiles, and hierarchical clustering
with a dendrogram. The career target is NEVER used here.
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src import preprocessing as pp

RANDOM_STATE = 42
K_RANGE = list(range(2, 11))
HIER_SAMPLE = 400      # hierarchical clustering is slow on 50,000 rows -> use a sample


def nice(name):
    return name.replace("_", " ")


def find_elbow(ks, inertias):
    """Elbow = point farthest from the straight line joining the first and last point."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(inertias) - min(inertias)) / (max(inertias) - min(inertias))
    # line from (0, y[0]) to (1, y[-1]); distance of each point to that line
    distance = np.abs((y[-1] - y[0]) * x - (1 - 0) * (y - y[0])) / np.hypot(y[-1] - y[0], 1)
    return int(ks[int(np.argmax(distance))])


def describe_cluster(z_row, share):
    """Plain-English description built only from the cluster averages."""
    avg = z_row.mean()
    if avg >= 0.3:
        level, title = "above", "Higher-profile group"
    elif avg <= -0.3:
        level, title = "below", "Developing-profile group"
    else:
        level, title = "close to", "Mid-range group"
    high = z_row[z_row >= 0.3].sort_values(ascending=False).index[:3]
    low = z_row[z_row <= -0.3].sort_values().index[:3]
    text = f"{share:.0%} of students; overall {level} the dataset average."
    if len(high):
        text += " Higher than average in: " + ", ".join(nice(h) for h in high) + "."
    if len(low):
        text += " Lower than average in: " + ", ".join(nice(l) for l in low) + "."
    return title, text


def plot_skill_distributions(df):
    feats = pp.CLUSTER_FEATURES
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), feats):
        if df[col].nunique() <= 12:
            counts = df[col].value_counts().sort_index()
            ax.bar(counts.index.astype(str), counts.values, color=pp.PALETTE[0])
        else:
            ax.hist(df[col], bins=25, color=pp.PALETTE[0])
        ax.set_title(nice(col), fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle("Distribution of skill and profile columns", fontsize=13)
    pp.save_figure(fig, "skill_distribution.png")


def run(df):
    X, prep = pp.get_cluster_matrix(df)
    feats = pp.CLUSTER_FEATURES
    rng = np.random.RandomState(RANDOM_STATE)

    plot_skill_distributions(df)

    # ---------------- Elbow method
    sil_idx = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    inertias, silhouettes = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X[sil_idx], km.labels_[sil_idx])))
    best_k = find_elbow(K_RANGE, inertias)
    print(f"  Elbow method chose k = {best_k}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(K_RANGE, inertias, "o-", color=pp.PALETTE[0])
    axes[0].axvline(best_k, color=pp.PALETTE[4], ls="--")
    axes[0].set_title(f"Elbow method (chosen k = {best_k})")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster sum of squares)")
    axes[1].plot(K_RANGE, silhouettes, "o-", color=pp.PALETTE[2])
    axes[1].set_title("Silhouette score (extra check)")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette")
    pp.save_figure(fig, "elbow.png")

    # ---------------- Final K-Means
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)
    labels, order = pp.rank_labels(km.labels_, X)         # cluster 0 = lowest average level
    centers = km.cluster_centers_[order]
    joblib.dump({"prep": prep, "centers": centers, "features": feats},
                os.path.join(pp.MODELS_DIR, "kmeans.joblib"))

    data = df[feats].copy()
    data["Cluster"] = labels + 1
    means = data.groupby("Cluster")[feats].mean()
    z = (means - df[feats].mean()) / df[feats].std()
    sizes = data["Cluster"].value_counts().sort_index()

    clusters = []
    for c in means.index:
        share = float(sizes[c] / len(df))
        title, text = describe_cluster(z.loc[c], share)
        row = {"id": int(c), "title": title, "description": text, "size": int(sizes[c]),
               "share": share, "means": {f: round(float(means.loc[c, f]), 2) for f in feats},
               "z": {f: round(float(z.loc[c, f]), 2) for f in feats}}
        if "Placement_Status" in df.columns:    # shown only AFTER clustering, never used by it
            row["placed_rate"] = float((df.loc[labels == c - 1, "Placement_Status"] == "Placed").mean())
        clusters.append(row)

    # ---------------- Cluster plots
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    plot_idx = rng.choice(len(X), size=min(6000, len(X)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(best_k):
        pts = coords[plot_idx][labels[plot_idx] == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.5, color=pp.PALETTE[c % 10],
                   label=f"Cluster {c + 1}")
    cen = pca.transform(centers)
    ax.scatter(cen[:, 0], cen[:, 1], s=180, marker="X", color="black", edgecolor="white")
    ax.set_xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
    ax.set_title("K-Means clusters (2-D PCA view, X = cluster centre)")
    ax.legend(markerscale=2)
    pp.save_figure(fig, "cluster_plot.png")

    fig, ax = plt.subplots(figsize=(10, 4 + 0.4 * best_k))
    heat = z.copy()
    heat.index = [f"Cluster {i}" for i in heat.index]
    heat.columns = [nice(c) for c in heat.columns]
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                cbar_kws={"label": "Std. deviations from dataset average"})
    ax.set_title("Cluster profiles: how each cluster differs from the average student")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    pp.save_figure(fig, "cluster_profiles.png")

    # ---------------- Hierarchical clustering on a random sample
    idx = rng.choice(len(X), size=min(HIER_SAMPLE, len(X)), replace=False)
    Xs = X[idx]
    Z = linkage(Xs, method="ward")
    cut = (Z[-best_k, 2] + Z[-(best_k - 1), 2]) / 2        # height that gives k clusters
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8,
               show_contracted=True, color_threshold=cut, ax=ax)
    ax.axhline(cut, color="black", ls="--", lw=1)
    ax.set_title(f"Dendrogram (Ward linkage, random sample of {len(Xs)} students, "
                 f"dashed line = {best_k} clusters)")
    ax.set_xlabel("Merged groups (number of students in brackets)")
    ax.set_ylabel("Distance")
    pp.save_figure(fig, "dendrogram.png")

    agg_raw = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(Xs)
    agg_labels, _ = pp.rank_labels(agg_raw, Xs)
    ari = float(adjusted_rand_score(labels[idx], agg_labels))
    hier = df[feats].iloc[idx].copy()
    hier["Cluster"] = agg_labels + 1
    hier_means = hier.groupby("Cluster")[feats].mean()
    hier_sizes = hier["Cluster"].value_counts().sort_index()
    hierarchical = {
        "sample_size": int(len(Xs)), "linkage": "ward", "n_clusters": best_k,
        "agreement_with_kmeans": ari,
        "clusters": [{"id": int(c), "size": int(hier_sizes[c]),
                      "means": {f: round(float(hier_means.loc[c, f]), 2) for f in feats}}
                     for c in hier_means.index],
    }

    out = {"features": feats, "k_range": K_RANGE, "inertias": inertias, "silhouettes": silhouettes,
           "best_k": best_k, "clusters": clusters, "hierarchical": hierarchical,
           "overall_means": {f: round(float(df[f].mean()), 2) for f in feats}}
    pp.save_json(out, "clusters.json")
    return out
