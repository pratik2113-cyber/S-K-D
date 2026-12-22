"""
outliers.py  (Unit IV)
Finds unusual student profiles with Isolation Forest.
IMPORTANT: an "outlier" is only an unusual DATA PATTERN (for example a rare
mix of skills). It is not a judgment about the student.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src import preprocessing as pp

CONTAMINATION = 0.02      # we ask the model to flag the 2% most unusual profiles
RANDOM_STATE = 42


def run(df):
    X, _ = pp.get_cluster_matrix(df)        # same scaled skill columns as clustering
    feats = pp.CLUSTER_FEATURES

    model = IsolationForest(n_estimators=200, contamination=CONTAMINATION,
                            random_state=RANDOM_STATE, n_jobs=-1).fit(X)
    is_outlier = model.predict(X) == -1
    score = -model.score_samples(X)         # higher = more unusual
    print(f"  {int(is_outlier.sum())} unusual profiles flagged")

    # which columns make each profile unusual? (largest distance from the average)
    top_rows = np.argsort(score)[::-1][:25]
    rows = []
    for i in top_rows:
        biggest = np.argsort(np.abs(X[i]))[::-1][:2]
        why = [f"{feats[j].replace('_', ' ')} = {df.iloc[i][feats[j]]:g} (z = {X[i, j]:+.1f})"
               for j in biggest]
        rows.append({
            "student_id": str(df.iloc[i]["Student_ID"]) if "Student_ID" in df.columns else str(i),
            "score": round(float(score[i]), 3), "why": why,
            "values": {f: float(df.iloc[i][f]) for f in feats},
        })

    # average absolute z-score of flagged profiles per column
    spread = np.abs(X[is_outlier]).mean(axis=0)
    by_feature = sorted(({"feature": f, "avg_abs_z": round(float(v), 2)}
                         for f, v in zip(feats, spread)), key=lambda d: -d["avg_abs_z"])

    # ---- outlier plot (2-D PCA view)
    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    rng = np.random.RandomState(RANDOM_STATE)
    normal_idx = np.where(~is_outlier)[0]
    normal_idx = rng.choice(normal_idx, size=min(5000, len(normal_idx)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(coords[normal_idx, 0], coords[normal_idx, 1], s=6, alpha=0.35,
               color="#94a3b8", label="Typical profiles (sample)")
    ax.scatter(coords[is_outlier, 0], coords[is_outlier, 1], s=14, alpha=0.8,
               color=pp.PALETTE[4], label="Unusual profiles")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Unusual student profiles (Isolation Forest, 2-D PCA view)")
    ax.legend(markerscale=2)
    pp.save_figure(fig, "outlier_plot.png")

    out = {"features": feats, "method": "Isolation Forest", "contamination": CONTAMINATION,
           "n_outliers": int(is_outlier.sum()), "n_students": int(len(df)),
           "share": float(is_outlier.mean()), "by_feature": by_feature, "top": rows}
    pp.save_json(out, "outliers.json")
    return out
