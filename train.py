"""
train.py - trains everything and saves models + results.
Run once before starting the app:   python train.py
"""
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")            # draw charts to files, no pop-up windows
warnings.filterwarnings("ignore")

from src import association_rules, clustering, outliers, preprocessing as pp, supervised


def main():
    start = time.time()
    os.makedirs(pp.MODELS_DIR, exist_ok=True)
    os.makedirs(pp.OUTPUTS_DIR, exist_ok=True)

    print("[1/5] Loading data ...")
    df = pp.load_data()
    print(f"  {len(df)} students, {df.shape[1]} columns")

    print("[2/5] Supervised learning (Unit III) ...")
    sup = supervised.run(df)

    print("[3/5] Clustering (Unit IV) ...")
    clu = clustering.run(df)

    print("[4/5] Association rules (Unit IV) ...")
    rules = association_rules.run(df)

    print("[5/5] Outlier detection (Unit IV) ...")
    out = outliers.run(df)

    best = next(m for m in sup["models"] if m["name"] == sup["best_model"])
    pp.save_json({
        "n_students": len(df), "n_columns": int(df.shape[1]),
        "n_features": len(pp.FEATURES), "n_cluster_features": len(pp.CLUSTER_FEATURES),
        "n_clusters": clu["best_k"], "n_outliers": out["n_outliers"],
        "n_rules": rules["n_rules"], "n_itemsets": rules["n_frequent_itemsets"],
        "best_model": best["name"], "best_accuracy": best["accuracy"], "best_f1": best["f1"],
        "n_classes": sup["n_classes"], "n_supervised_students": sup["n_students"],
    }, "summary.json")
    pp.save_json(pp.build_form_options(df), "form_options.json")

    print(f"\nDone in {time.time() - start:.0f} seconds. Now run:  python app.py")


if __name__ == "__main__":
    main()
