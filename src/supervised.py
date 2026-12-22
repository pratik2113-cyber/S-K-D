"""
supervised.py  (Unit III)
Trains and compares Decision Tree, KNN, Naive Bayes and Random Forest.
Everything shown in the app is computed here from the real data.
"""
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, top_k_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import preprocessing as pp

RANDOM_STATE = 42


def get_models():
    """name -> (estimator, needs_scaling)"""
    return {
        "Decision Tree": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                                 random_state=RANDOM_STATE), False),
        "KNN": (KNeighborsClassifier(n_neighbors=15), True),
        "Naive Bayes": (GaussianNB(), True),
        "Random Forest": (RandomForestClassifier(n_estimators=150, max_depth=12,
                                                 min_samples_leaf=5, n_jobs=-1,
                                                 random_state=RANDOM_STATE), False),
    }


def slugify(name):
    return name.lower().replace(" ", "_")


def plot_confusion(cm, classes, title, filename):
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=classes, yticklabels=classes, annot_kws={"size": 7}, ax=ax)
    ax.set_xlabel("Predicted career field")
    ax.set_ylabel("Actual career field")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    pp.save_figure(fig, filename)


def plot_comparison(results, baselines, filename):
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision (macro)"),
               ("recall", "Recall (macro)"), ("f1", "F1 (macro)")]
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (key, label) in enumerate(metrics):
        vals = [r[key] for r in results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label,
                      color=pp.PALETTE[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}",
                    ha="center", fontsize=7)
    base = baselines["majority_class"]["accuracy"]
    ax.axhline(base, color="#94a3b8", ls="--", lw=1.2, label=f"Majority-class baseline ({base:.2f})")
    if baselines.get("major_only_rule"):
        y = baselines["major_only_rule"]["accuracy"]
        ax.axhline(y, color="#f59e0b", ls="--", lw=1.2, label=f"'Major only' rule baseline ({y:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(0.65, max(r["recall"] for r in results) + 0.2))
    ax.set_ylabel("Score on test set")
    ax.set_title("Model comparison (test set)")
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    pp.save_figure(fig, filename)


def aggregate_importance(pipe):
    """Random Forest importances, adding up the one-hot pieces of each column."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    totals = {}
    for full_name, value in zip(names, imp):
        name = full_name.split("__", 1)[1]
        original = next((c for c in pp.CATEGORICAL_FEATURES if name.startswith(c + "_")), name)
        totals[original] = totals.get(original, 0.0) + float(value)
    return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)


def run(df):
    X, y = pp.get_supervised_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    classes = sorted(y.unique())
    print(f"  Students used: {len(X)} | train {len(X_train)} | test {len(X_test)} "
          f"| career fields: {len(classes)}")

    # ---- simple baselines so the model scores can be judged fairly
    majority = y_train.value_counts().idxmax()
    baselines = {"majority_class": {"label": str(majority),
                                    "accuracy": float((y_test == majority).mean())}}
    if "Major" in X_train.columns:
        table = pd.concat([X_train["Major"], y_train], axis=1)
        best_per_major = table.groupby("Major")[pp.TARGET].agg(lambda s: s.value_counts().idxmax())
        guess = X_test["Major"].map(best_per_major)
        baselines["major_only_rule"] = {"accuracy": float((guess == y_test).mean())}

    # ---- train every model
    results, predictions, pipes = [], {}, {}
    for name, (estimator, scale) in get_models().items():
        pipe = Pipeline([("prep", pp.build_preprocessor(scale)), ("model", estimator)])
        start = time.time()
        pipe.fit(X_train, y_train)
        seconds = time.time() - start

        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        model_classes = pipe.named_steps["model"].classes_
        row = {
            "name": name, "slug": slugify(name),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "top3_accuracy": float(top_k_accuracy_score(y_test, proba, k=3, labels=model_classes)),
            "train_seconds": round(seconds, 1),
            "confusion_image": f"cm_{slugify(name)}.png",
        }
        results.append(row)
        predictions[name], pipes[name] = pred, pipe
        joblib.dump(pipe, os.path.join(pp.MODELS_DIR, slugify(name) + ".joblib"))

        cm = confusion_matrix(y_test, pred, labels=classes)
        plot_confusion(cm, classes, f"Confusion matrix - {name}", row["confusion_image"])
        print(f"  {name:14s} accuracy={row['accuracy']:.3f}  f1={row['f1']:.3f}  ({seconds:.1f}s)")

    # ---- best model = highest macro F1
    best = max(results, key=lambda r: r["f1"])["name"]
    report = classification_report(y_test, predictions[best], output_dict=True, zero_division=0)
    class_report = [{"label": c, "precision": report[c]["precision"], "recall": report[c]["recall"],
                     "f1": report[c]["f1-score"], "support": int(report[c]["support"])}
                    for c in classes]

    importances = [{"feature": f, "importance": v}
                   for f, v in aggregate_importance(pipes["Random Forest"])]

    # ---- charts
    plot_comparison(results, baselines, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = importances[:10][::-1]
    ax.barh([t["feature"].replace("_", " ") for t in top], [t["importance"] for t in top],
            color=pp.PALETTE[0])
    ax.set_title("Random Forest: top 10 most important input columns")
    ax.set_xlabel("Importance")
    pp.save_figure(fig, "rf_importance.png")

    counts = y.value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(counts.index, counts.values, color=pp.PALETTE[1])
    ax.set_title("Students per career field (training data)")
    ax.set_xlabel("Number of students")
    pp.save_figure(fig, "career_distribution.png")

    out = {
        "target": pp.TARGET, "n_students": int(len(X)), "n_train": int(len(X_train)),
        "n_test": int(len(X_test)), "n_classes": len(classes), "classes": classes,
        "numeric_features": pp.NUMERIC_FEATURES, "categorical_features": pp.CATEGORICAL_FEATURES,
        "dropped": {
            "Identifier": pp.ID_COLUMNS, "Leakage (known only after placement)": pp.LEAKAGE_COLUMNS,
            "Derived composite score": pp.DERIVED_COLUMNS, "Demographic": pp.DEMOGRAPHIC_COLUMNS,
        },
        "not_placed_rows_removed": int((df[pp.TARGET] == pp.NOT_PLACED_LABEL).sum())
                                    if not pp.KEEP_NOT_PLACED else 0,
        "baselines": baselines, "models": results, "best_model": best,
        "class_report": class_report, "importances": importances,
    }
    pp.save_json(out, "model_results.json")
    return out
