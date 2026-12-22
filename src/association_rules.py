"""
association_rules.py  (Unit IV)
Market-basket style analysis with mlxtend Apriori.
Each student is one "transaction"; each strong skill is an "item".
Rules describe CO-OCCURRENCE in the data. They do NOT show cause and effect.
"""
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from src import preprocessing as pp

MIN_SUPPORT = 0.05       # itemset must appear in at least 5% of students
MIN_CONFIDENCE = 0.60    # rule must hold for at least 60% of the students who match the "if" part
MIN_LIFT = 1.10          # lift > 1 means the items appear together more than chance
MAX_LEN = 3              # up to 3 items per itemset
MAX_RULES_SAVED = 300


def build_transactions(df):
    """True/False table: one row per student, one column per skill item."""
    items = pd.DataFrame(index=df.index)
    for col in pp.ASSOCIATION_NUMERIC:
        threshold = df[col].quantile(0.75)          # "strong" = top ~quarter of students
        items[f"{col} >= {threshold:g}"] = df[col] >= threshold
    for col, yes_value in pp.ASSOCIATION_BINARY.items():
        items[f"{col} = {yes_value}"] = df[col] == yes_value
    return items.astype(bool)


def make_rules(frequent, n_rows):
    try:
        return association_rules(frequent, num_itemsets=n_rows, metric="confidence",
                                 min_threshold=MIN_CONFIDENCE)
    except TypeError:                                 # older mlxtend versions
        return association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)


def run(df):
    items = build_transactions(df)
    frequent = apriori(items, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    rules = make_rules(frequent, len(items))
    rules = rules[rules["lift"] >= MIN_LIFT].sort_values("lift", ascending=False)
    print(f"  {len(frequent)} frequent itemsets, {len(rules)} rules")

    def text(fs):
        return ", ".join(sorted(fs))

    rule_rows = [{
        "if": text(r.antecedents), "then": text(r.consequents),
        "support": round(float(r.support), 4), "confidence": round(float(r.confidence), 4),
        "lift": round(float(r.lift), 3),
    } for r in rules.head(MAX_RULES_SAVED).itertuples()]

    multi = frequent[frequent["itemsets"].apply(len) >= 2].sort_values("support", ascending=False)
    itemset_rows = [{"itemset": text(r.itemsets), "size": len(r.itemsets),
                     "support": round(float(r.support), 4)} for r in multi.head(30).itertuples()]

    if len(rules):
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"],
                        cmap="viridis", s=30, alpha=0.8)
        fig.colorbar(sc, label="Lift")
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        ax.set_title("Association rules: support vs confidence (colour = lift)")
        pp.save_figure(fig, "rules_scatter.png")

    out = {
        "item_names": list(items.columns), "n_transactions": int(len(items)),
        "item_support": {c: round(float(items[c].mean()), 4) for c in items.columns},
        "n_frequent_itemsets": int(len(frequent)), "n_rules": int(len(rules)),
        "min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE, "min_lift": MIN_LIFT,
        "max_len": MAX_LEN, "has_plot": bool(len(rules)),
        "rules": rule_rows, "itemsets": itemset_rows,
    }
    pp.save_json(out, "rules.json")
    return out
