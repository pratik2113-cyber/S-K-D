"""
app.py - the Flask web app.  Run:  python app.py   then open http://127.0.0.1:5000
It only READS what train.py produced (models/ and outputs/).
"""
import os

import joblib
import pandas as pd
from flask import Flask, render_template, request, send_from_directory

from src import preprocessing as pp

app = Flask(__name__)
_models = {}          # models are loaded once and kept in memory


# ------------------------------------------------------------ small helpers
@app.template_filter("nice")
def nice(text):
    return str(text).replace("_", " ")


@app.template_filter("pct")
def pct(value, digits=1):
    return f"{float(value) * 100:.{digits}f}%"


def load_model(file_name):
    if file_name not in _models:
        _models[file_name] = joblib.load(os.path.join(pp.MODELS_DIR, file_name))
    return _models[file_name]


@app.before_request
def check_training_done():
    """If train.py has not been run yet, show a friendly message instead of crashing."""
    if request.endpoint in ("static", "output_file"):
        return None
    if pp.load_json("summary.json") is None:
        return render_template("index.html", summary=None), 503
    return None


@app.route("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(pp.OUTPUTS_DIR, filename)


# ------------------------------------------------------------ pages
@app.route("/")
def index():
    return render_template("index.html", summary=pp.load_json("summary.json"),
                           models=pp.load_json("model_results.json"),
                           clusters=pp.load_json("clusters.json"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    options = pp.load_json("form_options.json")
    results = pp.load_json("model_results.json")
    model_names = [m["name"] for m in results["models"]]
    ctx = {"groups": options["groups"], "model_names": model_names, "results": results,
           "selected_model": results["best_model"], "values": {}, "error": None, "result": None}

    if request.method == "POST":
        ctx["selected_model"] = request.form.get("model", results["best_model"])
        values, errors = {}, []
        for group in options["groups"]:
            for f in group["fields"]:
                raw = request.form.get(f["name"], "").strip()
                ctx["values"][f["name"]] = raw
                if f["type"] == "number":
                    try:
                        num = float(raw)
                    except ValueError:
                        errors.append(f"{pp_nice(f['name'])} must be a number.")
                        continue
                    if not f["min"] <= num <= f["max"]:
                        errors.append(f"{pp_nice(f['name'])} must be between "
                                      f"{f['min']:g} and {f['max']:g} (the range in the training data).")
                        continue
                    values[f["name"]] = int(num) if f["is_int"] else num
                else:
                    if raw not in f["choices"]:
                        errors.append(f"Please choose a valid {pp_nice(f['name'])}.")
                        continue
                    values[f["name"]] = raw

        if ctx["selected_model"] not in model_names:
            errors.append("Unknown model selected.")
        if errors:
            ctx["error"] = " ".join(errors)
        else:
            ctx["result"] = make_prediction(values, ctx["selected_model"], results)
            ctx["profile"] = [(g["title"], [(f["name"], values[f["name"]]) for f in g["fields"]])
                              for g in options["groups"]]
    return render_template("prediction.html", **ctx)


def pp_nice(name):
    return name.replace("_", " ")


def make_prediction(values, model_name, results):
    """Same preprocessing as training: the saved pipeline contains it."""
    row = pd.DataFrame([values])[pp.FEATURES]
    pipe = load_model(pp_slug(model_name) + ".joblib")
    proba = pipe.predict_proba(row)[0]
    classes = pipe.named_steps["model"].classes_
    top = proba.argsort()[::-1][:3]
    ranking = [{"label": str(classes[i]), "prob": float(proba[i])} for i in top]

    # which skill cluster does this student's profile resemble?
    bundle = load_model("kmeans.joblib")
    z = bundle["prep"].transform(row[bundle["features"]])
    cluster_id = int(((bundle["centers"] - z) ** 2).sum(axis=1).argmin())
    cluster = pp.load_json("clusters.json")["clusters"][cluster_id]

    info = next(m for m in results["models"] if m["name"] == model_name)
    return {"model": model_name, "ranking": ranking, "cluster": cluster,
            "model_accuracy": info["accuracy"], "top3": info["top3_accuracy"]}


def pp_slug(name):
    return name.lower().replace(" ", "_")


@app.route("/clusters")
def clusters():
    return render_template("clusters.html", data=pp.load_json("clusters.json"),
                           summary=pp.load_json("summary.json"))


@app.route("/rules")
def rules():
    return render_template("rules.html", data=pp.load_json("rules.json"))


@app.route("/outliers")
def outliers():
    return render_template("outliers.html", data=pp.load_json("outliers.json"))


@app.route("/models")
def models():
    return render_template("models.html", data=pp.load_json("model_results.json"))


@app.route("/about")
def about():
    return render_template("about.html", summary=pp.load_json("summary.json"),
                           models=pp.load_json("model_results.json"),
                           rules=pp.load_json("rules.json"), cl=pp.load_json("clusters.json"))


if __name__ == "__main__":
    app.run(debug=True)
