"""
preprocessing.py
Shared settings, data loading and preprocessing used by every other module.
All column names below were checked against the real Kaggle CSV.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_career_success.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# ----------------------------------------------------------------- target
TARGET = "Career_Field"
NOT_PLACED_LABEL = "Not Placed"
# "Not Placed" is not a career field (it is just Placement_Status again),
# so by default we train only on students who have a real career field.
KEEP_NOT_PLACED = False

# ------------------------------------------------- columns we do NOT use
ID_COLUMNS = ["Student_ID"]                      # identifier, no meaning
LEAKAGE_COLUMNS = [                              # only known AFTER placement
    "Placement_Status", "Company_Tier", "Placement_Mode", "Starting_Salary_USD",
]
DERIVED_COLUMNS = ["Employability_Score"]        # composite of other columns
DEMOGRAPHIC_COLUMNS = ["Age", "Gender"]          # not skills; avoids bias

# ------------------------------------------------- features for supervised ML
NUMERIC_FEATURES = [
    "Attendance_Percentage", "Study_Hours_Per_Week", "CGPA",
    "Programming_Skill", "Projects_Completed", "Certifications",
    "Hackathons", "Internships", "Resume_Score",
    "Communication_Skills", "Teamwork", "Problem_Solving", "Interview_Score",
]
CATEGORICAL_FEATURES = [
    "University_Year", "Major", "Academic_Performance", "GitHub_Profile",
    "Leadership_Experience", "LinkedIn_Profile", "English_Proficiency",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ------------------------------------------------- features for clustering
CLUSTER_FEATURES = [
    "Programming_Skill", "Projects_Completed", "Certifications", "Internships",
    "Hackathons", "Communication_Skills", "Teamwork", "Problem_Solving", "CGPA",
]

# ------------------------------------------------- association-rule items
# numeric columns -> item "column >= 75th percentile"; binary -> "column = Yes"
ASSOCIATION_NUMERIC = CLUSTER_FEATURES
ASSOCIATION_BINARY = {
    "GitHub_Profile": "Yes", "Leadership_Experience": "Yes", "LinkedIn_Profile": "Yes",
}

# ------------------------------------------------- how the form is laid out
FORM_GROUPS = {
    "Academic background": [
        "University_Year", "Major", "Attendance_Percentage",
        "Study_Hours_Per_Week", "CGPA", "Academic_Performance",
    ],
    "Technical skills and experience": [
        "Programming_Skill", "Projects_Completed", "Certifications",
        "Hackathons", "Internships", "GitHub_Profile",
    ],
    "Soft skills and profile": [
        "Communication_Skills", "Teamwork", "Problem_Solving",
        "Leadership_Experience", "English_Proficiency", "LinkedIn_Profile",
        "Resume_Score", "Interview_Score",
    ],
}
CATEGORY_ORDER = {   # nicer order in dropdowns
    "University_Year": ["Freshman", "Sophomore", "Junior", "Senior"],
    "Academic_Performance": ["Poor", "Average", "Good", "Excellent"],
    "English_Proficiency": ["Basic", "Intermediate", "Advanced"],
}

PALETTE = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444",
           "#8b5cf6", "#ec4899", "#64748b", "#14b8a6", "#f97316"]


# ----------------------------------------------------------------- loading
def load_data(path=DATA_PATH):
    """Read the CSV and run basic checks."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Download the Kaggle 'Student Career Success Prediction' CSV, rename it to "
            "'student_career_success.csv' and put it in the 'data' folder."
        )
    df = pd.read_csv(path)

    needed = [TARGET] + FEATURES
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"These expected columns are missing from the CSV: {missing}")

    df = df.drop_duplicates()             # remove exact duplicate rows
    df = df.dropna(subset=[TARGET])       # a row without a label cannot be used
    return df.reset_index(drop=True)


def get_supervised_data(df):
    """Return X (features only) and y (career field)."""
    data = df if KEEP_NOT_PLACED else df[df[TARGET] != NOT_PLACED_LABEL]
    return data[FEATURES], data[TARGET]


def build_preprocessor(scale=True):
    """
    Missing values: median (numbers) / most frequent (text).
    Categorical -> one-hot encoding. Numbers -> StandardScaler if scale=True
    (KNN and Naive Bayes need it; trees do not).
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
    ])


def get_cluster_matrix(df):
    """Scaled skill matrix for K-Means / hierarchical / outliers (no target used)."""
    prep = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
    X = prep.fit_transform(df[CLUSTER_FEATURES])
    return X, prep


def rank_labels(raw_labels, X):
    """
    Relabel clusters so that cluster 0 has the lowest overall average (scaled)
    skill level and the last cluster the highest. Makes results easier to read.
    Returns (new_labels, order) where order[i] = old label of new cluster i.
    """
    k = len(np.unique(raw_labels))
    levels = np.array([X[raw_labels == c].mean() for c in range(k)])
    order = np.argsort(levels)
    mapping = np.empty(k, dtype=int)
    mapping[order] = np.arange(k)
    return mapping[raw_labels], order


def build_form_options(df):
    """Describe each input of the prediction form using the real data."""
    groups = []
    for title, cols in FORM_GROUPS.items():
        fields = []
        for col in cols:
            if col in NUMERIC_FEATURES:
                s = df[col].dropna()
                is_int = bool((s == s.round()).all())
                fields.append({
                    "name": col, "type": "number", "min": float(s.min()),
                    "max": float(s.max()), "default": float(s.median()),
                    "step": 1 if is_int else 0.01, "is_int": is_int,
                    "slider": bool(s.max() - s.min() <= 15),
                })
            else:
                values = [str(v) for v in df[col].dropna().unique()]
                order = CATEGORY_ORDER.get(col)
                choices = [v for v in order if v in values] if order else sorted(values)
                fields.append({
                    "name": col, "type": "select", "choices": choices,
                    "default": str(df[col].mode().iloc[0]),
                })
        groups.append({"title": title, "fields": fields})
    return {"groups": groups}


# ----------------------------------------------------------------- helpers
def _to_python(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot save {type(obj)}")


def save_json(obj, filename):
    with open(os.path.join(OUTPUTS_DIR, filename), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_python)


def load_json(filename):
    path = os.path.join(OUTPUTS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig, filename):
    import matplotlib.pyplot as plt
    fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=130, bbox_inches="tight")
    plt.close(fig)
