# Student Skill DNA - AI Career Intelligence System

A B.Tech machine learning project. Flask backend, plain HTML/CSS/JavaScript frontend.
It uses the real Kaggle **Student Career Success Prediction** dataset (50,000 students, 29 columns).

## What it does
| Unit | Technique | Page |
|---|---|---|
| III (supervised) | Decision Tree, KNN, Naive Bayes, Random Forest. Accuracy, precision, recall, F1, confusion matrix, comparison | Model Comparison, Student Prediction |
| IV (unsupervised) | K-Means + Elbow Method, hierarchical clustering + dendrogram | Student Clusters |
| IV | Association rules (mlxtend Apriori: support, confidence, lift) | Association Rules |
| IV | Outlier detection (Isolation Forest) | Outliers |

## Folder structure
```
student-skill-dna/
  data/student_career_success.csv   <- the Kaggle dataset
  models/                           <- trained models (created by train.py)
  outputs/                          <- charts + results JSON (created by train.py)
  src/  preprocessing.py supervised.py clustering.py association_rules.py outliers.py
  templates/  base.html index.html prediction.html clusters.html rules.html outliers.html models.html about.html
  static/  style.css script.js
  app.py        <- Flask web app
  train.py      <- trains everything
  requirements.txt
```
(`base.html` is the shared page layout that the 7 pages extend.)

## Setup and run
You need Python 3.9 or newer.

```bash
# 1. (recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. install libraries
pip install -r requirements.txt

# 3. train all models (about 1 minute) - creates models/ and outputs/ contents
python train.py

# 4. start the website
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.

If the dataset is missing, download "Student Career Success Prediction" from Kaggle, rename the CSV to
`student_career_success.csv` and put it in the `data/` folder.

## Design decisions (good to explain in your viva)
* **Target:** `Career_Field`. Rows labelled "Not Placed" are removed because that is not a career field
  (it just repeats `Placement_Status`). 16 career fields remain.
* **Data leakage prevented:** `Placement_Status`, `Company_Tier`, `Placement_Mode` and `Starting_Salary_USD`
  are only known after placement, so they are dropped. `Employability_Score` is a composite of other columns, so it is dropped too.
  `Student_ID` is an identifier. `Age` and `Gender` are dropped to avoid demographic bias.
* **Preprocessing:** median/most-frequent imputation, one-hot encoding, standard scaling (only for KNN and Naive Bayes),
  stratified 80/20 train/test split. The saved model is a scikit-learn `Pipeline`, so the prediction form gets exactly the same preprocessing.
* **Honest baselines:** the comparison also shows the majority-class guess and a "Major only" rule. In this dataset
  the Major largely decides which careers are possible, so models do not beat the Major-only rule by much.
* **Clustering never sees the target.** It uses 9 skill/profile columns. k is chosen with the Elbow Method.
  Hierarchical clustering uses a random sample of 400 students because it is too slow on 50,000.
* **Outliers** are unusual data patterns, not a judgment of the student.
* **Association rules** show co-occurrence, not cause and effect.

## Changing settings
* Keep the "Not Placed" class: set `KEEP_NOT_PLACED = True` in `src/preprocessing.py`, then run `python train.py` again.
* Rule thresholds: top of `src/association_rules.py`. Outlier share: `CONTAMINATION` in `src/outliers.py`.
* After changing anything, run `python train.py` again and restart `python app.py`.
