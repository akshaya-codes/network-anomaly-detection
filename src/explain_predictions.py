from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_DIR = Path("results")
OUTPUT_PATH = RESULTS_DIR / "individual_prediction_examples.csv"

MAX_ROWS = 100_000
RANDOM_STATE = 42

print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

df = df.dropna(subset=["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"] != ""].copy()


y = (df["Label"] != "BENIGN").astype(int)

X = df.drop(columns=["Label"], errors="ignore")
X = X.loc[:, ~X.columns.duplicated()]

identifier_columns = [
    c for c in X.columns
    if c.strip().upper() in {
        "FLOW ID", "SOURCE IP", "DESTINATION IP", "TIMESTAMP"
    }
]
X = X.drop(columns=identifier_columns, errors="ignore")
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Reproduce the existing 100,000-row sample.
if len(df) > MAX_ROWS:
    X, _, y, _ = train_test_split(
        X,
        y,
        train_size=MAX_ROWS,
        stratify=y,
        random_state=RANDOM_STATE,
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Match existing training preprocessing.
X_train = X_train.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)
X_test = X_test.reindex(columns=X_train.columns)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )),
])

print("Training Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Identify each type of prediction.
y_test_array = y_test.to_numpy()
cases = {
    "True Positive": np.where(
        (y_test_array == 1) & (predictions == 1)
    )[0],
    "False Positive": np.where(
        (y_test_array == 0) & (predictions == 1)
    )[0],
    "False Negative": np.where(
        (y_test_array == 1) & (predictions == 0)
    )[0],
}

rows = []

for case_name, indices in cases.items():
    if len(indices) == 0:
        print(f"No {case_name} examples found.")
        continue

    # Choose a representative example:
    # TP: highest attack probability.
    # FP: highest attack probability among false alarms.
    # FN: highest attack probability among missed attacks.
    
    if case_name == "False Negative":
        idx = indices[np.argmin(probabilities[indices])]
    else:
        idx = indices[np.argmax(probabilities[indices])]

    row = {
        "case": case_name,
        "test_row_index": int(idx),
        "actual_label": int(y_test_array[idx]),
        "predicted_label": int(predictions[idx]),
        "predicted_attack_probability": float(probabilities[idx]),
    }

    for feature in X_test.columns:
        row[feature] = X_test.iloc[idx][feature]

    rows.append(row)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

print("\n--- RANDOM FOREST TEST SUMMARY ---")
print(f"True negatives: {tn}")
print(f"False positives: {fp}")
print(f"False negatives: {fn}")
print(f"True positives: {tp}")

print("\n--- SELECTED INDIVIDUAL CASES ---")
for row in rows:
    print(
        f"{row['case']}: actual={row['actual_label']}, "
        f"predicted={row['predicted_label']}, "
        f"attack_probability="
        f"{row['predicted_attack_probability']:.4f}"
    )

print(f"\nSaved individual examples to: {OUTPUT_PATH}")