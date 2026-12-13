
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_PATH = Path("results/baseline_metrics.csv")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

# Remove rows with missing labels and standardize label text.
df = df.dropna(subset=["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"] != ""].copy()

# Binary classification: BENIGN = 0, every attack label = 1.
y = (df["Label"] != "BENIGN").astype(int)

# Remove duplicate header columns and identifiers if present.
X = df.drop(columns=["Label"], errors="ignore")
X = X.loc[:, ~X.columns.duplicated()]

identifier_columns = [
    c for c in X.columns
    if c.strip().upper() in {
        "FLOW ID", "SOURCE IP", "DESTINATION IP", "TIMESTAMP"
    }
]
X = X.drop(columns=identifier_columns, errors="ignore")

# Convert features to numbers and handle invalid/infinite values.
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Keep a manageable, reproducible sample for the first run.
MAX_ROWS = 100_000

if len(df) > MAX_ROWS:
    X, _, y, _ = train_test_split(
        X,
        y,
        train_size=MAX_ROWS,
        stratify=y,
        random_state=42,
    )

print("Rows used:", len(X))
print("Candidate numeric features:", X.shape[1])
print("Class distribution:")
print(y.value_counts().rename(index={0: "Normal", 1: "Attack"}))

# Split before fitting the model or imputer.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Fit feature-cleaning decisions using training data only.
X_train = X_train.dropna(axis=1, how="all")

constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)
print("Usable features after training-only cleaning:", X_train.shape[1])

# Apply exactly the same retained feature set to the test data.
X_test = X_test[X_train.columns]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )),
])

print("\nTraining Random Forest...")
start = time.perf_counter()
model.fit(X_train, y_train)
training_seconds = time.perf_counter() - start

print("Evaluating model...")
start = time.perf_counter()
predictions = model.predict(X_test)
prediction_seconds = time.perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest",
    "dataset": DATA_PATH.name,
    "sampling_seed": 42,
    "rows_used": len(X),
    "features_used": X_train.shape[1],
    "test_rows": len(X_test),
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, predictions, zero_division=0
    ),
    "false_positive_rate": (
        fp / (fp + tn) if (fp + tn) else 0
    ),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_seconds": training_seconds,
    "prediction_seconds": prediction_seconds,
}

print("\n===== BASELINE RESULTS =====")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)

print(f"\nMetrics saved to: {RESULTS_PATH}")
