from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_PATH = Path("results/isolation_forest_metrics.csv")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()
df = df.dropna(subset=["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"] != ""].copy()

# Ground truth: BENIGN = 0, all attack labels = 1.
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

# Use the same reproducible 100,000-row sample as the baseline.
MAX_ROWS = 100_000
if len(df) > MAX_ROWS:
    X, _, y, _ = train_test_split(
        X,
        y,
        train_size=MAX_ROWS,
        stratify=y,
        random_state=42,
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Train the anomaly detector on benign training records only.
X_normal = X_train.loc[y_train == 0].copy()

# Cap training size for manageable runtime.
MAX_NORMAL_TRAIN = 20_000
if len(X_normal) > MAX_NORMAL_TRAIN:
    X_normal = X_normal.sample(
        n=MAX_NORMAL_TRAIN,
        random_state=42,
    )

# All feature cleaning and imputation are based on normal training data.
X_normal = X_normal.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_normal.columns
    if X_normal[c].nunique(dropna=True) <= 1
]
X_normal = X_normal.drop(columns=constant_columns)

X_test = X_test.reindex(columns=X_normal.columns)

imputer = SimpleImputer(strategy="median")
X_normal_imp = imputer.fit_transform(X_normal)
X_test_imp = imputer.transform(X_test)

print("Benign training records:", len(X_normal))
print("Test records:", len(X_test))
print("Features used:", X_normal.shape[1])
print("Training Isolation Forest on benign records only...")

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)

start = time.perf_counter()
model.fit(X_normal_imp)
training_seconds = time.perf_counter() - start

print("Predicting normal vs unusual traffic...")
start = time.perf_counter()

# Isolation Forest returns 1 for inliers and -1 for outliers.
raw_predictions = model.predict(X_test_imp)
predictions = (raw_predictions == -1).astype(int)

prediction_seconds = time.perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Isolation Forest - Benign-Only Training",
    "dataset": DATA_PATH.name,
    "sampling_seed": 42,
    "normal_training_rows": len(X_normal),
    "test_rows": len(X_test),
    "features_used": X_normal.shape[1],
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1_score": f1_score(y_test, predictions, zero_division=0),
    "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0,
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_seconds": training_seconds,
    "prediction_seconds": prediction_seconds,
}

print("\n===== ISOLATION FOREST RESULTS =====")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)
print(f"\nMetrics saved to: {RESULTS_PATH}")
