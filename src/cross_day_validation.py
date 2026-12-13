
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

TRAIN_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
TEST_PATH = Path("data/raw/Wednesday-workingHours.pcap_ISCX.csv")
RESULTS_PATH = Path("results/cross_day_baseline.csv")

MAX_TRAIN_ROWS = 100_000
MAX_TEST_ROWS = 100_000
SEED = 42

def load_data(path):
    print(f"\nLoading {path.name}...")
    df = pd.read_csv(path, low_memory=False)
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

    return X, y

X_train, y_train = load_data(TRAIN_PATH)
X_test, y_test = load_data(TEST_PATH)

# Sample each day independently to keep memory and runtime manageable.
if len(X_train) > MAX_TRAIN_ROWS:
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train,
        train_size=MAX_TRAIN_ROWS,
        stratify=y_train,
        random_state=SEED,
    )

if len(X_test) > MAX_TEST_ROWS:
    X_test, _, y_test, _ = train_test_split(
        X_test, y_test,
        train_size=MAX_TEST_ROWS,
        stratify=y_test,
        random_state=SEED,
    )

# Use only features available and usable in the training data.
X_train = X_train.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)

# Align Wednesday's columns to Tuesday's training columns.
X_test = X_test.reindex(columns=X_train.columns)

# Fit imputation only on Tuesday's training data.
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

print("\n===== DATA SUMMARY =====")
print("Training day: Tuesday")
print("Testing day: Wednesday")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features:", X_train.shape[1])
print("Tuesday class counts:")
print(y_train.value_counts().rename(index={0: "Normal", 1: "Attack"}))
print("Wednesday class counts:")
print(y_test.value_counts().rename(index={0: "Normal", 1: "Attack"}))

model = RandomForestClassifier(
    n_estimators=100,
    random_state=SEED,
    n_jobs=-1,
    class_weight="balanced",
)

print("\nTraining on Tuesday...")
start = time.perf_counter()
model.fit(X_train_imp, y_train)
training_seconds = time.perf_counter() - start

print("Testing on Wednesday...")
start = time.perf_counter()
predictions = model.predict(X_test_imp)
prediction_seconds = time.perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest cross-day baseline",
    "training_day": "Tuesday",
    "testing_day": "Wednesday",
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "features": X_train.shape[1],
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

print("\n===== CROSS-DAY BASELINE RESULTS =====")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)
print(f"\nResults saved to: {RESULTS_PATH}")
