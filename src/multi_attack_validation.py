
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

DATA_DIR = Path("data/raw")
RESULTS_PATH = Path("results/multi_attack_validation.csv")
SEED = 42
MAX_TRAIN_ROWS = 100_000
MAX_TEST_ROWS = None

TRAIN_FILES = [
    DATA_DIR / "Tuesday-WorkingHours.pcap_ISCX.csv",
    DATA_DIR / "Wednesday-workingHours.pcap_ISCX.csv",
]

TEST_FILE = DATA_DIR / "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"


def load_file(path):
    print(f"Loading {path.name}...")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"] != ""].copy()

    y = (df["Label"] != "BENIGN").astype(int)
    X = df.drop(columns=["Label"], errors="ignore")
    X = X.loc[:, ~X.columns.duplicated()]

    identifiers = [
        c for c in X.columns
        if c.strip().upper() in {
            "FLOW ID", "SOURCE IP", "DESTINATION IP", "TIMESTAMP"
        }
    ]
    X = X.drop(columns=identifiers, errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


# Combine Tuesday and Wednesday data for training.
train_parts = [load_file(path) for path in TRAIN_FILES]
X_train = pd.concat([part[0] for part in train_parts], ignore_index=True)
y_train = pd.concat([part[1] for part in train_parts], ignore_index=True)

# Load a separate Thursday afternoon file for testing.
X_test, y_test = load_file(TEST_FILE)

# Sample training and test sets independently.
if len(X_train) > MAX_TRAIN_ROWS:
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train,
        train_size=MAX_TRAIN_ROWS,
        stratify=y_train,
        random_state=SEED,
    )

if MAX_TEST_ROWS is not None and len(X_test) > MAX_TEST_ROWS:
    X_test, _, y_test, _ = train_test_split(
        X_test,
        y_test,
        train_size=MAX_TEST_ROWS,
        stratify=y_test,
        random_state=SEED
    )

# Keep features that are usable in training and align test columns.
X_train = X_train.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)
X_test = X_test.reindex(columns=X_train.columns)

# Fit imputation on training data only.
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

print("\n===== DATA SUMMARY =====")
print("Training files:", [p.name for p in TRAIN_FILES])
print("Testing file:", TEST_FILE.name)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features:", X_train.shape[1])
print("Training label counts:")
print(y_train.value_counts().rename(index={0: "Normal", 1: "Attack"}))
print("Test label counts:")
print(y_test.value_counts().rename(index={0: "Normal", 1: "Attack"}))

model = RandomForestClassifier(
    n_estimators=100,
    random_state=SEED,
    n_jobs=-1,
    class_weight="balanced",
)

print("\nTraining Random Forest...")
start = time.perf_counter()
model.fit(X_train_imp, y_train)
training_seconds = time.perf_counter() - start

print("Evaluating on Thursday...")
start = time.perf_counter()
predictions = model.predict(X_test_imp)
prediction_seconds = time.perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest multi-attack training",
    "training_files": "; ".join(p.name for p in TRAIN_FILES),
    "testing_file": TEST_FILE.name,
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "features": X_train.shape[1],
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

print("\n===== MULTI-ATTACK VALIDATION RESULTS =====")
for key, value in metrics.items():
    print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)
print(f"\nResults saved to: {RESULTS_PATH}")
