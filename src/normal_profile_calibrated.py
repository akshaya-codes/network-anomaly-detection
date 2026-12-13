import os
import time
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = "data/raw/Tuesday-WorkingHours.pcap_ISCX.csv"
OUTPUT_PATH = "results/isolation_forest_calibrated_metrics.csv"

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
TARGET_FALSE_POSITIVE_RATE = 0.05  # 5% calibration target

os.makedirs("results", exist_ok=True)

# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("Could not find the Label column in the dataset.")

df = df.dropna(subset=["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"] != ""].copy()

# BENIGN = 0, every other valid label = 1.
y_all = (df["Label"] != "BENIGN").astype(int)

# Use numeric traffic features only.
X_all = df.drop(columns=["Label"], errors="ignore")
X_all = X_all.loc[:, ~X_all.columns.duplicated()]

identifier_columns = [
    c for c in X_all.columns
    if c.strip().upper() in {
        "FLOW ID", "SOURCE IP", "DESTINATION IP", "TIMESTAMP"
    }
]

X_all = X_all.drop(columns=identifier_columns, errors="ignore")
X_all = X_all.select_dtypes(include=[np.number])
X_all = X_all.replace([np.inf, -np.inf], np.nan)
X_all = X_all.replace([np.inf, -np.inf], np.nan)

# Remove rows with no usable numeric feature values.
valid_rows = X_all.notna().any(axis=1)
X_all = X_all.loc[valid_rows]
y_all = y_all.loc[valid_rows]

# Reproduce the 100,000-row stratified experiment.
if len(X_all) > SAMPLE_SIZE:
    X, _, y, _ = train_test_split(
        X_all,
        y_all,
        train_size=SAMPLE_SIZE,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
else:
    X, y = X_all, y_all

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"Sample rows: {len(X)}")
print(f"Training rows: {len(X_train)}")
print(f"Test rows: {len(X_test)}")
print(f"Numeric features: {X.shape[1]}")

# --------------------------------------------------
# 2. Keep benign training records only
# --------------------------------------------------

X_normal = X_train.loc[y_train == 0]

# Split normal training records into:
# - model-fitting data
# - separate threshold-calibration data
X_fit, X_calibration = train_test_split(
    X_normal,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

# Fit imputation on normal fitting data only.
imputer = SimpleImputer(strategy="median")

X_fit_imputed = imputer.fit_transform(X_fit)
X_calibration_imputed = imputer.transform(X_calibration)
X_test_imputed = imputer.transform(X_test)

# --------------------------------------------------
# 3. Learn the normal traffic profile
# --------------------------------------------------

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

start = time.perf_counter()
model.fit(X_fit_imputed)
training_seconds = time.perf_counter() - start

# Higher scores here mean more unusual traffic.
calibration_scores = -model.score_samples(X_calibration_imputed)

# Freeze the threshold using benign calibration records only.
threshold = np.quantile(
    calibration_scores,
    1 - TARGET_FALSE_POSITIVE_RATE,
)

print(f"Target calibration false-positive rate: "
      f"{TARGET_FALSE_POSITIVE_RATE:.0%}")
print(f"Calibrated anomaly-score threshold: {threshold:.6f}")

# --------------------------------------------------
# 4. Evaluate once on the held-out test set
# --------------------------------------------------

start = time.perf_counter()
test_scores = -model.score_samples(X_test_imputed)
prediction_seconds = time.perf_counter() - start

# A record is flagged if it is more unusual than the threshold.
y_pred = (test_scores > threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

metrics = {
    "model": "Isolation Forest - Benign-Only Calibrated",
    "dataset": os.path.basename(DATA_PATH),
    "sampling_seed": RANDOM_STATE,
    "normal_fit_rows": len(X_fit),
    "normal_calibration_rows": len(X_calibration),
    "test_rows": len(X_test),
    "features_used": X.shape[1],
    "target_calibration_fpr": TARGET_FALSE_POSITIVE_RATE,
    "threshold": threshold,
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
    "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0,
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_seconds": training_seconds,
    "prediction_seconds": prediction_seconds,
}

pd.DataFrame([metrics]).to_csv(OUTPUT_PATH, index=False)

print("\n--- CALIBRATED ISOLATION FOREST RESULTS ---")
for key, value in metrics.items():
    print(f"{key}: {value}")

print(f"\nSaved results to: {OUTPUT_PATH}")