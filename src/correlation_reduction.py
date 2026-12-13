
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

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_PATH = Path("results/correlation_metrics.csv")
FEATURES_PATH = Path("results/correlation_selected_features.csv")

MAX_ROWS = 100_000
CORRELATION_THRESHOLD = 0.95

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

if len(df) > MAX_ROWS:
    X, _, y, _ = train_test_split(
        X, y,
        train_size=MAX_ROWS,
        stratify=y,
        random_state=42,
    )

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Determine removable columns from training data only.
X_train = X_train.dropna(axis=1, how="all")

constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)

# Keep test columns aligned with the training features.
X_test = X_test.reindex(columns=X_train.columns)

# Learn imputation values from training data only.
imputer = SimpleImputer(strategy="median")
X_train_imp = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index,
)
X_test_imp = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_train.columns,
    index=X_test.index,
)

print("\nCalculating training-feature correlations...")
corr_matrix = X_train_imp.corr().abs()

# Examine only the upper triangle so each pair is considered once.
upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

# Drop the later column of each pair whose absolute correlation
# exceeds the threshold.
to_drop = [
    column for column in upper_triangle.columns
    if (upper_triangle[column] > CORRELATION_THRESHOLD).any()
]

selected_features = [
    column for column in X_train_imp.columns
    if column not in to_drop
]

print("Original features:", X_train_imp.shape[1])
print("Removed features:", len(to_drop))
print("Retained features:", len(selected_features))
print("\nRemoved features:")
print(to_drop)
print("\nRetained features:")
print(selected_features)

FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"feature": selected_features}).to_csv(
    FEATURES_PATH, index=False
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)

X_train_reduced = X_train_imp[selected_features]
X_test_reduced = X_test_imp[selected_features]

print("\nTraining correlation-reduced Random Forest...")
start = time.perf_counter()
model.fit(X_train_reduced, y_train)
training_seconds = time.perf_counter() - start

start = time.perf_counter()
predictions = model.predict(X_test_reduced)
prediction_seconds = time.perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest + Correlation Selection",
    "dataset": DATA_PATH.name,
    "sampling_seed": 42,
    "rows_used": len(X_train_imp) + len(X_test_imp),
    "original_features": X_train_imp.shape[1],
    "selected_features": len(selected_features),
    "correlation_threshold": CORRELATION_THRESHOLD,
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

print("\n===== CORRELATION RESULTS =====")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)
print(f"\nMetrics saved to: {RESULTS_PATH}")
print(f"Selected features saved to: {FEATURES_PATH}")
