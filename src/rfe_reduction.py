
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_PATH = Path("results/rfe_metrics.csv")
FEATURES_PATH = Path("results/rfe_selected_features.csv")

MAX_ROWS = 100_000
TOP_K = 20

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

print("Imputing missing values...")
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

print(f"\nRunning RFE to select {TOP_K} features...")
selector_model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)

selector = RFE(
    estimator=selector_model,
    n_features_to_select=TOP_K,
    step=5,
)

start = time.perf_counter()
selector.fit(X_train_imp, y_train)
selection_seconds = time.perf_counter() - start

selected_features = X_train_imp.columns[selector.support_].tolist()

print("\nSelected features:")
print(selected_features)
print("Feature selection time:", round(selection_seconds, 4), "seconds")

pd.DataFrame({
    "feature": X_train_imp.columns,
    "selected": selector.support_,
    "ranking": selector.ranking_,
}).sort_values("ranking").to_csv(FEATURES_PATH, index=False)

X_train_reduced = X_train_imp[selected_features]
X_test_reduced = X_test_imp[selected_features]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)

print("\nTraining final Random Forest on selected features...")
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
    "model": "Random Forest + RFE",
    "dataset": DATA_PATH.name,
    "sampling_seed": 42,
    "rows_used": len(X),
    "original_features": X_train_imp.shape[1],
    "selected_features": len(selected_features),
    "selection_seconds": selection_seconds,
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

print("\n===== RFE RESULTS =====")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)
print(f"\nMetrics saved to: {RESULTS_PATH}")
print(f"Feature ranking saved to: {FEATURES_PATH}")
