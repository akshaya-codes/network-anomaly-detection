from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_DIR = Path("results")
IMPORTANCE_PATH = RESULTS_DIR / "permutation_importance.csv"
PLOT_PATH = RESULTS_DIR / "permutation_importance.png"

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

# Match the baseline's reproducible 100,000-row sample.
MAX_ROWS = 100_000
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

# Remove all-missing and constant features using training data only.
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
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )),
])

print(f"Training on {len(X_train):,} rows and {X_train.shape[1]} features...")
model.fit(X_train, y_train)

print("Calculating permutation importance on held-out test data...")
start = time.perf_counter()

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=make_scorer(f1_score, zero_division=0),
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
)

elapsed = time.perf_counter() - start

importance = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std,
}).sort_values("importance_mean", ascending=False)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
importance.to_csv(IMPORTANCE_PATH, index=False)

top = importance.head(15).sort_values("importance_mean")

plt.figure(figsize=(10, 7))
plt.barh(
    top["feature"],
    top["importance_mean"],
    xerr=top["importance_std"],
)
plt.xlabel("Decrease in test F1-score after shuffling")
plt.ylabel("Feature")
plt.title("Permutation Importance: Random Forest on Tuesday Traffic")
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=200)
plt.close()

print("\nTop 15 features by permutation importance:")
print(importance.head(15).to_string(index=False))
print(f"\nImportance calculation time: {elapsed:.2f} seconds")
print(f"CSV saved to: {IMPORTANCE_PATH}")
print(f"Chart saved to: {PLOT_PATH}")
