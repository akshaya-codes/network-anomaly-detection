
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_DIR = Path("results")
MAX_ROWS = 100_000
SHAP_SAMPLE_SIZE = 500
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
    if c.strip().upper()
    in {"FLOW ID", "SOURCE IP", "DESTINATION IP", "TIMESTAMP"}
]
X = X.drop(columns=identifier_columns, errors="ignore")
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

if len(df) > MAX_ROWS:
    X, _, y, _ = train_test_split(
        X, y, train_size=MAX_ROWS,
        stratify=y, random_state=RANDOM_STATE
    )

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    stratify=y, random_state=RANDOM_STATE
)

X_train = X_train.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)
X_test = X_test.reindex(columns=X_train.columns)

print("Imputing missing values...")
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

print("Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)
model.fit(X_train_imp, y_train)

# Use a reproducible, stratified sample of the held-out test set.
sample_size = min(SHAP_SAMPLE_SIZE, len(X_test))
_, X_sample, _, y_sample = train_test_split(
    X_test_imp,
    y_test,
    test_size=sample_size,
    stratify=y_test,
    random_state=RANDOM_STATE
)

print(f"Calculating SHAP values for {len(X_sample)} test records...")
explainer = shap.TreeExplainer(model)
raw_shap = explainer.shap_values(X_sample)

# Extract contributions for the attack class.
if isinstance(raw_shap, list):
    attack_shap = raw_shap[1]
elif raw_shap.ndim == 3:
    attack_shap = raw_shap[:, :, 1]
else:
    attack_shap = raw_shap

# Mean absolute SHAP measures average contribution magnitude.
importance = np.mean(np.abs(attack_shap), axis=0)

importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "mean_absolute_shap": importance
}).sort_values("mean_absolute_shap", ascending=False)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
csv_path = RESULTS_DIR / "global_shap_importance.csv"
plot_path = RESULTS_DIR / "global_shap_importance.png"

importance_df.to_csv(csv_path, index=False)

top = importance_df.head(15).sort_values("mean_absolute_shap")
plt.figure(figsize=(10, 7))
plt.barh(top["feature"], top["mean_absolute_shap"])
plt.xlabel("Mean absolute SHAP value")
plt.ylabel("Feature")
plt.title("Global SHAP Feature Importance: Random Forest")
plt.tight_layout()
plt.savefig(plot_path, dpi=200)
plt.close()

print("\n--- TOP 15 FEATURES BY GLOBAL SHAP IMPORTANCE ---")
print(importance_df.head(15).to_string(index=False))

print(f"\nSaved feature ranking: {csv_path}")
print(f"Saved feature-importance plot: {plot_path}")
print(f"Test sample size: {len(X_sample)}")
print(f"Attack records in sample: {int(y_sample.sum())}")
print(f"Benign records in sample: {int(len(y_sample) - y_sample.sum())}")
