
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv")
RESULTS_DIR = Path("results")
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

print("Training Random Forest...")
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)
model.fit(X_train_imputed, y_train)

predictions = model.predict(X_test_imputed)
probabilities = model.predict_proba(X_test_imputed)[:, 1]

y_test_array = y_test.to_numpy()

cases = {
    "True Positive": np.where(
        (y_test_array == 1) & (predictions == 1)
    )[0],
    "False Negative": np.where(
        (y_test_array == 1) & (predictions == 0)
    )[0],
}

selected = []
for case_name, indices in cases.items():
    if len(indices) == 0:
        print(f"No {case_name} examples found.")
        continue

    # Select the highest attack-probability TP.
    # Select the lowest attack-probability FN.
    if case_name == "False Negative":
        idx = indices[np.argmin(probabilities[indices])]
    else:
        idx = indices[np.argmax(probabilities[indices])]
    selected.append((case_name, idx))
    print(
        f"{case_name}: test row {idx}, "
        f"attack probability={probabilities[idx]:.4f}"
    )

print("Calculating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_imputed)

# SHAP output shapes differ between library/model versions.
if isinstance(shap_values, list):
    attack_shap = shap_values[1]
elif shap_values.ndim == 3:
    if shap_values.shape[-1] == 2:
        attack_shap = shap_values[:, :, 1]
    else:
        attack_shap = shap_values[:, :, 0]
else:
    attack_shap = shap_values

feature_names = list(X_train.columns)
rows = []

for case_name, idx in selected:
    contributions = attack_shap[idx]
    order = np.argsort(np.abs(contributions))[::-1][:10]

    print(f"\n--- {case_name}: TOP FEATURE CONTRIBUTIONS ---")
    for feature_idx in order:
        feature = feature_names[feature_idx]
        value = X_test_imputed[idx, feature_idx]
        contribution = contributions[feature_idx]

        print(
            f"{feature}: value={value:.4f}, "
            f"SHAP={contribution:.6f}"
        )

        rows.append({
            "case": case_name,
            "actual_label": int(y_test_array[idx]),
            "predicted_label": int(predictions[idx]),
            "attack_probability": float(probabilities[idx]),
            "feature": feature,
            "feature_value": float(value),
            "shap_value": float(contribution),
            "absolute_shap_value": float(abs(contribution)),
        })

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_path = RESULTS_DIR / "shap_individual_explanations.csv"
pd.DataFrame(rows).to_csv(output_path, index=False)

print(f"\nSaved explanations to: {output_path}")
