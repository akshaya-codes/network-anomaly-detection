import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest

DATA_PATH = "data/raw/Tuesday-WorkingHours.pcap_ISCX.csv"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

df = df.dropna(subset=["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"] != ""].copy()

y_all = (df["Label"] != "BENIGN").astype(int)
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

valid = X_all.notna().any(axis=1)
X_all, y_all = X_all.loc[valid], y_all.loc[valid]

# Same 100,000-row stratified sample and 80/20 split
if len(X_all) > 100_000:
    X, _, y, _ = train_test_split(
        X_all, y_all,
        train_size=100_000,
        stratify=y_all,
        random_state=42,
    )
else:
    X, y = X_all, y_all

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

# Fit using benign training traffic only
X_normal = X_train.loc[y_train == 0]
X_fit = X_normal

imputer = SimpleImputer(strategy="median")
X_fit = imputer.fit_transform(X_fit)
X_test = imputer.transform(X_test)

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_fit)

# Higher values mean more anomalous
scores = -model.score_samples(X_test)

results = pd.DataFrame({
    "anomaly_score": scores,
    "actual_label": y_test.to_numpy(),
})
results["traffic_type"] = results["actual_label"].map({
    0: "Benign",
    1: "Attack",
})

summary = results.groupby("traffic_type")["anomaly_score"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print("\n--- ANOMALY SCORE DISTRIBUTION ---")
print(summary.to_string())

summary.to_csv(f"{OUT_DIR}/anomaly_score_summary.csv")

plt.figure(figsize=(9, 5))
plt.hist(
    results.loc[results["actual_label"] == 0, "anomaly_score"],
    bins=60, alpha=0.65, density=True, label="Benign"
)
plt.hist(
    results.loc[results["actual_label"] == 1, "anomaly_score"],
    bins=60, alpha=0.65, density=True, label="Attack"
)
plt.xlabel("Anomaly score (higher = more unusual)")
plt.ylabel("Density")
plt.title("Isolation Forest: Benign vs Attack Score Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/anomaly_score_distribution.png", dpi=200)
plt.close()

print("\nSaved:")
print(f"{OUT_DIR}/anomaly_score_summary.csv")
print(f"{OUT_DIR}/anomaly_score_distribution.png")