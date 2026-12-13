
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

TRAIN_FILES = [
    DATA_DIR / "Tuesday-WorkingHours.pcap_ISCX.csv",
    DATA_DIR / "Wednesday-workingHours.pcap_ISCX.csv",
]
TEST_FILE = DATA_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

SEED = 42
MAX_TRAIN_ROWS = 100_000
MAX_TEST_ROWS = 100_000
N_SELECTED = 20


def load_data(path):
    print(f"Loading {path.name}...")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Label"]).copy()
    df["Label"] = df["Label"].astype(str).str.strip()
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


# Load and combine Tuesday + Wednesday for training.
train_parts = [load_data(path) for path in TRAIN_FILES]
X_train = pd.concat([part[0] for part in train_parts], ignore_index=True)
y_train = pd.concat([part[1] for part in train_parts], ignore_index=True)

# Load Friday DDoS traffic for testing.
X_test, y_test = load_data(TEST_FILE)

# Reproducible stratified samples.
if len(X_train) > MAX_TRAIN_ROWS:
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train,
        train_size=MAX_TRAIN_ROWS,
        stratify=y_train,
        random_state=SEED
    )

if len(X_test) > MAX_TEST_ROWS:
    X_test, _, y_test, _ = train_test_split(
        X_test, y_test,
        train_size=MAX_TEST_ROWS,
        stratify=y_test,
        random_state=SEED
    )

# Clean using training data only.
X_train = X_train.dropna(axis=1, how="all")
constant_columns = [
    c for c in X_train.columns
    if X_train[c].nunique(dropna=True) <= 1
]
X_train = X_train.drop(columns=constant_columns)
X_test = X_test.reindex(columns=X_train.columns)

# Fit imputer on training data only.
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

feature_names = X_train.columns.to_numpy()

print("\n===== DATA SUMMARY =====")
print("Training files:", [p.name for p in TRAIN_FILES])
print("Testing file:", TEST_FILE.name)
print("Training rows:", len(y_train))
print("Testing rows:", len(y_test))
print("Available features:", len(feature_names))
print("Training labels:")
print(y_train.value_counts().rename({0: "Normal", 1: "Attack"}))
print("Testing labels:")
print(y_test.value_counts().rename({0: "Normal", 1: "Attack"}))

print("\nSelecting features...")

# Information Gain.
mi_scores = mutual_info_classif(
    X_train_imp, y_train.to_numpy(), random_state=SEED
)
ig_indices = np.argsort(mi_scores)[::-1][:N_SELECTED]

# Correlation reduction.
corr_df = pd.DataFrame(X_train_imp, columns=feature_names)
corr_matrix = corr_df.corr().abs()
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
corr_drop = [
    col for col in upper.columns
    if (upper[col] > 0.95).any()
]
corr_features = [
    col for col in feature_names if col not in corr_drop
]

# Recursive Feature Elimination.
rfe_selector = RFE(
    estimator=RandomForestClassifier(
        n_estimators=50,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced"
    ),
    n_features_to_select=N_SELECTED,
    step=5
)
rfe_selector.fit(X_train_imp, y_train)
rfe_features = feature_names[rfe_selector.support_]

methods = {
    "Baseline": list(feature_names),
    "Information Gain": list(feature_names[ig_indices]),
    "Correlation": corr_features,
    "RFE": list(rfe_features),
}

results = []

for method, selected_features in methods.items():
    print(f"\nEvaluating {method} ({len(selected_features)} features)...")

    indices = [
        i for i, name in enumerate(feature_names)
        if name in selected_features
    ]
    Xtr = X_train_imp[:, indices]
    Xte = X_test_imp[:, indices]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced"
    )

    start = time.perf_counter()
    model.fit(Xtr, y_train)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(Xte)
    prediction_seconds = time.perf_counter() - start

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Method": method,
        "Features": len(indices),
        "Accuracy (%)": accuracy_score(y_test, predictions) * 100,
        "Precision (%)": precision_score(
            y_test, predictions, zero_division=0
        ) * 100,
        "Recall (%)": recall_score(
            y_test, predictions, zero_division=0
        ) * 100,
        "F1-score (%)": f1_score(
            y_test, predictions, zero_division=0
        ) * 100,
        "False-positive rate (%)": (
            fp / (fp + tn) * 100 if fp + tn else 0
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Training time (s)": training_seconds,
        "Prediction time (s)": prediction_seconds,
    })

results_df = pd.DataFrame(results)
output_path = RESULTS_DIR / "friday_feature_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\n===== FRIDAY FEATURE COMPARISON =====")
print(results_df.round(4).to_string(index=False))
print(f"\nResults saved to: {output_path}")
