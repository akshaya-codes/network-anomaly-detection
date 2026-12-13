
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

SEEDS = [42, 123, 2026]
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


def evaluate_method(method, selected_features, feature_names,
                    X_train_imp, y_train, X_test_imp, y_test, seed):
    indices = [
        i for i, name in enumerate(feature_names)
        if name in selected_features
    ]

    Xtr = X_train_imp[:, indices]
    Xte = X_test_imp[:, indices]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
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

    return {
        "Seed": seed,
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
    }


print("Loading training data...")
train_parts = [load_data(path) for path in TRAIN_FILES]
X_train_all = pd.concat(
    [part[0] for part in train_parts], ignore_index=True
)
y_train_all = pd.concat(
    [part[1] for part in train_parts], ignore_index=True
)

X_test_all, y_test_all = load_data(TEST_FILE)

# Use the same training/test samples for every seed.
# Only the random-forest and feature-selection seed changes.
X_train_all, _, y_train_all, _ = train_test_split(
    X_train_all, y_train_all,
    train_size=MAX_TRAIN_ROWS,
    stratify=y_train_all,
    random_state=42
)

X_test_all, _, y_test_all, _ = train_test_split(
    X_test_all, y_test_all,
    train_size=MAX_TEST_ROWS,
    stratify=y_test_all,
    random_state=42
)

print("\n===== FIXED DATA SUMMARY =====")
print("Training rows:", len(y_train_all))
print("Testing rows:", len(y_test_all))
print("Training labels:")
print(y_train_all.value_counts().rename({0: "Normal", 1: "Attack"}))
print("Testing labels:")
print(y_test_all.value_counts().rename({0: "Normal", 1: "Attack"}))

all_results = []

for seed in SEEDS:
    print(f"\n========== SEED {seed} ==========")

    # Clean training columns and align test columns.
    X_train = X_train_all.copy()
    X_test = X_test_all.copy()

    X_train = X_train.dropna(axis=1, how="all")
    constant_columns = [
        c for c in X_train.columns
        if X_train[c].nunique(dropna=True) <= 1
    ]
    X_train = X_train.drop(columns=constant_columns)
    X_test = X_test.reindex(columns=X_train.columns)

    # Fit imputer only on training data.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    feature_names = X_train.columns.to_numpy()

    # Fit feature selectors on training data only.
    mi_scores = mutual_info_classif(
        X_train_imp, y_train_all.to_numpy(), random_state=seed
    )
    ig_indices = np.argsort(mi_scores)[::-1][:N_SELECTED]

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

    rfe_selector = RFE(
        estimator=RandomForestClassifier(
            n_estimators=50,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced"
        ),
        n_features_to_select=N_SELECTED,
        step=5
    )
    rfe_selector.fit(X_train_imp, y_train_all)
    rfe_features = feature_names[rfe_selector.support_]

    methods = {
        "Baseline": list(feature_names),
        "Information Gain": list(feature_names[ig_indices]),
        "Correlation": corr_features,
        "RFE": list(rfe_features),
    }

    for method, selected_features in methods.items():
        print(f"Evaluating {method}...")
        result = evaluate_method(
            method, selected_features, feature_names,
            X_train_imp, y_train_all, X_test_imp, y_test_all, seed
        )
        all_results.append(result)

results_df = pd.DataFrame(all_results)

raw_path = RESULTS_DIR / "friday_repeated_seed_results.csv"
results_df.to_csv(raw_path, index=False)

metric_columns = [
    "Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)",
    "False-positive rate (%)", "Training time (s)", "Prediction time (s)"
]

summary = results_df.groupby(
    ["Method", "Features"], as_index=False
)[metric_columns].agg(["mean", "std"])

summary_path = RESULTS_DIR / "friday_repeated_seed_summary.csv"
summary.to_csv(summary_path)

print("\n===== RESULTS FOR EACH SEED =====")
print(
    results_df[
        ["Seed", "Method", "Features", "Accuracy (%)",
         "Recall (%)", "F1-score (%)", "Training time (s)",
         "Prediction time (s)"]
    ].round(4).to_string(index=False)
)

print("\n===== MEAN AND STANDARD DEVIATION =====")
print(summary.round(4).to_string())
print(f"\nDetailed results saved to: {raw_path}")
print(f"Summary saved to: {summary_path}")
