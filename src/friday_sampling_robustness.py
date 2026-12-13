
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


def evaluate(method, selected_indices, X_train, y_train,
             X_test, y_test, seed, selection_seconds):
    Xtr = X_train[:, selected_indices]
    Xte = X_test[:, selected_indices]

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
        "Features": len(selected_indices),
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
        "Feature selection time (s)": selection_seconds,
        "Training time (s)": training_seconds,
        "Prediction time (s)": prediction_seconds,
    }


# Load raw files once to save time.
train_parts = [load_data(path) for path in TRAIN_FILES]
X_train_all = pd.concat(
    [part[0] for part in train_parts], ignore_index=True
)
y_train_all = pd.concat(
    [part[1] for part in train_parts], ignore_index=True
)
X_test_all, y_test_all = load_data(TEST_FILE)

# Ensure identical columns across source files.
common_columns = [
    col for col in X_train_all.columns if col in X_test_all.columns
]
X_train_all = X_train_all[common_columns]
X_test_all = X_test_all[common_columns]

all_results = []

for seed in SEEDS:
    print(f"\n========== SAMPLING SEED {seed} ==========")

    # Independently resample training and test records for each seed.
    X_train, _, y_train, _ = train_test_split(
        X_train_all, y_train_all,
        train_size=MAX_TRAIN_ROWS,
        stratify=y_train_all,
        random_state=seed
    )
    X_test, _, y_test, _ = train_test_split(
        X_test_all, y_test_all,
        train_size=MAX_TEST_ROWS,
        stratify=y_test_all,
        random_state=seed
    )

    # Clean columns using training data only.
    X_train = X_train.dropna(axis=1, how="all")
    constant_columns = [
        c for c in X_train.columns
        if X_train[c].nunique(dropna=True) <= 1
    ]
    X_train = X_train.drop(columns=constant_columns)
    X_test = X_test.reindex(columns=X_train.columns)

    imputer = SimpleImputer(strategy="median")
    Xtr = imputer.fit_transform(X_train)
    Xte = imputer.transform(X_test)
    feature_names = X_train.columns.to_numpy()
    n_features = len(feature_names)

    print(f"Training rows: {len(y_train)}")
    print(f"Testing rows: {len(y_test)}")
    print(f"Available features: {n_features}")

    # Baseline: use all available features.
    all_indices = np.arange(n_features)
    all_results.append(
        evaluate(
            "Baseline", all_indices, Xtr, y_train.to_numpy(),
            Xte, y_test.to_numpy(), seed, 0.0
        )
    )

    # Information Gain selection.
    print("Selecting Information Gain features...")
    start = time.perf_counter()
    mi_scores = mutual_info_classif(
        Xtr, y_train.to_numpy(), random_state=seed
    )
    ig_indices = np.argsort(mi_scores)[::-1][:N_SELECTED]
    ig_seconds = time.perf_counter() - start

    all_results.append(
        evaluate(
            "Information Gain", ig_indices, Xtr, y_train.to_numpy(),
            Xte, y_test.to_numpy(), seed, ig_seconds
        )
    )

    # RFE selection.
    print("Selecting RFE features...")
    selector = RFE(
        estimator=RandomForestClassifier(
            n_estimators=50,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced"
        ),
        n_features_to_select=N_SELECTED,
        step=5
    )
    start = time.perf_counter()
    selector.fit(Xtr, y_train.to_numpy())
    rfe_seconds = time.perf_counter() - start
    rfe_indices = np.flatnonzero(selector.support_)

    all_results.append(
        evaluate(
            "RFE", rfe_indices, Xtr, y_train.to_numpy(),
            Xte, y_test.to_numpy(), seed, rfe_seconds
        )
    )

    print("Completed seed", seed)

results_df = pd.DataFrame(all_results)

raw_path = RESULTS_DIR / "friday_sampling_robustness_results.csv"
results_df.to_csv(raw_path, index=False)

metrics = [
    "Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1-score (%)",
    "False-positive rate (%)",
    "Feature selection time (s)",
    "Training time (s)",
    "Prediction time (s)",
]

summary = results_df.groupby("Method")[metrics].agg(["mean", "std"])
summary_path = RESULTS_DIR / "friday_sampling_robustness_summary.csv"
summary.to_csv(summary_path)

print("\n===== RESULTS FOR EACH SAMPLE =====")
print(
    results_df[
        ["Seed", "Method", "Features", "Accuracy (%)", "Recall (%)",
         "F1-score (%)", "Feature selection time (s)",
         "Training time (s)", "Prediction time (s)"]
    ].round(4).to_string(index=False)
)

print("\n===== MEAN AND STANDARD DEVIATION =====")
print(summary.round(4).to_string())

print(f"\nDetailed results saved to: {raw_path}")
print(f"Summary saved to: {summary_path}")
