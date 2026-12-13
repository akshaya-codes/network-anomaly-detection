
from pathlib import Path
import pandas as pd

RESULTS = Path("results")

files = [
    "baseline_metrics.csv",
    "information_gain_metrics.csv",
    "correlation_metrics.csv",
    "rfe_metrics.csv",
    "cross_day_baseline.csv",
    "cross_day_feature_comparison.csv",
    "friday_feature_comparison.csv",
    "friday_repeated_seed_summary.csv",
    "friday_sampling_robustness_summary.csv",
    "shap_selection_comparison.csv",
]

print("\n" + "=" * 70)
print("NETWORK ANOMALY DETECTION: RESULTS AUDIT")
print("=" * 70)

for filename in files:
    path = RESULTS / filename

    if not path.exists():
        print(f"\n[SKIP] {filename}: file not found")
        continue

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"\n[ERROR] {filename}: {exc}")
        continue

    print(f"\n{'-' * 70}")
    print(f"FILE: {filename}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Columns:", ", ".join(map(str, df.columns)))

    # Display a compact preview without hiding important columns.
    print(df.head(5).to_string(index=False, max_cols=20))


    # Check confusion-matrix consistency if all four values exist.
    cols = {str(c).strip().lower(): c for c in df.columns}

    aliases = {
        "tn": ["tn", "true_negatives"],
        "fp": ["fp", "false_positives"],
        "fn": ["fn", "false_negatives"],
        "tp": ["tp", "true_positives"],
    }

    resolved = {
        key: next(
            (cols[name] for name in names if name in cols),
            None,
        )
        for key, names in aliases.items()
    }

    if all(value is not None for value in resolved.values()):
        cm = df[
            [
                resolved["tn"],
                resolved["fp"],
                resolved["fn"],
                resolved["tp"],
            ]
        ].apply(pd.to_numeric, errors="coerce")

        valid = cm.notna().all(axis=1)

        if valid.any():
            cm = cm.loc[valid]

            tn = cm[resolved["tn"]]
            fp = cm[resolved["fp"]]
            fn = cm[resolved["fn"]]
            tp = cm[resolved["tp"]]

            total = tn + fp + fn + tp
            print("\nConfusion matrix total per row:", total.tolist())

            precision = (tp / (tp + fp)).fillna(0)
            recall = (tp / (tp + fn)).fillna(0)

            f1_denominator = precision + recall
            f1 = (2 * precision * recall / f1_denominator).fillna(0)

            fpr = (fp / (fp + tn)).fillna(0)

            print("Recomputed precision:", precision.round(6).tolist())
            print("Recomputed recall:   ", recall.round(6).tolist())
            print("Recomputed F1:       ", f1.round(6).tolist())
            print("Recomputed FPR:      ", fpr.round(6).tolist())


print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("Compare recomputed metrics with the saved metrics above.")
print("This script flags useful evidence; it does not prove the")
print("experiments are reproducible or free of data leakage.")
print("=" * 70)
