
from pathlib import Path
import pandas as pd

results_dir = Path("results")

files = {
    "Baseline": "baseline_metrics.csv",
    "Information Gain": "information_gain_metrics.csv",
    "Correlation": "correlation_metrics.csv",
    "RFE": "rfe_metrics.csv",
}

rows = []

for method, filename in files.items():
    path = results_dir / filename

    if not path.exists():
        print(f"Missing result file: {path}")
        continue

    df = pd.read_csv(path)
    record = df.iloc[0]

    rows.append({
        "Method": method,
        "Features": (
            record.get("selected_features")
            if pd.notna(record.get("selected_features"))
            else record.get(
                "features_used",
                record.get("original_features")
            )
        ),
        "Accuracy (%)": record["accuracy"] * 100,
        "Precision (%)": record["precision"] * 100,
        "Recall (%)": record["recall"] * 100,
        "F1-score (%)": record["f1_score"] * 100,
        "False-positive rate (%)": record["false_positive_rate"] * 100,
        "Training time (s)": record["training_seconds"],
        "Prediction time (s)": record["prediction_seconds"],
        "Selection time (s)": record.get("selection_seconds", 0),
    })

comparison = pd.DataFrame(rows)
comparison = comparison.round(4)

print("\n===== FINAL EXPERIMENT COMPARISON =====")
print(comparison.to_string(index=False))

output_path = results_dir / "comparison_results.csv"
comparison.to_csv(output_path, index=False)

print(f"\nComparison saved to: {output_path}")
