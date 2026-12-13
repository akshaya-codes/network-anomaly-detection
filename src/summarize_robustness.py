
from pathlib import Path
import pandas as pd

RESULTS = Path("results")

def summarize(input_file, output_file, metrics):
    path = RESULTS / input_file
    df = pd.read_csv(path)

    # Ensure every metric is numeric.
    for col in metrics:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    summary_rows = []

    for method, group in df.groupby("Method", sort=False):
        row = {
            "Method": method,
            "Runs": len(group),
            "Features": int(group["Features"].median()),
        }

        for metric in metrics:
            row[f"{metric} mean"] = group[metric].mean()
            row[f"{metric} std"] = (
                group[metric].std(ddof=1) if len(group) > 1 else 0.0
            )

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    output_path = RESULTS / output_file
    summary.to_csv(output_path, index=False)

    print(f"\n{'=' * 75}")
    print(input_file)
    print(f"Saved: {output_path}")
    print(summary.round(4).to_string(index=False))

    return summary


# Experiment A: same test sample, different random seeds.
repeated_metrics = [
    "Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1-score (%)",
    "False-positive rate (%)",
    "Training time (s)",
    "Prediction time (s)",
]

summarize(
    "friday_repeated_seed_results.csv",
    "friday_repeated_seed_clean_summary.csv",
    repeated_metrics,
)

# Experiment B: independently sampled datasets.
sampling_metrics = [
    "Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1-score (%)",
    "False-positive rate (%)",
    "Feature selection time (s)",
    "Training time (s)",
    "Prediction time (s)",
]

summarize(
    "friday_sampling_robustness_results.csv",
    "friday_sampling_robustness_clean_summary.csv",
    sampling_metrics,
)

print("\nDone. Original result files were not modified.")
