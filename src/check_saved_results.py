
from pathlib import Path
import pandas as pd

files = [
    "rfe_metrics.csv",
    "friday_repeated_seed_summary.csv",
    "friday_sampling_robustness_summary.csv",
]

for filename in files:
    path = Path("results") / filename
    print(f"\n{'=' * 65}\n{filename}\n{'=' * 65}")

    if not path.exists():
        print("File not found")
        continue

    # Show raw CSV headers and rows exactly as pandas reads them.
    df = pd.read_csv(path)
    print("Column names:")
    for i, col in enumerate(df.columns):
        print(f"{i}: {col!r}")

    print("\nRaw parsed data:")
    print(df.to_string(index=False))

    if filename == "rfe_metrics.csv":
        matrix_columns = [
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        ]

        if all(col in df.columns for col in matrix_columns):
            values = df.loc[0, matrix_columns].to_dict()
            print("\nRFE confusion matrix:", values)
            print("Total:",
                  sum(int(values[col]) for col in matrix_columns))
        else:
            print("\nWARNING: Expected confusion-matrix columns missing.")
