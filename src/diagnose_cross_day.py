
from pathlib import Path
import pandas as pd

files = {
    "Tuesday": Path("data/raw/Tuesday-WorkingHours.pcap_ISCX.csv"),
    "Wednesday": Path("data/raw/Wednesday-workingHours.pcap_ISCX.csv"),
}

for day, path in files.items():
    print(f"\n===== {day.upper()} =====")

    # Read just the header first and normalize whitespace.
    header = pd.read_csv(path, nrows=0)
    columns = header.columns.str.strip()

    print("First 10 column names:", list(columns[:10]))
    print("Last 10 column names:", list(columns[-10:]))

    label_columns = [
        col for col in header.columns
        if col.strip().lower() == "label"
    ]

    if not label_columns:
        print("ERROR: No Label column found in this file.")
        continue

    df = pd.read_csv(
        path,
        usecols=label_columns,
        low_memory=False,
    )

    labels = df.iloc[:, 0].astype("string").str.strip()

    print("\nOriginal label distribution:")
    print(labels.value_counts(dropna=False).to_string())

    binary_labels = labels.map(
        lambda value: "Normal" if value == "BENIGN" else "Attack"
    )

    print("\nBinary label distribution:")
    print(binary_labels.value_counts(dropna=False).to_string())

print("\n===== CROSS-DAY RESULT FILE =====")
result_path = Path("results/cross_day_baseline.csv")

if result_path.exists():
    print(pd.read_csv(result_path).to_string(index=False))
else:
    print("Cross-day result file not found.")
