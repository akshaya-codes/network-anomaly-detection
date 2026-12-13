
import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) != 2:
    print('Usage: python src/inspect_dataset.py "path/to/file.csv"')
    raise SystemExit(1)

path = Path(sys.argv[1])

if not path.exists():
    raise FileNotFoundError(f"CSV not found: {path}")

print(f"Inspecting: {path.name}")

df = pd.read_csv(path, low_memory=False)
df.columns = df.columns.str.strip()

print("\nRows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values (top 10 columns):")
print(df.isna().sum().sort_values(ascending=False).head(10))

if "Label" in df.columns:
    print("\nLabel distribution:")
    print(df["Label"].astype("string").str.strip().value_counts(dropna=False))
else:
    print("\nWARNING: No 'Label' column found.")
