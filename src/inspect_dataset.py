
from pathlib import Path
import pandas as pd

# Dataset folder
DATA_DIR = Path("data/CIC-IDS2017")

print("Dataset folder:", DATA_DIR.resolve())

# Find CSV files
csv_files = sorted(DATA_DIR.glob("*.csv"))

print(f"\nNumber of CSV files found: {len(csv_files)}")

for file in csv_files:
    print(f"\nFile: {file.name}")
    print(f"Size: {file.stat().st_size / (1024**2):.2f} MB")

    # Read only the first 5 rows for initial inspection
    try:
        df = pd.read_csv(file, nrows=5, low_memory=False)
        print("Columns:", len(df.columns))
        print("First 10 columns:", df.columns[:10].tolist())

        if "Label" in df.columns:
            print("Sample labels:", df["Label"].unique().tolist())

    except Exception as error:
        print("Could not read file:", error)

print("\nInitial dataset inspection completed.")
