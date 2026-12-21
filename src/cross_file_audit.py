
from pathlib import Path
import sqlite3
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = OUT_DIR / "cross_file_audit_temp.sqlite"
SUMMARY_PATH = OUT_DIR / "cross_file_audit_summary.csv"
CONFLICTS_PATH = OUT_DIR / "cross_file_label_conflicts_sample.csv"

CHUNK_SIZE = 50_000

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")

# Establish a consistent feature-column order.
header = pd.read_csv(files[0], nrows=0, encoding="utf-8-sig")
header.columns = header.columns.str.strip()

if "Label" not in header.columns:
    raise ValueError("The CSV files must contain a Label column.")

feature_cols = [
    c for c in header.columns
    if c not in {"Label", "Fwd Header Length.1"}
]

# Start a fresh temporary database for this audit.
if DB_PATH.exists():
    DB_PATH.unlink()

con = sqlite3.connect(DB_PATH)
con.execute("""
    CREATE TABLE records (
        feature_hash TEXT NOT NULL,
        file_name TEXT NOT NULL,
        label TEXT NOT NULL,
        PRIMARY KEY (feature_hash, file_name, label)
    ) WITHOUT ROWID
""")
con.commit()

try:
    for file in files:
        print(f"\nProcessing: {file.name}")

        # Read one small chunk at a time.
        for chunk_no, df in enumerate(
            pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                low_memory=False,
                encoding="utf-8-sig"
            ),
            start=1
        ):
            df.columns = df.columns.str.strip()

            if "Label" not in df.columns:
                raise ValueError(f"Missing Label column in {file.name}")

            missing_cols = set(feature_cols) - set(df.columns)
            if missing_cols:
                raise ValueError(
                    f"{file.name} is missing feature columns: "
                    f"{sorted(missing_cols)}"
                )

            labels = df["Label"].astype("string").str.strip()
            valid = labels.notna() & labels.ne("")
            df = df.loc[valid]
            labels = labels.loc[valid]

            # Normalize feature columns to numeric values.
            X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

            # Make positive and negative infinity consistent with missing values.
            X = X.replace([float("inf"), float("-inf")], float("nan"))

            # Hash feature values only, excluding labels and the redundant column.
            hashes = pd.util.hash_pandas_object(
                X, index=False
            ).to_numpy()

            records = [
                (f"{int(h):016x}", file.name, str(label))
                for h, label in zip(hashes, labels)
            ]

            con.executemany(
                "INSERT OR IGNORE INTO records VALUES (?, ?, ?)",
                records
            )
            con.commit()

            print(f"  Finished chunk {chunk_no}")

    print("\nCalculating cross-file overlap...")

    # A shared vector appears in more than one distinct file.
    shared_count = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT feature_hash
            FROM records
            GROUP BY feature_hash
            HAVING COUNT(DISTINCT file_name) > 1
        )
    """).fetchone()[0]

    # Shared feature vectors associated with more than one label.
    conflict_count = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT feature_hash
            FROM records
            GROUP BY feature_hash
            HAVING COUNT(DISTINCT file_name) > 1
               AND COUNT(DISTINCT label) > 1
        )
    """).fetchone()[0]

    summary = pd.DataFrame([{
        "csv_files_audited": len(files),
        "chunk_size": CHUNK_SIZE,
        "shared_feature_vector_groups": shared_count,
        "shared_groups_with_multiple_labels": conflict_count,
    }])

    summary.to_csv(SUMMARY_PATH, index=False)

    # Save up to 1,000 examples of cross-file label conflicts.
    query = """
        SELECT
            feature_hash,
            COUNT(DISTINCT file_name) AS number_of_files,
            COUNT(DISTINCT label) AS number_of_labels,
            GROUP_CONCAT(DISTINCT file_name) AS files,
            GROUP_CONCAT(DISTINCT label) AS labels
        FROM records
        GROUP BY feature_hash
        HAVING COUNT(DISTINCT file_name) > 1
           AND COUNT(DISTINCT label) > 1
        LIMIT 1000
    """

    examples = pd.read_sql_query(query, con)
    examples.to_csv(CONFLICTS_PATH, index=False)

    print("\n=== CROSS-FILE AUDIT SUMMARY ===")
    print(summary.to_string(index=False))
    print("\nSummary saved to:", SUMMARY_PATH.resolve())
    print("Conflict sample saved to:", CONFLICTS_PATH.resolve())

finally:
    con.close()

print(
    "\nTemporary audit database retained at:\n",
    DB_PATH.resolve()
)
