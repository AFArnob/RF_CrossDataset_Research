
from pathlib import Path
import sqlite3
import pandas as pd

db_path = Path("results/tables/cross_file_audit_temp.sqlite")
out_dir = Path("results/tables")
out_dir.mkdir(parents=True, exist_ok=True)

if not db_path.exists():
    raise FileNotFoundError(
        f"Audit database not found: {db_path.resolve()}"
    )

con = sqlite3.connect(db_path)

try:
    # Count groups by their distinct labels.
    query = """
    SELECT
        labels,
        COUNT(*) AS group_count
    FROM (
        SELECT
            feature_hash,
            GROUP_CONCAT(DISTINCT label) AS labels
        FROM records
        GROUP BY feature_hash
        HAVING COUNT(DISTINCT file_name) > 1
           AND COUNT(DISTINCT label) > 1
    )
    GROUP BY labels
    ORDER BY group_count DESC
    """

    label_summary = pd.read_sql_query(query, con)
    label_summary.to_csv(
        out_dir / "cross_file_conflict_label_summary.csv",
        index=False
    )

    # Count conflicts by file pair.
    query = """
    SELECT
        file_pair,
        COUNT(*) AS conflicting_groups
    FROM (
        SELECT
            feature_hash,
            GROUP_CONCAT(DISTINCT file_name) AS file_pair,
            COUNT(DISTINCT file_name) AS n_files,
            COUNT(DISTINCT label) AS n_labels
        FROM records
        GROUP BY feature_hash
        HAVING n_files > 1 AND n_labels > 1
    )
    GROUP BY file_pair
    ORDER BY conflicting_groups DESC
    """

    file_summary = pd.read_sql_query(query, con)
    file_summary.to_csv(
        out_dir / "cross_file_conflict_file_summary.csv",
        index=False
    )

    print("=== CONFLICTING LABEL COMBINATIONS ===")
    print(label_summary.to_string(index=False))

    print("\n=== CONFLICTS BY FILE COMBINATION ===")
    print(file_summary.head(20).to_string(index=False))

    print("\nReports saved in:", out_dir.resolve())

finally:
    con.close()

