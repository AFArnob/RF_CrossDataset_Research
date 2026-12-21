
from pathlib import Path
import sqlite3
import pandas as pd

db = Path("results/tables/cross_file_audit_temp.sqlite")
out = Path("results/tables")
con = sqlite3.connect(db)

try:
    query = """
    SELECT
        feature_hash,
        COUNT(DISTINCT file_name) AS file_count,
        COUNT(DISTINCT label) AS label_count,
        GROUP_CONCAT(DISTINCT label) AS labels,
        GROUP_CONCAT(DISTINCT file_name) AS files
    FROM records
    GROUP BY feature_hash
    HAVING COUNT(DISTINCT file_name) > 1
       AND COUNT(DISTINCT label) > 1
    """

    conflicts = pd.read_sql_query(query, con)

    print("Total conflicting groups:", len(conflicts))
    print("\nLabel combinations:")
    print(
        conflicts["labels"]
        .value_counts(dropna=False)
        .head(30)
        .to_string()
    )

    print("\nGroups by number of files:")
    print(conflicts["file_count"].value_counts().sort_index().to_string())

    conflicts.to_csv(
        out / "verified_cross_file_conflicts.csv",
        index=False
    )
    print("\nSaved:", (out / "verified_cross_file_conflicts.csv").resolve())

finally:
    con.close()

