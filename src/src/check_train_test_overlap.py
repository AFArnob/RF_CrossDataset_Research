
from pathlib import Path
import sqlite3
import pandas as pd

DB_PATH = Path("results/tables/cross_file_audit_temp.sqlite")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"Audit database not found: {DB_PATH.resolve()}"
    )

con = sqlite3.connect(DB_PATH)

try:
    placeholders = ",".join(["?"] * len(TEST_FILES))

    query = f"""
    SELECT
        COUNT(*) AS shared_train_test_groups,
        SUM(CASE WHEN n_labels > 1 THEN 1 ELSE 0 END)
            AS shared_groups_with_label_conflicts
    FROM (
        SELECT
            feature_hash,
            MAX(
                CASE WHEN file_name IN ({placeholders})
                     THEN 1 ELSE 0 END
            ) AS has_test,
            MAX(
                CASE WHEN file_name NOT IN ({placeholders})
                     THEN 1 ELSE 0 END
            ) AS has_train,
            COUNT(DISTINCT label) AS n_labels
        FROM records
        GROUP BY feature_hash
    )
    WHERE has_test = 1 AND has_train = 1
    """

    params = TEST_FILES + TEST_FILES
    overall = pd.read_sql_query(query, con, params=params)

    print("=== TRAIN–TEST FEATURE OVERLAP ===")
    print(overall.to_string(index=False))

    results = []

    for test_file in TEST_FILES:
        query = f"""
        SELECT
            COUNT(*) AS shared_groups,
            SUM(CASE WHEN n_labels > 1 THEN 1 ELSE 0 END)
                AS shared_groups_with_label_conflicts
        FROM (
            SELECT
                feature_hash,
                MAX(CASE WHEN file_name = ? THEN 1 ELSE 0 END)
                    AS has_this_test_file,
                MAX(CASE WHEN file_name NOT IN ({placeholders})
                         THEN 1 ELSE 0 END) AS has_train,
                COUNT(DISTINCT label) AS n_labels
            FROM records
            GROUP BY feature_hash
        )
        WHERE has_this_test_file = 1 AND has_train = 1
        """

        params = [test_file] + TEST_FILES
        row = pd.read_sql_query(query, con, params=params).iloc[0]

        results.append({
            "test_file": test_file,
            "shared_groups": int(row["shared_groups"] or 0),
            "shared_groups_with_label_conflicts": int(
                row["shared_groups_with_label_conflicts"] or 0
            ),
        })

    detail = pd.DataFrame(results)
    detail.to_csv(
        OUT_DIR / "train_test_overlap_summary.csv",
        index=False
    )

    print("\n=== OVERLAP BY TEST FILE ===")
    print(detail.to_string(index=False))
    print(
        "\nSaved:",
        (OUT_DIR / "train_test_overlap_summary.csv").resolve()
    )

finally:
    con.close()
