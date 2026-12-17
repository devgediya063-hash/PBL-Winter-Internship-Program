"""Persistent SQLite storage for real transaction prediction history."""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import DISPLAY_HISTORY_LIMIT, HISTORY_DB_PATH

DISPLAY_COLUMNS = [
    "transaction_id",
    "created_at",
    "source",
    "model_name",
    "tx_time",
    "amount",
    "predicted_class",
    "prediction_label",
    "fraud_probability",
    "fraud_probability_pct",
    "risk_level",
]


def generate_transaction_id() -> str:
    """Generate a globally unique Transaction ID for each prediction."""
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"TX-{stamp}-{suffix}"


def init_history_db(db_path: Path = HISTORY_DB_PATH) -> None:
    """Initialize the SQLite database and prediction_history table if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                model_name TEXT NOT NULL,
                tx_time REAL NOT NULL,
                amount REAL NOT NULL,
                predicted_class INTEGER NOT NULL,
                prediction_label TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                fraud_probability_pct REAL NOT NULL,
                risk_level TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_tx_id ON prediction_history (transaction_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_label ON prediction_history (prediction_label)"
        )
        conn.commit()


def insert_predictions(
    scored_df: pd.DataFrame,
    source: str,
    model_name: str,
    db_path: Path = HISTORY_DB_PATH,
) -> list[str]:
    """Insert scored real predictions into SQLite and return generated Transaction IDs."""
    init_history_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tx_ids: list[str] = []
    records: list[tuple[Any, ...]] = []

    for _, row in scored_df.iterrows():
        tx_id = generate_transaction_id()
        tx_ids.append(tx_id)
        prob = float(row["Fraud_Probability"])
        records.append(
            (
                tx_id,
                now_str,
                str(source),
                str(model_name),
                float(row["Time"]),
                float(row["Amount"]),
                int(row["Predicted_Class"]),
                str(row["Prediction_Label"]),
                prob,
                round(prob * 100.0, 4),
                str(row["Risk_Level"]),
            )
        )

    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO prediction_history (
                transaction_id,
                created_at,
                source,
                model_name,
                tx_time,
                amount,
                predicted_class,
                prediction_label,
                fraud_probability,
                fraud_probability_pct,
                risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()

    return tx_ids


def get_history_summary(db_path: Path = HISTORY_DB_PATH) -> dict[str, int]:
    """Return total, genuine, and fraud counts across the entire SQLite database."""
    init_history_db(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END), 0) AS genuine_count,
                COALESCE(SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END), 0) AS fraud_count
            FROM prediction_history
            """
        ).fetchone()
    return {
        "total_count": int(row[0]),
        "genuine_count": int(row[1]),
        "fraud_count": int(row[2]),
    }


def fetch_latest_history(
    limit: int = DISPLAY_HISTORY_LIMIT,
    search_tx_id: str = "",
    prediction_filter: list[str] | None = None,
    sort_order: str = "Latest First",
    db_path: Path = HISTORY_DB_PATH,
) -> pd.DataFrame:
    """
    Fetch at most the latest `limit` (default 25) matching records from SQLite.

    Older records beyond `limit` are excluded from the displayed list but remain
    preserved inside the SQLite database.
    """
    init_history_db(db_path)
    if prediction_filter is not None and len(prediction_filter) == 0:
        return pd.DataFrame(columns=DISPLAY_COLUMNS)

    clauses: list[str] = []
    params: list[Any] = []

    search_clean = search_tx_id.strip().upper()
    if search_clean:
        clauses.append("UPPER(transaction_id) LIKE ?")
        params.append(f"%{search_clean}%")

    if prediction_filter:
        placeholders = ", ".join(["?"] * len(prediction_filter))
        clauses.append(f"prediction_label IN ({placeholders})")
        params.extend(prediction_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    outer_dir = "ASC" if sort_order == "Oldest First" else "DESC"

    sql = f"""
        SELECT
            transaction_id,
            created_at,
            source,
            model_name,
            tx_time,
            amount,
            predicted_class,
            prediction_label,
            fraud_probability,
            fraud_probability_pct,
            risk_level
        FROM (
            SELECT *
            FROM prediction_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        )
        ORDER BY id {outer_dir}
    """
    params.append(int(limit))

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=params)

    return df


def fetch_all_history(db_path: Path = HISTORY_DB_PATH) -> pd.DataFrame:
    """Fetch all records stored in SQLite (used for full audit export)."""
    init_history_db(db_path)
    sql = """
        SELECT
            transaction_id,
            created_at,
            source,
            model_name,
            tx_time,
            amount,
            predicted_class,
            prediction_label,
            fraud_probability,
            fraud_probability_pct,
            risk_level
        FROM prediction_history
        ORDER BY id DESC
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def clear_all_history(db_path: Path = HISTORY_DB_PATH) -> None:
    """Delete all stored prediction records from SQLite."""
    init_history_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()
