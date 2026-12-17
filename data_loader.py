"""Data loading, schema validation, deduplication, and stratified splitting."""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_PATH, FEATURE_COLS, RANDOM_STATE, TARGET_COL, TEST_SIZE


def load_raw_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the credit card CSV dataset and validate required columns."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    expected_cols = set(FEATURE_COLS + [TARGET_COL])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    return df


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """
    Deduplicate exact duplicate transactions and perform a stratified train-test split.

    Removing exact duplicates before splitting prevents identical rows from appearing
    in both training and test sets (data leakage).
    """
    raw_rows = len(df)
    raw_fraud = int((df[TARGET_COL] == 1).sum())

    df_clean = df.drop_duplicates().reset_index(drop=True)
    clean_rows = len(df_clean)
    duplicates_removed = raw_rows - clean_rows
    clean_fraud = int((df_clean[TARGET_COL] == 1).sum())
    clean_genuine = int((df_clean[TARGET_COL] == 0).sum())

    X = df_clean[FEATURE_COLS]
    y = df_clean[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "raw_fraud": raw_fraud,
        "duplicates_removed": duplicates_removed,
        "clean_rows": clean_rows,
        "clean_genuine": clean_genuine,
        "clean_fraud": clean_fraud,
        "train_rows": len(X_train),
        "train_genuine": int((y_train == 0).sum()),
        "train_fraud": int((y_train == 1).sum()),
        "test_rows": len(X_test),
        "test_genuine": int((y_test == 0).sum()),
        "test_fraud": int((y_test == 1).sum()),
        "test_size": test_size,
        "random_state": random_state,
    }

    return X_train, X_test, y_train, y_test, stats
