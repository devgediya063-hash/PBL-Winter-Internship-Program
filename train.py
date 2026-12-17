"""Training pipeline with leakage-free preprocessing, SMOTE, and model selection."""

import json
import time
from typing import Any

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    METRICS_CSV_PATH,
    METRICS_JSON_PATH,
    RANDOM_STATE,
    SAMPLE_TEST_PATH,
    TARGET_COL,
)
from src.data_loader import load_raw_dataset, prepare_train_test_data
from src.evaluate import evaluate_model, save_evaluation_charts
from src.preprocessing import build_preprocessor


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return the four candidate classifiers with reproducible settings."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def build_training_pipeline(model: Any, random_state: int = RANDOM_STATE) -> ImbPipeline:
    """
    Build an imblearn Pipeline: Preprocessor -> SMOTE -> Classifier.

    SMOTE is applied automatically ONLY during .fit() on training data and skipped
    during .predict() / .predict_proba() on test or inference data.
    """
    return ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=random_state)),
            ("classifier", model),
        ]
    )


def save_sample_test_cases(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path=SAMPLE_TEST_PATH,
    n_per_class: int = 10,
) -> None:
    """Save balanced real test-set examples for dashboard demonstration."""
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    genuine_samples = test_df[test_df[TARGET_COL] == 0].sample(n=n_per_class, random_state=RANDOM_STATE)
    fraud_samples = test_df[test_df[TARGET_COL] == 1].sample(n=n_per_class, random_state=RANDOM_STATE)
    combined = pd.concat([genuine_samples, fraud_samples], ignore_index=True)
    combined.to_csv(output_path, index=False)


def run_training_experiment() -> dict[str, Any]:
    """Run the full training, evaluation, comparison, and artifact-saving workflow."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and validating dataset...")
    df_raw = load_raw_dataset()
    X_train, X_test, y_train, y_test, data_stats = prepare_train_test_data(df_raw)

    print(
        f"   Raw rows: {data_stats['raw_rows']:,} | Duplicates removed: {data_stats['duplicates_removed']:,} | "
        f"Clean rows: {data_stats['clean_rows']:,}"
    )
    print(
        f"   Train split: {data_stats['train_rows']:,} "
        f"(Genuine={data_stats['train_genuine']:,}, Fraud={data_stats['train_fraud']:,})"
    )
    print(
        f"   Test split : {data_stats['test_rows']:,} "
        f"(Genuine={data_stats['test_genuine']:,}, Fraud={data_stats['test_fraud']:,})"
    )
    print(
        f"   SMOTE will balance ONLY training data to ~{data_stats['train_genuine'] * 2:,} rows "
        f"({data_stats['train_genuine']:,} per class); test set stays untouched."
    )

    models = get_candidate_models()
    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, ImbPipeline] = {}

    print("\n2. Training and evaluating models...")
    for name, clf in models.items():
        print(f"   -> Training {name}...")
        pipeline = build_training_pipeline(clf)
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        metrics = evaluate_model(name, pipeline, X_test, y_test, train_seconds=elapsed)
        results.append(metrics)
        trained_pipelines[name] = pipeline

        print(
            f"      Done in {metrics['train_seconds']:.2f}s | "
            f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"CM=[TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}]"
        )

    # Select best model primarily by PR-AUC, then F1-score
    best_result = max(results, key=lambda r: (r["pr_auc"], r["f1_score"]))
    best_name = best_result["model_name"]
    best_pipeline = trained_pipelines[best_name]

    print(f"\n3. Selected Best Model: {best_name} (PR-AUC={best_result['pr_auc']:.4f}, F1={best_result['f1_score']:.4f})")

    # Save artifacts
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    save_evaluation_charts(results, ARTIFACTS_DIR)
    save_sample_test_cases(X_test, y_test)

    serializable_results = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in results
    ]

    summary_table = pd.DataFrame([
        {
            "Model": r["model_name"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1_score"],
            "PR-AUC": r["pr_auc"],
            "TN": r["tn"],
            "FP": r["fp"],
            "FN": r["fn"],
            "TP": r["tp"],
            "Train Seconds": r["train_seconds"],
        }
        for r in serializable_results
    ])
    summary_table.to_csv(METRICS_CSV_PATH, index=False)

    payload = {
        "dataset_stats": {
            **data_stats,
            "smote_train_rows_per_class": data_stats["train_genuine"],
            "smote_train_total_rows": data_stats["train_genuine"] * 2,
        },
        "best_model_name": best_name,
        "selection_criterion": "Highest PR-AUC (tie-broken by F1-Score) on untouched stratified test set",
        "models": serializable_results,
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n4. Saved artifacts:")
    print(f"   - Pipeline   : {BEST_MODEL_PATH}")
    print(f"   - Metrics    : {METRICS_JSON_PATH}")
    print(f"   - Table CSV  : {METRICS_CSV_PATH}")
    print(f"   - Test Sample: {SAMPLE_TEST_PATH}")

    return payload


if __name__ == "__main__":
    run_training_experiment()
