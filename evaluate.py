"""Model evaluation metrics and comparison visualizations."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def evaluate_model(
    model_name: str,
    pipeline: Any,
    X_test,
    y_test,
    train_seconds: float,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the untouched test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    precisions, recalls, _ = precision_recall_curve(y_test, y_prob)
    pr_auc_ap = float(average_precision_score(y_test, y_prob))
    pr_auc_trapz = float(auc(recalls, precisions))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    # Downsample PR curve points cleanly for lightweight JSON storage
    step = max(1, len(recalls) // 250)
    sampled_recalls = recalls[::step].round(5).tolist()
    sampled_precisions = precisions[::step].round(5).tolist()
    if sampled_recalls[-1] != float(round(recalls[-1], 5)):
        sampled_recalls.append(float(round(recalls[-1], 5)))
        sampled_precisions.append(float(round(precisions[-1], 5)))

    return {
        "model_name": model_name,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "pr_auc": round(pr_auc_ap, 4),
        "pr_auc_trapz": round(pr_auc_trapz, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "train_seconds": round(train_seconds, 2),
        "pr_curve": {
            "recall": sampled_recalls,
            "precision": sampled_precisions,
        },
        "_cm_array": cm,
        "_full_recalls": recalls,
        "_full_precisions": precisions,
    }


def save_evaluation_charts(results: list[dict[str, Any]], output_dir: Path) -> None:
    """Save Confusion Matrix grid and Precision-Recall / metric comparison charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrices (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for ax, res in zip(axes, results):
        cm = res["_cm_array"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Genuine (0)", "Pred Fraud (1)"],
            yticklabels=["Actual Genuine (0)", "Actual Fraud (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{res['model_name']}\n"
            f"Precision={res['precision']:.4f} | Recall={res['recall']:.4f} | F1={res['f1_score']:.4f}",
            fontsize=11,
            fontweight="bold",
        )
    fig.suptitle("Confusion Matrices on Untouched Stratified Test Set", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Precision-Recall Curves + Metric Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    palette = ["#6C757D", "#F4A261", "#2A9D8F", "#E63946"]
    for res, color in zip(results, palette):
        axes[0].plot(
            res["_full_recalls"],
            res["_full_precisions"],
            label=f"{res['model_name']} (PR-AUC = {res['pr_auc']:.4f})",
            linewidth=2.2,
            color=color,
        )
    axes[0].set_title("Precision-Recall Curves (Test Set)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recall (Fraud Caught)")
    axes[0].set_ylabel("Precision (Alarm Accuracy)")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(loc="lower left")

    metrics_names = ["precision", "recall", "f1_score", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    x = np.arange(len(results))
    width = 0.19
    bar_colors = ["#264653", "#2A9D8F", "#E9C46A", "#E76F51"]

    for i, (m_key, m_label, color) in enumerate(zip(metrics_names, metric_labels, bar_colors)):
        vals = [res[m_key] for res in results]
        bars = axes[1].bar(x + (i - 1.5) * width, vals, width, label=m_label, color=color)
        for bar, v in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    axes[1].set_title("Model Performance Comparison", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([res["model_name"] for res in results], rotation=12)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Score")
    axes[1].legend(loc="upper left", ncol=2)

    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison_charts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
