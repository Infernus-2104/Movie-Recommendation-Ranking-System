"""Model and ranking evaluation utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute rating-prediction metrics."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def precision_at_k(recommended_relevance: list[int], k: int) -> float:
    """Compute Precision@K from a binary relevance list ordered by recommendation rank."""
    top_k = recommended_relevance[:k]
    if not top_k:
        return 0.0
    return float(np.sum(top_k) / len(top_k))


def recall_at_k(recommended_relevance: list[int], total_relevant: int, k: int) -> float:
    """Compute Recall@K."""
    if total_relevant == 0:
        return 0.0
    return float(np.sum(recommended_relevance[:k]) / total_relevant)


def ndcg_at_k(recommended_relevance: list[int], k: int) -> float:
    """Compute binary NDCG@K."""
    relevance = np.asarray(recommended_relevance[:k], dtype=float)
    if relevance.size == 0:
        return 0.0

    discounts = np.log2(np.arange(2, relevance.size + 2))
    dcg = np.sum(relevance / discounts)
    ideal = np.sort(relevance)[::-1]
    idcg = np.sum(ideal / discounts)
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_ranking_quality(
    scored_test: pd.DataFrame,
    k: int = 10,
    relevance_threshold: int = 4,
) -> dict[str, float]:
    """Evaluate Precision@K, Recall@K, and NDCG@K across users in the test set."""
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for _, group in scored_test.groupby("user_id"):
        ranked = group.sort_values("predicted_rating", ascending=False)
        relevance = (ranked["rating"] >= relevance_threshold).astype(int).tolist()
        total_relevant = int((group["rating"] >= relevance_threshold).sum())

        precision_scores.append(precision_at_k(relevance, k))
        recall_scores.append(recall_at_k(relevance, total_relevant, k))
        ndcg_scores.append(ndcg_at_k(relevance, k))

    return {
        f"Precision@{k}": float(np.mean(precision_scores)) if precision_scores else 0.0,
        f"Recall@{k}": float(np.mean(recall_scores)) if recall_scores else 0.0,
        f"NDCG@{k}": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
    }


def save_model_comparison_plots(results: pd.DataFrame, output_dir: str | Path = "results") -> None:
    """Save model-comparison and RMSE bar charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_results = results.sort_values("RMSE")

    plt.figure(figsize=(10, 5))
    x = np.arange(len(sorted_results))
    width = 0.25
    plt.bar(x - width, sorted_results["RMSE"], width, label="RMSE")
    plt.bar(x, sorted_results["MAE"], width, label="MAE")
    plt.bar(x + width, sorted_results["R2"], width, label="R2")
    plt.xticks(x, sorted_results["model"], rotation=20, ha="right")
    plt.title("Model Comparison")
    plt.ylabel("Metric Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(sorted_results["model"], sorted_results["RMSE"], color="#1f9d75")
    plt.title("RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "rmse_comparison.png", dpi=150)
    plt.close()
