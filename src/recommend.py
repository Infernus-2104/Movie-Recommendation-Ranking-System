"""Recommendation ranking functions."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.data_preprocessing import apply_feature_artifacts


def load_recommender_artifact(results_dir: str | Path = "results") -> dict[str, object]:
    """Load the persisted best-model artifact."""
    artifact_path = Path(results_dir) / "best_model.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(
            "No trained model artifact found. Run `python -m src.train_models` first."
        )
    return joblib.load(artifact_path)


def recommend_movies(
    user_id: int,
    top_k: int = 10,
    results_dir: str | Path = "results",
) -> pd.DataFrame:
    """Rank unseen movies for a user and return the Top-K recommendations."""
    artifact = load_recommender_artifact(results_dir)
    return recommend_from_artifact(user_id=user_id, top_k=top_k, artifact=artifact)


def recommend_from_artifact(user_id: int, top_k: int, artifact: dict[str, object]) -> pd.DataFrame:
    """Generate recommendations using an already-loaded artifact."""
    model = artifact["model"]
    movies = pd.DataFrame(artifact["movies"])
    ratings = pd.DataFrame(artifact["ratings"])
    feature_columns = list(artifact["feature_columns"])
    feature_artifacts = artifact["feature_artifacts"]

    all_movie_ids = set(movies["movie_id"].unique())
    seen_movie_ids = set(ratings.loc[ratings["user_id"] == user_id, "movie_id"].unique())
    unseen_movie_ids = sorted(all_movie_ids - seen_movie_ids)

    if not unseen_movie_ids:
        return pd.DataFrame(columns=["movie_id", "title", "predicted_rating", "movie_popularity"])

    candidates = pd.DataFrame({"user_id": user_id, "movie_id": unseen_movie_ids})
    candidates["rating"] = 0
    candidates["timestamp"] = pd.Timestamp.utcnow()
    candidate_features = apply_feature_artifacts(candidates, feature_artifacts)
    predictions = model.predict(candidate_features[feature_columns]).clip(1, 5)

    ranked = candidate_features[["movie_id", "movie_popularity"]].copy()
    ranked["predicted_rating"] = predictions
    ranked = ranked.merge(movies[["movie_id", "title"]], on="movie_id", how="left")
    ranked = ranked.sort_values(
        ["predicted_rating", "movie_popularity"],
        ascending=[False, False],
    )

    return ranked[["movie_id", "title", "predicted_rating", "movie_popularity"]].head(top_k)


if __name__ == "__main__":
    recommendations = recommend_movies(user_id=1, top_k=10)
    print(recommendations.to_string(index=False))
