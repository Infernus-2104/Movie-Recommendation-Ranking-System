"""Train, compare, and persist movie-rating prediction models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - handled at runtime for optional installs
    XGBRegressor = None

from src.data_preprocessing import (
    generate_eda_plots,
    generate_statistics,
    get_feature_columns,
    handle_missing_values,
    load_movies,
    load_ratings,
    save_statistics,
    train_test_feature_split,
)
from src.evaluate import (
    evaluate_ranking_quality,
    regression_metrics,
    save_model_comparison_plots,
)


RANDOM_STATE = 42


def build_models() -> dict[str, object]:
    """Return the regressors used for comparison."""
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return models


def train_and_evaluate(
    data_dir: str | Path = "data",
    results_dir: str | Path = "results",
) -> tuple[pd.DataFrame, str]:
    """Run the full modeling pipeline and save artifacts."""
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(data_dir)
    movies = load_movies(data_dir)
    ratings, movies = handle_missing_values(ratings, movies)

    stats = generate_statistics(ratings)
    save_statistics(stats, results_dir)
    generate_eda_plots(ratings, movies, results_dir)

    train_df, test_df, feature_artifacts = train_test_feature_split(ratings)
    feature_columns = get_feature_columns()
    x_train = train_df[feature_columns]
    y_train = train_df["rating"]
    x_test = test_df[feature_columns]
    y_test = test_df["rating"]

    model_results = []
    trained_models = {}

    for model_name, model in build_models().items():
        print(f"Training {model_name}...")
        model.fit(x_train, y_train)
        predictions = model.predict(x_test).clip(1, 5)

        scored_test = test_df[["user_id", "movie_id", "rating"]].copy()
        scored_test["predicted_rating"] = predictions
        scored_test.to_csv(results_dir / f"{slugify(model_name)}_predictions.csv", index=False)

        metrics = regression_metrics(y_test.to_numpy(), predictions)
        ranking_metrics = evaluate_ranking_quality(scored_test, k=10)
        model_results.append({"model": model_name, **metrics, **ranking_metrics})
        trained_models[model_name] = model

    results = pd.DataFrame(model_results).sort_values("RMSE").reset_index(drop=True)
    results.to_csv(results_dir / "model_results.csv", index=False)
    save_model_comparison_plots(results, results_dir)

    best_model_name = str(results.iloc[0]["model"])
    artifact = {
        "model": trained_models[best_model_name],
        "model_name": best_model_name,
        "feature_columns": feature_columns,
        "feature_artifacts": feature_artifacts,
        "movies": movies,
        "ratings": ratings,
        "results": results,
    }
    joblib.dump(artifact, results_dir / "best_model.joblib")

    with (results_dir / "best_model_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_model": best_model_name,
                "selection_metric": "Lowest RMSE",
                "metrics": results.iloc[0].to_dict(),
            },
            file,
            indent=2,
        )

    return results, best_model_name


def slugify(value: str) -> str:
    """Create a filesystem-friendly model name."""
    return value.lower().replace(" ", "_").replace("-", "_")


if __name__ == "__main__":
    final_results, best_model = train_and_evaluate()
    print("\nFinal Results Table")
    print(final_results.to_string(index=False))
    print(f"\nBest model: {best_model}")
