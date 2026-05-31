"""Data loading, preprocessing, feature engineering, and EDA utilities."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
RANDOM_STATE = 42


def ensure_movielens_100k(data_dir: str | Path = "data") -> Path:
    """Download and extract MovieLens 100K if it is not already available."""
    data_dir = Path(data_dir)
    extracted_dir = data_dir / "ml-100k"
    ratings_file = extracted_dir / "u.data"

    if ratings_file.exists():
        return extracted_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ml-100k.zip"
    print("Downloading MovieLens 100K dataset...")
    urlretrieve(DATA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(data_dir)

    return extracted_dir


def load_ratings(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load the MovieLens 100K ratings table."""
    ml_dir = ensure_movielens_100k(data_dir)
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    ratings = pd.read_csv(ml_dir / "u.data", sep="\t", names=columns, encoding="latin-1")
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")
    return ratings


def load_movies(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load movie metadata from MovieLens 100K."""
    ml_dir = ensure_movielens_100k(data_dir)
    columns = [
        "movie_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western",
    ]
    movies = pd.read_csv(
        ml_dir / "u.item",
        sep="|",
        names=columns,
        encoding="latin-1",
        usecols=["movie_id", "title", "release_date"],
    )
    movies["release_year"] = pd.to_datetime(
        movies["release_date"], errors="coerce"
    ).dt.year.fillna(0).astype(int)
    return movies


def handle_missing_values(ratings: pd.DataFrame, movies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cleaned ratings and movie frames with basic missing-value handling."""
    ratings = ratings.dropna(subset=["user_id", "movie_id", "rating"]).copy()
    movies = movies.copy()
    movies["title"] = movies["title"].fillna("Unknown Title")
    movies["release_year"] = movies["release_year"].fillna(0).astype(int)
    return ratings, movies


def create_features(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Create collaborative filtering aggregate features from explicit ratings."""
    feature_frame = ratings.copy()
    global_avg = float(feature_frame["rating"].mean())

    user_stats = feature_frame.groupby("user_id")["rating"].agg(
        user_avg_rating="mean",
        user_rating_count="count",
    )
    movie_stats = feature_frame.groupby("movie_id")["rating"].agg(
        movie_avg_rating="mean",
        movie_popularity="count",
    )

    feature_frame = feature_frame.merge(user_stats, on="user_id", how="left")
    feature_frame = feature_frame.merge(movie_stats, on="movie_id", how="left")
    feature_frame["global_avg_rating"] = global_avg

    artifacts = {
        "global_avg_rating": global_avg,
        "user_stats": user_stats.reset_index(),
        "movie_stats": movie_stats.reset_index(),
    }
    return feature_frame, artifacts


def train_test_feature_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Split ratings, then compute aggregate features from training data only."""
    train_raw, test_raw = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
        stratify=ratings["rating"],
    )

    train_features, artifacts = create_features(train_raw)
    test_features = apply_feature_artifacts(test_raw, artifacts)
    return train_features, test_features, artifacts


def apply_feature_artifacts(ratings: pd.DataFrame, artifacts: dict[str, object]) -> pd.DataFrame:
    """Apply training aggregate features to any ratings-like frame."""
    global_avg = float(artifacts["global_avg_rating"])
    user_stats = pd.DataFrame(artifacts["user_stats"])
    movie_stats = pd.DataFrame(artifacts["movie_stats"])

    featured = ratings.copy()
    featured = featured.merge(user_stats, on="user_id", how="left")
    featured = featured.merge(movie_stats, on="movie_id", how="left")
    featured["user_avg_rating"] = featured["user_avg_rating"].fillna(global_avg)
    featured["movie_avg_rating"] = featured["movie_avg_rating"].fillna(global_avg)
    featured["movie_popularity"] = featured["movie_popularity"].fillna(0)
    featured["user_rating_count"] = featured["user_rating_count"].fillna(0)
    featured["global_avg_rating"] = global_avg
    return featured


def get_feature_columns() -> list[str]:
    """Return the numeric model feature columns used by all regressors."""
    return [
        "user_id",
        "movie_id",
        "user_avg_rating",
        "movie_avg_rating",
        "movie_popularity",
        "user_rating_count",
        "global_avg_rating",
    ]


def generate_statistics(ratings: pd.DataFrame) -> dict[str, object]:
    """Generate core EDA statistics for reporting."""
    return {
        "number_of_users": int(ratings["user_id"].nunique()),
        "number_of_movies": int(ratings["movie_id"].nunique()),
        "number_of_ratings": int(len(ratings)),
        "global_average_rating": round(float(ratings["rating"].mean()), 4),
        "rating_distribution": {
            int(k): int(v) for k, v in ratings["rating"].value_counts().sort_index().items()
        },
    }


def save_statistics(stats: dict[str, object], output_dir: str | Path = "results") -> None:
    """Persist EDA statistics as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "dataset_statistics.json").open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)


def generate_eda_plots(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    output_dir: str | Path = "results",
) -> None:
    """Create and save required EDA visualizations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    ratings["rating"].hist(bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], edgecolor="black")
    plt.title("Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.xticks([1, 2, 3, 4, 5])
    plt.tight_layout()
    plt.savefig(output_dir / "rating_distribution.png", dpi=150)
    plt.close()

    popular = (
        ratings.groupby("movie_id")["rating"]
        .count()
        .rename("rating_count")
        .reset_index()
        .merge(movies[["movie_id", "title"]], on="movie_id", how="left")
        .sort_values("rating_count", ascending=False)
        .head(10)
        .sort_values("rating_count")
    )

    plt.figure(figsize=(10, 6))
    plt.barh(popular["title"], popular["rating_count"], color="#2f6fbd")
    plt.title("Top Popular Movies by Number of Ratings")
    plt.xlabel("Number of Ratings")
    plt.tight_layout()
    plt.savefig(output_dir / "top_popular_movies.png", dpi=150)
    plt.close()
