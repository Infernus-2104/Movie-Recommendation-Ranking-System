"""Streamlit app for the Movie Recommendation Ranking System."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.recommend import load_recommender_artifact, recommend_from_artifact


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


st.set_page_config(
    page_title="Movie Recommendation Ranking System",
    layout="wide",
)


@st.cache_resource
def cached_artifact() -> dict[str, object]:
    """Load trained model artifacts once per Streamlit session."""
    return load_recommender_artifact(RESULTS_DIR)


def main() -> None:
    st.title("Movie Recommendation Ranking System")
    st.caption("Personalized Top-K movie ranking with MovieLens 100K and machine learning.")

    try:
        artifact = cached_artifact()
    except FileNotFoundError:
        st.error("Model artifact not found. Train the project first with `python -m src.train_models`.")
        st.stop()

    ratings = pd.DataFrame(artifact["ratings"])
    results = pd.DataFrame(artifact["results"])
    min_user = int(ratings["user_id"].min())
    max_user = int(ratings["user_id"].max())

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Best Model", str(artifact["model_name"]))
    col_b.metric("Users", f"{ratings['user_id'].nunique():,}")
    col_c.metric("Movies", f"{ratings['movie_id'].nunique():,}")

    st.divider()

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Choose User")
        user_id = st.number_input(
            "User ID",
            min_value=min_user,
            max_value=max_user,
            value=min_user,
            step=1,
        )
        top_k = st.slider("Number of recommendations", min_value=5, max_value=25, value=10)
        run_button = st.button("Generate Recommendations", type="primary", use_container_width=True)

        st.subheader("Model Leaderboard")
        st.dataframe(
            results.round(4),
            hide_index=True,
            use_container_width=True,
        )

    with right:
        st.subheader("Top Movie Recommendations")
        if run_button:
            recommendations = recommend_from_artifact(int(user_id), int(top_k), artifact)
            if recommendations.empty:
                st.warning("This user has already rated every movie in the catalog.")
            else:
                display = recommendations.copy()
                display["predicted_rating"] = display["predicted_rating"].round(3)
                display["movie_popularity"] = display["movie_popularity"].astype(int)
                display = display.rename(
                    columns={
                        "movie_id": "Movie ID",
                        "title": "Movie Title",
                        "predicted_rating": "Predicted Rating",
                        "movie_popularity": "Popularity Score",
                    }
                )
                st.dataframe(display, hide_index=True, use_container_width=True)
                st.bar_chart(
                    display.set_index("Movie Title")["Predicted Rating"],
                    use_container_width=True,
                )
        else:
            st.info("Enter a user ID and generate recommendations.")

    st.divider()
    st.subheader("Saved Visualizations")
    images = [
        ("Rating Distribution", RESULTS_DIR / "rating_distribution.png"),
        ("Model Comparison", RESULTS_DIR / "model_comparison.png"),
        ("Top Popular Movies", RESULTS_DIR / "top_popular_movies.png"),
        ("RMSE Comparison", RESULTS_DIR / "rmse_comparison.png"),
    ]

    image_cols = st.columns(2)
    for index, (caption, image_path) in enumerate(images):
        with image_cols[index % 2]:
            if image_path.exists():
                st.image(str(image_path), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
