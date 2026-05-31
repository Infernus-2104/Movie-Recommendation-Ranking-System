# Movie Recommendation Ranking System

An end-to-end machine learning project that predicts user ratings for movies and ranks unseen movies by predicted preference score. The system uses the MovieLens 100K dataset, trains multiple regression models, evaluates rating prediction and ranking quality, and serves personalized recommendations in a Streamlit app.

## Problem Statement

Users interact with only a small subset of a movie catalog. This project builds a recommendation ranking system that learns from historical user-movie ratings, predicts how much a user may like unseen movies, and returns the Top-K movies with the highest predicted ratings.

## Dataset

- Dataset: MovieLens 100K
- Source: https://grouplens.org/datasets/movielens/100k/
- Size: 100,000 ratings from 943 users on 1,682 movies
- Rating scale: 1 to 5
- Files used: `u.data` for ratings and `u.item` for movie metadata

The training script downloads the dataset automatically from GroupLens if `data/ml-100k/u.data` is not present.

## Architecture

```text
movie-recommendation-ranking/
|
+-- data/                      # Downloaded MovieLens files
+-- notebooks/                 # Optional exploratory notebooks
+-- src/
|   +-- data_preprocessing.py  # Loading, cleaning, EDA, feature engineering
|   +-- train_models.py        # Model training, prediction, artifact saving
|   +-- evaluate.py            # Regression and ranking metrics
|   +-- recommend.py           # Top-K recommendation ranking function
+-- app.py                     # Streamlit application
+-- requirements.txt
+-- README.md
+-- results/                   # Metrics, predictions, plots, trained model
```

## Features Engineered

- User average rating
- User rating count
- Movie average rating
- Movie popularity score, measured as number of ratings
- Global average rating
- User ID and movie ID as numeric interaction identifiers

Aggregate features are computed from the training split and applied to validation/test candidates to reduce leakage.

## Models Used

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

The best model is selected automatically based on the lowest test RMSE and saved as `results/best_model.joblib`.

## Evaluation Metrics

Rating prediction metrics:

- RMSE
- MAE
- R2 Score

Ranking quality metrics:

- Precision@K
- Recall@K
- NDCG@K

## Visualizations

The training pipeline saves these figures to `results/`:

- `rating_distribution.png`
- `model_comparison.png`
- `top_popular_movies.png`
- `rmse_comparison.png`

## How to Run

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Train all models and generate outputs:

```bash
python -m src.train_models
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Recommendation Function

The project exposes the required recommendation function:

```python
from src.recommend import recommend_movies

top_10 = recommend_movies(user_id=1, top_k=10)
print(top_10)
```

Returned columns:

- `movie_id`
- `title`
- `predicted_rating`
- `movie_popularity`

## Results

After training, the final model comparison table is saved at:

```text
results/model_results.csv
```

Example columns:

| model | RMSE | MAE | R2 | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Best model appears here after training | generated | generated | generated | generated | generated | generated |

The best-model summary is saved at:

```text
results/best_model_summary.json
```

## Screenshots

Add screenshots of the Streamlit app here after running:

- Home screen with model leaderboard
- Top 10 recommendations table
- Saved visualization section

## Future Improvements

- Add matrix factorization or neural collaborative filtering.
- Add content-based genre and release-year features.
- Use time-aware validation instead of random splitting.
- Add hyperparameter tuning with cross-validation.
- Deploy the Streamlit app to Streamlit Community Cloud or another hosting platform.
- Add user and movie embedding features for stronger ranking performance.

## Resume Bullet Points

- Developed a movie recommendation ranking system using collaborative filtering features and ensemble machine learning models on the MovieLens dataset.
- Engineered user and movie interaction features and trained Random Forest and XGBoost models for personalized rating prediction.
- Ranked unseen movies based on predicted preference scores and generated Top-K recommendations.
- Evaluated recommendation quality using RMSE, MAE, Precision@K, Recall@K, and NDCG metrics.
