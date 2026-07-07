"""Smoke tests for CollabRecommender, fit on the real cleaned MovieLens ratings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.collaborative import CollabRecommender
from src.data_prep import PROCESSED_DATA_DIR, save_processed


def _load_cleaned():
    save_processed()
    ratings = pd.read_parquet(PROCESSED_DATA_DIR / "ratings.parquet")
    movies = pd.read_parquet(PROCESSED_DATA_DIR / "movies.parquet")
    return ratings, movies


def test_predict_rating_in_range():
    ratings, movies = _load_cleaned()
    model = CollabRecommender(algo="svd").fit(ratings, movies)

    user_id = ratings["userId"].iloc[0]
    movie_id = ratings["movieId"].iloc[0]
    pred = model.predict_rating(user_id, movie_id)

    assert 0.5 <= pred <= 5.0


def test_recommend_for_user_excludes_seen():
    ratings, movies = _load_cleaned()
    model = CollabRecommender(algo="svd").fit(ratings, movies)

    user_id = ratings["userId"].iloc[0]
    seen_titles = set(
        movies.merge(ratings[ratings["userId"] == user_id], on="movieId")["title"]
    )

    recs = model.recommend_for_user(user_id, n=10)

    assert len(recs) == 10
    assert not set(recs["title"]) & seen_titles
