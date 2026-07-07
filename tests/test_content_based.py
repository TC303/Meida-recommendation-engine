"""Smoke test for ContentRecommender, fit on the real MovieLens data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.content_based import ContentRecommender
from src.data_prep import load_movies, load_tags


def test_recommend_similar_toy_story():
    movies = load_movies()
    tags = load_tags()

    recommender = ContentRecommender().fit(movies, tags)
    results = recommender.recommend_similar("Toy Story", n=10)

    assert len(results) == 10
    assert "Toy Story (1995)" not in results["title"].values
