"""Unit tests for the ratings-cleaning functions in src.data_prep.

Uses small synthetic DataFrame fixtures (not the real MovieLens dataset) so these run
fast and deterministically.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.data_prep import clean_ratings, filter_sparse


@pytest.fixture
def ratings_with_duplicates_and_bad_values() -> pd.DataFrame:
    """(userId=1, movieId=10) is rated twice (the more recent should win); two ratings fall outside [0.5, 5.0]."""
    return pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 3],
            "movieId": [10, 10, 11, 12, 10, 10],
            "rating": [4.0, 5.0, 6.0, 0.1, 3.0, 4.5],
            "timestamp": [100, 200, 150, 160, 120, 130],
        }
    )


def test_clean_ratings_drops_out_of_range_ratings(ratings_with_duplicates_and_bad_values):
    cleaned = clean_ratings(ratings_with_duplicates_and_bad_values)

    assert cleaned["rating"].between(0.5, 5.0).all()
    assert not ((cleaned["userId"] == 1) & (cleaned["movieId"].isin([11, 12]))).any()


def test_clean_ratings_keeps_most_recent_duplicate(ratings_with_duplicates_and_bad_values):
    cleaned = clean_ratings(ratings_with_duplicates_and_bad_values)

    row = cleaned[(cleaned["userId"] == 1) & (cleaned["movieId"] == 10)]
    assert len(row) == 1
    assert row["rating"].iloc[0] == 5.0
    assert row["timestamp"].iloc[0] == 200


def test_clean_ratings_leaves_no_duplicate_pairs(ratings_with_duplicates_and_bad_values):
    cleaned = clean_ratings(ratings_with_duplicates_and_bad_values)

    assert not cleaned.duplicated(subset=["userId", "movieId"]).any()


def test_clean_ratings_row_count(ratings_with_duplicates_and_bad_values):
    # 6 rows in: drop 2 out-of-range rows + collapse 1 duplicate pair into 1 -> 3 rows out.
    cleaned = clean_ratings(ratings_with_duplicates_and_bad_values)
    assert len(cleaned) == 3


def test_filter_sparse_cascades_across_iterations():
    """User 1 starts with 3 ratings (meets the min_user_ratings=3 threshold), but one of
    them is for a movie rated only once overall. Once that sparse movie is dropped, user 1
    falls to 2 ratings and should ALSO be dropped on the next pass -- a single, non-iterative
    pass would incorrectly leave user 1's other two ratings in place.
    """
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
            "movieId": [100, 101, 102, 100, 101, 103, 100, 101, 103, 100, 101],
            "rating": [4.0] * 11,
            "timestamp": list(range(11)),
        }
    )

    result = filter_sparse(ratings, min_user_ratings=3, min_movie_ratings=2)

    assert set(result["userId"].unique()) == {2, 3}
    assert set(result["movieId"].unique()) == {100, 101, 103}
    assert len(result) == 6
    assert (result["userId"].value_counts() >= 3).all()
    assert (result["movieId"].value_counts() >= 2).all()


def test_filter_sparse_leaves_already_stable_input_unchanged():
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 11, 10, 11],
            "rating": [4.0, 3.0, 5.0, 2.0],
            "timestamp": [1, 2, 3, 4],
        }
    )

    result = filter_sparse(ratings, min_user_ratings=2, min_movie_ratings=2)

    assert len(result) == 4
    assert set(zip(result["userId"], result["movieId"])) == {(1, 10), (1, 11), (2, 10), (2, 11)}
