"""Data loading and preprocessing utilities for the movie recommender."""

import re
from pathlib import Path

import pandas as pd

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def load_ratings(filename: str = "ratings.csv") -> pd.DataFrame:
    """Load the raw ratings CSV from ``data/raw``.

    Args:
        filename: Name of the CSV file within ``data/raw`` to load.

    Returns:
        DataFrame with columns ``userId`` (int64), ``movieId`` (int64),
        ``rating`` (float64), and ``timestamp`` (datetime64, parsed from Unix
        epoch seconds).
    """
    df = pd.read_csv(
        RAW_DATA_DIR / filename,
        dtype={"userId": "int64", "movieId": "int64", "rating": "float64"},
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def load_movies(filename: str = "movies.csv") -> pd.DataFrame:
    """Load the raw movies CSV from ``data/raw``.

    Splits the pipe-delimited ``genres`` column into a list of strings and
    extracts the release year embedded in the title (e.g. ``"Toy Story (1995)"``)
    into its own nullable ``year`` column.

    Args:
        filename: Name of the CSV file within ``data/raw`` to load.

    Returns:
        DataFrame with columns ``movieId`` (int64), ``title`` (str),
        ``genres`` (list[str], empty for "(no genres listed)"), and ``year``
        (nullable Int64; ``pd.NA`` for the small number of titles with no
        parseable year).
    """
    df = pd.read_csv(RAW_DATA_DIR / filename)
    df["genres"] = df["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )
    df["year"] = df["title"].str.extract(YEAR_PATTERN)[0].astype("Int64")
    return df


def load_tags(filename: str = "tags.csv") -> pd.DataFrame:
    """Load the raw user-tags CSV from ``data/raw``.

    Args:
        filename: Name of the CSV file within ``data/raw`` to load.

    Returns:
        DataFrame with columns ``userId``, ``movieId``, ``tag`` (lowercased
        and stripped of surrounding whitespace), and ``timestamp``.
    """
    df = pd.read_csv(RAW_DATA_DIR / filename)
    df["tag"] = df["tag"].str.strip().str.lower()
    return df


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate (userId, movieId) pairs (keeping the most recent) and out-of-range ratings.

    Args:
        df: Ratings DataFrame with at least ``userId``, ``movieId``, ``rating``,
            and ``timestamp`` columns.

    Returns:
        A new DataFrame, re-sorted by (``userId``, ``movieId``) and with a
        fresh ``RangeIndex``, containing only ratings in ``[0.5, 5.0]`` and at
        most one row per (``userId``, ``movieId``) pair (the one with the
        latest ``timestamp``). Also prints a short summary of how many rows
        were dropped and why.
    """
    n_start = len(df)

    in_range = df["rating"].between(0.5, 5.0)
    n_out_of_range = int((~in_range).sum())
    df = df.loc[in_range]

    df = df.sort_values("timestamp")
    is_stale_dup = df.duplicated(subset=["userId", "movieId"], keep="last")
    n_duplicates = int(is_stale_dup.sum())
    df = df.loc[~is_stale_dup].sort_values(["userId", "movieId"]).reset_index(drop=True)

    print(
        f"clean_ratings: dropped {n_out_of_range} out-of-range rating(s), "
        f"{n_duplicates} duplicate (userId, movieId) pair(s) - kept most recent"
    )
    print(f"clean_ratings: {n_start} -> {len(df)} rows ({n_start - len(df)} dropped total)")

    return df


def filter_sparse(df: pd.DataFrame, min_user_ratings: int = 5, min_movie_ratings: int = 5) -> pd.DataFrame:
    """Remove users/movies below the rating-count thresholds, repeating until stable.

    Dropping sparse movies can push a user below their own threshold (and vice versa),
    so a single pass isn't enough -- iterate until nothing more is removed.

    Args:
        df: Ratings DataFrame with at least ``userId`` and ``movieId`` columns.
        min_user_ratings: Minimum number of ratings a user must have to be kept.
        min_movie_ratings: Minimum number of ratings a movie must have to be kept.

    Returns:
        A new DataFrame (fresh ``RangeIndex``) in which every remaining user has
        at least ``min_user_ratings`` ratings and every remaining movie has at
        least ``min_movie_ratings`` ratings.
    """
    while True:
        user_counts = df["userId"].value_counts()
        movie_counts = df["movieId"].value_counts()

        sparse_users = user_counts[user_counts < min_user_ratings].index
        sparse_movies = movie_counts[movie_counts < min_movie_ratings].index

        if sparse_users.empty and sparse_movies.empty:
            break

        df = df[~df["userId"].isin(sparse_users) & ~df["movieId"].isin(sparse_movies)]

    return df.reset_index(drop=True)


def save_processed(min_user_ratings: int = 5, min_movie_ratings: int = 5) -> None:
    """Load, clean, and filter ratings, then write ratings/movies/tags to ``data/processed`` as parquet.

    Movies and tags are written as loaded (unfiltered); only ratings go through
    :func:`clean_ratings` and :func:`filter_sparse`.

    Args:
        min_user_ratings: Passed through to :func:`filter_sparse`.
        min_movie_ratings: Passed through to :func:`filter_sparse`.
    """
    ratings = clean_ratings(load_ratings())
    ratings = filter_sparse(ratings, min_user_ratings=min_user_ratings, min_movie_ratings=min_movie_ratings)
    movies = load_movies()
    tags = load_tags()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ratings.to_parquet(PROCESSED_DATA_DIR / "ratings.parquet", index=False)
    movies.to_parquet(PROCESSED_DATA_DIR / "movies.parquet", index=False)
    tags.to_parquet(PROCESSED_DATA_DIR / "tags.parquet", index=False)

    print(f"save_processed: wrote ratings ({ratings.shape}), movies ({movies.shape}), tags ({tags.shape}) to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    loaders = {"ratings": load_ratings, "movies": load_movies, "tags": load_tags}

    for name, loader in loaders.items():
        df = loader()
        print(f"\n=== {name} ===")
        print("shape:", df.shape)
        print("\ndtypes:")
        print(df.dtypes)
        print("\nhead:")
        print(df.head())
