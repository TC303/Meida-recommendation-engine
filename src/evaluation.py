"""Rigorous comparison of the content-based and collaborative recommenders.

Methodology: a chronological, per-user train/test split (more realistic than a random
split, since it never lets the model train on a rating that happened after one it's
being tested against). Collaborative filtering is scored on rating accuracy (RMSE/MAE);
both recommenders are scored on ranking quality (Precision/Recall/NDCG@k) against
test-set ratings >= 4.0, plus catalog coverage to surface the popularity-bias tradeoff.
"""

from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from src.collaborative import CollabRecommender
from src.content_based import ContentRecommender

RELEVANCE_THRESHOLD = 4.0


def chronological_train_test_split(
    ratings_df: pd.DataFrame, test_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ``test_frac`` of ratings (by timestamp) as the test set.

    Splitting per-user (rather than globally at random) means the split respects
    each user's own timeline, so training never uses a rating that happened after
    one it's later evaluated against.

    Args:
        ratings_df: Ratings DataFrame with ``userId``, ``movieId``, ``rating``,
            and ``timestamp`` columns.
        test_frac: Fraction of each user's ratings (rounded down) to hold out
            as test data.

    Returns:
        A ``(train_df, test_df)`` tuple. Every user present in ``ratings_df``
        appears in both, provided they have enough ratings for ``test_frac``
        to hold out at least one.
    """
    df = ratings_df.sort_values(["userId", "timestamp"]).reset_index(drop=True)

    rank = df.groupby("userId").cumcount()
    n_per_user = df.groupby("userId")["userId"].transform("size")
    cutoff = np.floor(n_per_user * (1 - test_frac)).astype(int)
    is_test = rank >= cutoff

    train = df.loc[~is_test].reset_index(drop=True)
    test = df.loc[is_test].reset_index(drop=True)
    return train, test


def rating_accuracy(model: CollabRecommender, test_df: pd.DataFrame) -> dict[str, float]:
    """Compute RMSE and MAE of a fitted CollabRecommender's predictions against test-set truth.

    Args:
        model: A ``CollabRecommender`` that has already been fit.
        test_df: Held-out ratings with ``userId``, ``movieId``, and ``rating``
            columns.

    Returns:
        Dict with keys ``"rmse"`` and ``"mae"``.
    """
    preds = np.array([model.predict_rating(u, m) for u, m in zip(test_df["userId"], test_df["movieId"])])
    actual = test_df["rating"].to_numpy()
    errors = preds - actual
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
    }


def _dcg(relevances: list[float]) -> float:
    """Discounted cumulative gain: sum of relevances, each discounted by log2(rank + 1)."""
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(recommended_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Normalized discounted cumulative gain at k, with binary relevance.

    Args:
        recommended_ids: Recommended item ids, in ranked order (best first).
        relevant_ids: The set of ids considered relevant (ground truth) for
            this user.
        k: Cutoff -- only the first ``k`` recommended ids are considered.

    Returns:
        NDCG@k in ``[0, 1]``: 1.0 if all relevant items are ranked first, 0.0
        if ``relevant_ids`` is empty or none of the top-``k`` recommendations
        are relevant.
    """
    dcg = _dcg([1 if mid in relevant_ids else 0 for mid in recommended_ids[:k]])
    idcg = _dcg([1] * min(k, len(relevant_ids)))
    return dcg / idcg if idcg > 0 else 0.0


class RankingResult(NamedTuple):
    """Aggregate ranking-quality metrics returned by :func:`ranking_metrics_at_k`."""

    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    recommended_movie_ids: set[int]


def ranking_metrics_at_k(
    get_topn: Callable[[int, int], Optional[list[int]]], test_df: pd.DataFrame, k: int = 10
) -> RankingResult:
    """Average Precision@k/Recall@k/NDCG@k over users with >=1 relevant test item.

    A test-set rating >= :data:`RELEVANCE_THRESHOLD` counts as "relevant". Users
    with no relevant test items are skipped (recall would be undefined for them).

    Args:
        get_topn: Callable ``get_topn(user_id, k) -> list[movieId] | None`` that
            returns a user's top-k recommended movie ids, or ``None`` if no
            recommendation could be produced for that user (e.g. no profile to
            build from) -- such users are skipped rather than counted as a
            zero score.
        test_df: Held-out ratings with ``userId``, ``movieId``, and ``rating``
            columns.
        k: Cutoff for all three metrics.

    Returns:
        A :class:`RankingResult` with the mean Precision@k, Recall@k, and
        NDCG@k across evaluated users, plus the union of every recommended
        movie id (for computing catalog coverage).
    """
    precisions, recalls, ndcgs = [], [], []
    recommended_union: set[int] = set()

    relevant_by_user = test_df.loc[test_df["rating"] >= RELEVANCE_THRESHOLD].groupby("userId")["movieId"].apply(set)

    for user_id, relevant_ids in relevant_by_user.items():
        topn = get_topn(user_id, k)
        if topn is None:
            continue

        recommended_union.update(topn)
        hits = sum(1 for mid in topn if mid in relevant_ids)

        precisions.append(hits / k)
        recalls.append(hits / len(relevant_ids))
        ndcgs.append(ndcg_at_k(topn, relevant_ids, k))

    return RankingResult(
        precision_at_k=float(np.mean(precisions)) if precisions else 0.0,
        recall_at_k=float(np.mean(recalls)) if recalls else 0.0,
        ndcg_at_k=float(np.mean(ndcgs)) if ndcgs else 0.0,
        recommended_movie_ids=recommended_union,
    )


def catalog_coverage(recommended_movie_ids: set[int], total_catalog_size: int) -> float:
    """Fraction of the full movie catalog that appears in anyone's top-k recommendations.

    Args:
        recommended_movie_ids: Union of every movie id recommended to any user
            (e.g. :attr:`RankingResult.recommended_movie_ids`).
        total_catalog_size: Total number of distinct movies in the catalog.

    Returns:
        A value in ``[0, 1]``; 0.0 if ``total_catalog_size`` is 0.
    """
    return len(recommended_movie_ids) / total_catalog_size if total_catalog_size else 0.0


def _content_topn(model: ContentRecommender, train_df: pd.DataFrame, user_id: int, n: int) -> Optional[list[int]]:
    """``get_topn`` adapter for :class:`ContentRecommender`, for use with :func:`ranking_metrics_at_k`."""
    try:
        recs = model.recommend_for_user(user_id, train_df, n=n)
    except ValueError:
        return None
    return recs["movieId"].tolist()


def _collab_topn(model: CollabRecommender, user_id: int, n: int) -> list[int]:
    """``get_topn`` adapter for :class:`CollabRecommender`, for use with :func:`ranking_metrics_at_k`."""
    return model.recommend_for_user(user_id, n=n)["movieId"].tolist()


def compare_all(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    tags_df: pd.DataFrame,
    k: int = 10,
    test_frac: float = 0.2,
) -> pd.DataFrame:
    """Chronologically split, fit both recommenders on train, and return a tidy comparison table.

    Args:
        ratings_df: Cleaned ratings, as produced by
            :func:`src.data_prep.save_processed`.
        movies_df: Movie catalog, as returned by
            :func:`src.data_prep.load_movies`.
        tags_df: User tags, as returned by :func:`src.data_prep.load_tags`.
        k: Cutoff for the ranking metrics (Precision/Recall/NDCG@k).
        test_frac: Fraction of each user's ratings to hold out; see
            :func:`chronological_train_test_split`.

    Returns:
        A two-row DataFrame (one row per model: ``"Content-Based"`` and
        ``"Collaborative (SVD)"``) with columns ``model``, ``rmse``, ``mae``
        (``NaN`` for content-based, which doesn't predict ratings),
        ``precision_at_k``, ``recall_at_k``, ``ndcg_at_k``, and
        ``catalog_coverage``.
    """
    train_df, test_df = chronological_train_test_split(ratings_df, test_frac=test_frac)

    content_model = ContentRecommender().fit(movies_df, tags_df)
    collab_model = CollabRecommender(algo="svd").fit(train_df, movies_df)

    rating_acc = rating_accuracy(collab_model, test_df)

    content_ranking = ranking_metrics_at_k(
        lambda uid, n: _content_topn(content_model, train_df, uid, n), test_df, k=k
    )
    collab_ranking = ranking_metrics_at_k(
        lambda uid, n: _collab_topn(collab_model, uid, n), test_df, k=k
    )

    total_catalog_size = movies_df["movieId"].nunique()

    rows = [
        {
            "model": "Content-Based",
            "rmse": np.nan,
            "mae": np.nan,
            "precision_at_k": content_ranking.precision_at_k,
            "recall_at_k": content_ranking.recall_at_k,
            "ndcg_at_k": content_ranking.ndcg_at_k,
            "catalog_coverage": catalog_coverage(content_ranking.recommended_movie_ids, total_catalog_size),
        },
        {
            "model": "Collaborative (SVD)",
            "rmse": rating_acc["rmse"],
            "mae": rating_acc["mae"],
            "precision_at_k": collab_ranking.precision_at_k,
            "recall_at_k": collab_ranking.recall_at_k,
            "ndcg_at_k": collab_ranking.ndcg_at_k,
            "catalog_coverage": catalog_coverage(collab_ranking.recommended_movie_ids, total_catalog_size),
        },
    ]

    return pd.DataFrame(rows)
