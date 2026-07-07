"""Streamlit app for exploring the content-based and collaborative movie recommenders."""

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.collaborative import CollabRecommender  # noqa: E402
from src.content_based import ContentRecommender  # noqa: E402
from src.data_prep import PROCESSED_DATA_DIR, save_processed  # noqa: E402

EVAL_RESULTS_PATH = PROJECT_ROOT / "docs" / "evaluation_results.csv"
DEFAULT_MOVIE = "Toy Story (1995)"

ALGO_KEYS = {
    "Content-Based": "content",
    "Collaborative (SVD)": "svd",
    "Collaborative (KNN)": "knn",
}
SCORE_COLUMNS = {
    "content": ("similarity", "Similarity", 0.0, 1.0),
    "svd": ("predicted_rating", "Predicted Rating", 0.5, 5.0),
    "knn": ("predicted_rating", "Predicted Rating", 0.5, 5.0),
}

EXPLANATION = """
**Content-based filtering** builds a "content soup" for each movie from its genres and
aggregated user tags, vectorizes it with TF-IDF, and recommends movies whose vectors are
most similar (cosine similarity) — either to a single movie you pick, or to a profile built
from the movies you've rated highly. It never needs anyone else's ratings, so it handles
brand-new or rarely-rated movies just fine, but it can only match on content metadata, not
on "people who liked X also liked Y."

**Collaborative filtering** (SVD or user-based KNN, via the Surprise library) learns
directly from the rating matrix instead: SVD factorizes users and movies into latent taste
vectors, while KNN finds users with similar rating patterns to yours. Both need enough
rating history to work — they can't say anything about a movie nobody has rated yet — but
when that history exists, they're substantially more accurate. See the **Compare Approaches**
tab for the actual numbers: collaborative filtering wins decisively on ranking accuracy,
while content-based wins decisively on catalog coverage.
"""


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Regenerate the cleaned parquet files and load ratings, movies, and tags. Cached for the process lifetime."""
    save_processed()
    ratings = pd.read_parquet(PROCESSED_DATA_DIR / "ratings.parquet")
    movies = pd.read_parquet(PROCESSED_DATA_DIR / "movies.parquet")
    tags = pd.read_parquet(PROCESSED_DATA_DIR / "tags.parquet")
    return ratings, movies, tags


@st.cache_data
def load_eval_results() -> Optional[pd.DataFrame]:
    """Load the comparison table saved by notebooks/02_evaluation.ipynb, or None if it hasn't been run yet."""
    if EVAL_RESULTS_PATH.exists():
        return pd.read_csv(EVAL_RESULTS_PATH)
    return None


@st.cache_resource
def get_content_model() -> ContentRecommender:
    """Fit (once) and cache the content-based recommender."""
    _, movies, tags = load_data()
    return ContentRecommender().fit(movies, tags)


@st.cache_resource
def get_collab_model(algo: str) -> CollabRecommender:
    """Fit (once per distinct ``algo``) and cache a collaborative-filtering recommender.

    Args:
        algo: ``"svd"`` or ``"knn"``, as accepted by ``CollabRecommender``.
    """
    ratings, movies, _ = load_data()
    return CollabRecommender(algo=algo).fit(ratings, movies)


def format_genres(genres: list[str]) -> str:
    """Render a movie's genre list as a comma-separated string for display."""
    return ", ".join(genres) if len(genres) else "(no genres listed)"


def enrich_with_movie_info(recs: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Re-derive title/genres/year from movies_df (single source of truth) alongside whichever score column recs has."""
    score_cols = [c for c in recs.columns if c not in ("movieId", "title", "genres", "year")]
    base = recs[["movieId", *score_cols]]
    enriched = base.merge(movies[["movieId", "title", "genres", "year"]], on="movieId", how="left")
    enriched["genres"] = enriched["genres"].apply(format_genres)
    return enriched[["title", "genres", "year", *score_cols]]


def get_recommendations(algo_label: str, user_id: int, ratings: pd.DataFrame, n: int) -> pd.DataFrame:
    """Dispatch to the content-based or collaborative recommender named by ``algo_label``.

    Args:
        algo_label: One of the keys of ``ALGO_KEYS`` (e.g. ``"Collaborative (SVD)"``).
        user_id: The user to recommend movies to.
        ratings: Full ratings DataFrame (only used for the content-based path).
        n: Number of recommendations to return.

    Returns:
        DataFrame of recommendations from the selected model (see
        ``ContentRecommender.recommend_for_user`` / ``CollabRecommender.recommend_for_user``).
    """
    algo_key = ALGO_KEYS[algo_label]
    if algo_key == "content":
        return get_content_model().recommend_for_user(user_id, ratings, n=n)
    return get_collab_model(algo_key).recommend_for_user(user_id, n=n)


def get_user_top_rated(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return a user's n highest-rated movies (title, genres, year, rating), for display context."""
    top = ratings.loc[ratings["userId"] == user_id, ["movieId", "rating"]].sort_values("rating", ascending=False).head(n)
    top = top.merge(movies[["movieId", "title", "genres", "year"]], on="movieId", how="left")
    top["genres"] = top["genres"].apply(format_genres)
    return top[["title", "genres", "year", "rating"]]


def render_table(df: pd.DataFrame, score_col: str, score_label: str, score_min: float, score_max: float, key: str) -> None:
    """Render a recommendations DataFrame with sensible column formatting (progress bar on the score column)."""
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Title", width="large"),
            "genres": st.column_config.TextColumn("Genres", width="medium"),
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "rating": st.column_config.NumberColumn("Rating", format="%.1f"),
            score_col: st.column_config.ProgressColumn(
                score_label, format="%.3f", min_value=score_min, max_value=score_max
            ),
        },
        key=key,
    )


def render_similar_to_movie(movies: pd.DataFrame, n: int) -> None:
    """Render the "Similar to a movie" mode: a movie picker and its content-based nearest neighbors."""
    st.subheader("Find movies similar to one you already like")

    titles = sorted(movies["title"].unique())
    default_index = titles.index(DEFAULT_MOVIE) if DEFAULT_MOVIE in titles else 0
    selected_title = st.selectbox("Choose a movie", titles, index=default_index)

    with st.spinner("Computing similar movies..."):
        try:
            recs = get_content_model().recommend_similar(selected_title, n=n)
        except ValueError as exc:
            st.error(str(exc))
            return

    display_df = enrich_with_movie_info(recs, movies)
    render_table(display_df, "similarity", "Similarity", 0.0, 1.0, key="similar_movie_table")


def render_for_user(ratings: pd.DataFrame, movies: pd.DataFrame, algo_label: str, n: int) -> None:
    """Render the "For a user" mode: a user picker, their top-rated movies, then algorithm-driven recommendations."""
    st.subheader("Recommendations for a specific user")

    user_ids = sorted(ratings["userId"].unique())
    user_id = st.selectbox("Choose a user ID", user_ids, key="for_user_uid")

    st.markdown(f"**User {user_id}'s top-rated movies**")
    top_rated = get_user_top_rated(user_id, ratings, movies)
    st.dataframe(
        top_rated,
        hide_index=True,
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Title", width="large"),
            "genres": st.column_config.TextColumn("Genres", width="medium"),
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "rating": st.column_config.NumberColumn("Rating", format="%.1f"),
        },
        key="for_user_top_rated",
    )

    st.markdown(f"**Recommendations — {algo_label}**")
    with st.spinner(f"Fitting {algo_label} and computing recommendations..."):
        try:
            recs = get_recommendations(algo_label, user_id, ratings, n)
        except ValueError as exc:
            st.warning(str(exc))
            return

    score_col, score_label, score_min, score_max = SCORE_COLUMNS[ALGO_KEYS[algo_label]]
    display_df = enrich_with_movie_info(recs, movies)
    render_table(display_df, score_col, score_label, score_min, score_max, key="for_user_recs_table")


def render_compare_tab(ratings: pd.DataFrame, movies: pd.DataFrame, n: int) -> None:
    """Render the "Compare Approaches" tab: content-based vs. SVD side by side, plus saved evaluation metrics."""
    st.subheader("Compare Content-Based vs. Collaborative (SVD) for the same user")

    user_ids = sorted(ratings["userId"].unique())
    user_id = st.selectbox("Choose a user ID", user_ids, key="compare_uid")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Content-Based**")
        with st.spinner("Computing..."):
            try:
                recs = get_recommendations("Content-Based", user_id, ratings, n)
                render_table(enrich_with_movie_info(recs, movies), "similarity", "Similarity", 0.0, 1.0, key="compare_content_table")
            except ValueError as exc:
                st.warning(str(exc))

    with col2:
        st.markdown("**Collaborative (SVD)**")
        with st.spinner("Computing..."):
            recs = get_recommendations("Collaborative (SVD)", user_id, ratings, n)
            render_table(enrich_with_movie_info(recs, movies), "predicted_rating", "Predicted Rating", 0.5, 5.0, key="compare_svd_table")

    st.divider()
    st.markdown("**Evaluation metrics** (chronological train/test split, from `notebooks/02_evaluation.ipynb`)")
    eval_results = load_eval_results()
    if eval_results is None:
        st.info("Run `notebooks/02_evaluation.ipynb` first to generate `docs/evaluation_results.csv`.")
        return

    st.dataframe(
        eval_results,
        hide_index=True,
        width="stretch",
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "rmse": st.column_config.NumberColumn("RMSE", format="%.3f"),
            "mae": st.column_config.NumberColumn("MAE", format="%.3f"),
            "precision_at_k": st.column_config.NumberColumn("Precision@10", format="%.4f"),
            "recall_at_k": st.column_config.NumberColumn("Recall@10", format="%.4f"),
            "ndcg_at_k": st.column_config.NumberColumn("NDCG@10", format="%.4f"),
            "catalog_coverage": st.column_config.NumberColumn("Catalog Coverage", format="percent"),
        },
        key="compare_eval_table",
    )


def main() -> None:
    """Entry point: page config, sidebar controls, and the Recommender / Compare Approaches tabs."""
    st.set_page_config(page_title="Movie Recommender", layout="wide")

    st.title("Movie Recommender")
    st.caption("Content-based and collaborative-filtering recommendations over the MovieLens ml-latest-small dataset.")

    ratings, movies, _ = load_data()
    st.caption(f"{movies['movieId'].nunique():,} movies · {ratings['userId'].nunique():,} users · {len(ratings):,} ratings")

    with st.expander("How do these recommendations work?"):
        st.markdown(EXPLANATION)

    with st.sidebar:
        st.header("Options")
        mode = st.radio("Recommendation mode", ["Similar to a movie", "For a user"])

        algo_label = "Collaborative (SVD)"
        if mode == "For a user":
            algo_label = st.selectbox("Algorithm", list(ALGO_KEYS.keys()), index=1)

        n = st.slider("Number of results", min_value=5, max_value=20, value=10)

    tab_recommend, tab_compare = st.tabs(["Recommender", "Compare Approaches"])

    with tab_recommend:
        if mode == "Similar to a movie":
            render_similar_to_movie(movies, n)
        else:
            render_for_user(ratings, movies, algo_label, n)

    with tab_compare:
        render_compare_tab(ratings, movies, n)


if __name__ == "__main__":
    main()
