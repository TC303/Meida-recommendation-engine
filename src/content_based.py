"""Content-based recommendation using TF-IDF over genres and user-contributed tags."""

import difflib
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class ContentRecommender:
    """Recommends movies from a TF-IDF "content soup" of each movie's genres + aggregated tags.

    Two recommendation modes are supported once fitted:

    * :meth:`recommend_similar` -- movies most similar to a single given title.
    * :meth:`recommend_for_user` -- movies most similar to a user's own taste
      profile, built from the movies they've rated highly.

    Attributes:
        movies: The fitted movie catalog (one row per movie), including the
            derived ``soup`` text column. ``None`` until :meth:`fit` is called.
        vectorizer: The fitted ``TfidfVectorizer``. ``None`` until :meth:`fit`
            is called.
        tfidf_matrix: The TF-IDF matrix, one row per movie in the same order
            as ``movies``. ``None`` until :meth:`fit` is called.
    """

    def __init__(self) -> None:
        """Construct an unfitted recommender; call :meth:`fit` before using it."""
        self.movies: Optional[pd.DataFrame] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[spmatrix] = None
        self._movieid_to_idx: Optional[pd.Series] = None
        self._titles_lower: Optional[dict[str, int]] = None

    def fit(self, movies_df: pd.DataFrame, tags_df: pd.DataFrame) -> "ContentRecommender":
        """Build the per-movie content soup (genres + aggregated tags) and its TF-IDF matrix.

        Args:
            movies_df: Movie catalog with ``movieId``, ``title``, and
                ``genres`` (list[str]) columns, as returned by
                :func:`src.data_prep.load_movies`.
            tags_df: User tags with ``movieId`` and ``tag`` columns, as
                returned by :func:`src.data_prep.load_tags`.

        Returns:
            ``self``, so ``fit`` can be chained with construction, e.g.
            ``ContentRecommender().fit(movies, tags)``.
        """
        self.movies = movies_df.reset_index(drop=True).copy()

        tag_soup = tags_df.groupby("movieId")["tag"].agg(" ".join).reset_index(name="tag_soup")
        self.movies = self.movies.merge(tag_soup, on="movieId", how="left")
        self.movies["tag_soup"] = self.movies["tag_soup"].fillna("")

        # Strip spaces/hyphens from genre tokens so "Sci-Fi" / "Film-Noir" survive as single
        # tokens instead of splitting into generic words like "sci", "fi", "film", "noir".
        genre_soup = self.movies["genres"].apply(
            lambda genres: " ".join(g.replace("-", "").replace(" ", "").lower() for g in genres)
        )
        self.movies["soup"] = genre_soup + " " + self.movies["tag_soup"]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies["soup"])

        self._movieid_to_idx = pd.Series(self.movies.index, index=self.movies["movieId"])
        self._titles_lower = {
            title.lower(): movie_id
            for title, movie_id in zip(self.movies["title"], self.movies["movieId"])
        }

        return self

    def _match_title(self, query: str) -> int:
        """Resolve a possibly partial/misspelled query to a movieId via exact -> substring -> fuzzy matching.

        Args:
            query: A movie title, or a partial/lowercase/misspelled version of one.

        Returns:
            The ``movieId`` of the best-matching movie.

        Raises:
            ValueError: If no movie title is even a fuzzy match for ``query``.
        """
        query_lower = query.strip().lower()

        if query_lower in self._titles_lower:
            return self._titles_lower[query_lower]

        substring_matches = [
            title_lower for title_lower in self._titles_lower if query_lower in title_lower
        ]
        if substring_matches:
            best = min(substring_matches, key=len)
            return self._titles_lower[best]

        close = difflib.get_close_matches(query_lower, self._titles_lower.keys(), n=1, cutoff=0.6)
        if close:
            return self._titles_lower[close[0]]

        raise ValueError(f"No movie found matching {query!r}")

    def _similar_to_vector(self, vector: spmatrix, exclude_idx: set[int], n: int) -> pd.DataFrame:
        """Rank all fitted movies by cosine similarity to ``vector`` and return the top ``n``.

        Args:
            vector: A ``1 x n_features`` sparse vector in the same TF-IDF space
                as ``self.tfidf_matrix`` (either one movie's row, or a blended
                user-profile vector).
            exclude_idx: Row indices (into ``self.movies``) to exclude from the
                results, e.g. the query movie itself, or movies the user has
                already seen.
            n: Number of recommendations to return.

        Returns:
            DataFrame with columns ``movieId``, ``title``, ``genres``, and
            ``similarity`` (cosine similarity in ``[0, 1]``), sorted descending
            by similarity.
        """
        sim_scores = linear_kernel(vector, self.tfidf_matrix).ravel()

        order = np.argsort(-sim_scores)
        order = [i for i in order if i not in exclude_idx][:n]

        result = self.movies.iloc[order][["movieId", "title", "genres"]].copy()
        result["similarity"] = sim_scores[order]
        return result.reset_index(drop=True)

    def recommend_similar(self, movie_title: str, n: int = 10) -> pd.DataFrame:
        """Recommend movies similar to a given title, by cosine similarity of content.

        Args:
            movie_title: A movie title to search for. Matching is fuzzy/partial
                (case-insensitive substring match first, then closest-match
                fallback), so e.g. ``"toy story"`` resolves to
                ``"Toy Story (1995)"``.
            n: Number of recommendations to return.

        Returns:
            DataFrame with columns ``movieId``, ``title``, ``genres``, and
            ``similarity``, sorted descending by similarity. The queried movie
            itself is excluded.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If ``movie_title`` doesn't match (even fuzzily) any
                movie in the catalog.
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Call fit() before recommend_similar().")

        movie_id = self._match_title(movie_title)
        idx = self._movieid_to_idx[movie_id]

        return self._similar_to_vector(self.tfidf_matrix[idx], exclude_idx={idx}, n=n)

    def recommend_for_user(self, user_id: int, ratings_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        """Recommend unseen movies most similar to a user's profile.

        The profile is the rating-weighted average TF-IDF vector of every
        movie the user rated 4.0 or higher.

        Args:
            user_id: The user to build a profile for and recommend to.
            ratings_df: Ratings DataFrame with ``userId``, ``movieId``, and
                ``rating`` columns. Used both to build the profile and to
                determine which movies the user has already seen (and should
                therefore be excluded from recommendations).
            n: Number of recommendations to return.

        Returns:
            DataFrame with columns ``movieId``, ``title``, ``genres``, and
            ``similarity`` (of each candidate movie to the user's profile
            vector), sorted descending by similarity. Movies the user has
            already rated (at any rating) are excluded.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If ``user_id`` has no ratings at all, or no ratings
                >= 4.0 to build a profile from.
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Call fit() before recommend_for_user().")

        user_ratings = ratings_df[ratings_df["userId"] == user_id]
        if user_ratings.empty:
            raise ValueError(f"No ratings found for user {user_id}")

        liked = user_ratings[user_ratings["rating"] >= 4.0]
        liked_idx = liked["movieId"].map(self._movieid_to_idx).dropna().astype(int)
        if liked_idx.empty:
            raise ValueError(f"No ratings >= 4.0 found for user {user_id} to build a profile from")

        weights = liked.loc[liked_idx.index, "rating"].to_numpy()
        vectors = self.tfidf_matrix[liked_idx.to_numpy()]
        profile = csr_matrix(vectors.T.dot(weights).reshape(1, -1) / weights.sum())

        seen_idx = set(user_ratings["movieId"].map(self._movieid_to_idx).dropna().astype(int))
        return self._similar_to_vector(profile, exclude_idx=seen_idx, n=n)
