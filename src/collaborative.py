"""Collaborative filtering recommendation using the Surprise library."""

from typing import Optional, Union

import pandas as pd
from surprise import SVD, Dataset, KNNBasic, Reader
from surprise.model_selection import cross_validate
from surprise.trainset import Trainset

RATING_SCALE = (0.5, 5)


class CollabRecommender:
    """Recommends movies via collaborative filtering (SVD or user-based-cosine KNN) trained with Surprise.

    Attributes:
        algo_name: Either ``"svd"`` or ``"knn"``, as passed to the constructor.
        random_state: Random seed used when the algorithm is ``"svd"``.
        model: The underlying Surprise algorithm instance (``SVD`` or
            ``KNNBasic``), fitted in place by :meth:`fit`.
        data: The Surprise ``Dataset`` built from the ratings passed to
            :meth:`fit`. ``None`` until :meth:`fit` is called.
        trainset: The full Surprise ``Trainset`` the model was fit on.
            ``None`` until :meth:`fit` is called.
    """

    def __init__(self, algo: str = "svd", random_state: int = 42) -> None:
        """Build (but do not yet fit) a collaborative-filtering recommender.

        Args:
            algo: Which algorithm to use: ``"svd"`` for matrix factorization,
                or ``"knn"`` for user-based K-nearest-neighbors with cosine
                similarity.
            random_state: Random seed for the ``"svd"`` algorithm (ignored for
                ``"knn"``, which is deterministic given its inputs).

        Raises:
            ValueError: If ``algo`` is not ``"svd"`` or ``"knn"``.
        """
        if algo not in ("svd", "knn"):
            raise ValueError(f"Unknown algo {algo!r}; expected 'svd' or 'knn'")

        self.algo_name = algo
        self.random_state = random_state
        self.model: Union[SVD, KNNBasic] = self._build_model()

        self.data: Optional[Dataset] = None
        self.trainset: Optional[Trainset] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None

    def _build_model(self) -> Union[SVD, KNNBasic]:
        """Construct a fresh, untrained instance of the selected algorithm."""
        if self.algo_name == "svd":
            return SVD(random_state=self.random_state)
        return KNNBasic(sim_options={"name": "cosine", "user_based": True})

    def fit(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame) -> "CollabRecommender":
        """Load the (already-cleaned) ratings into a Surprise Dataset and train on the full trainset.

        Args:
            ratings_df: Ratings DataFrame with ``userId``, ``movieId``, and
                ``rating`` columns (values expected within ``RATING_SCALE``).
            movies_df: Movie catalog with at least ``movieId`` and ``title``
                columns, used later by :meth:`recommend_for_user` to attach
                titles to recommendations.

        Returns:
            ``self``, so ``fit`` can be chained with construction, e.g.
            ``CollabRecommender(algo="svd").fit(ratings, movies)``.
        """
        reader = Reader(rating_scale=RATING_SCALE)
        self.data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
        self.trainset = self.data.build_full_trainset()
        self.model.fit(self.trainset)

        self.ratings_df = ratings_df
        self.movies_df = movies_df
        return self

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict the rating a user would give a movie.

        Args:
            user_id: The user to predict for.
            movie_id: The movie to predict a rating for.

        Returns:
            The predicted rating, clipped by Surprise to ``RATING_SCALE``
            (i.e. always in ``[0.5, 5.0]``).

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.trainset is None:
            raise RuntimeError("Call fit() before predict_rating().")
        return self.model.predict(user_id, movie_id).est

    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Predict ratings for every movie the user hasn't rated and return the top n.

        Args:
            user_id: The user to recommend movies to.
            n: Number of recommendations to return.

        Returns:
            DataFrame with columns ``movieId``, ``title``, and
            ``predicted_rating``, sorted descending by predicted rating.
            Movies the user has already rated are excluded.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.trainset is None:
            raise RuntimeError("Call fit() before recommend_for_user().")

        seen = set(self.ratings_df.loc[self.ratings_df["userId"] == user_id, "movieId"])
        candidates = (mid for mid in self.ratings_df["movieId"].unique() if mid not in seen)

        predictions = [(mid, self.model.predict(user_id, mid).est) for mid in candidates]
        predictions.sort(key=lambda pair: pair[1], reverse=True)

        top = pd.DataFrame(predictions[:n], columns=["movieId", "predicted_rating"])
        top = top.merge(self.movies_df[["movieId", "title"]], on="movieId", how="left")
        return top[["movieId", "title", "predicted_rating"]]

    def cross_validate_report(self, cv: int = 5) -> dict[str, float]:
        """Run k-fold cross-validation and report mean rating-prediction accuracy.

        Runs on a freshly-constructed model instance (not ``self.model``), so
        this does not disturb the model already trained by :meth:`fit` -- the
        same Surprise algorithm object would otherwise be re-fit once per fold,
        leaving it trained on only the last fold instead of the full data.

        Args:
            cv: Number of cross-validation folds.

        Returns:
            Dict with keys ``"rmse"`` and ``"mae"``, each the mean of that
            metric across all folds.

        Raises:
            RuntimeError: If called before :meth:`fit` (no data loaded yet).
        """
        if self.data is None:
            raise RuntimeError("Call fit() before cross_validate_report().")

        results = cross_validate(self._build_model(), self.data, measures=["RMSE", "MAE"], cv=cv, verbose=False)
        return {
            "rmse": float(results["test_rmse"].mean()),
            "mae": float(results["test_mae"].mean()),
        }
