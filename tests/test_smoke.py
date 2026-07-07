"""Smoke tests to verify the package imports and core dependencies are wired up correctly."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_src_package_imports():
    import src  # noqa: F401


def test_surprise_imports():
    from surprise import SVD, Dataset, Reader  # noqa: F401


def test_sklearn_imports():
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
