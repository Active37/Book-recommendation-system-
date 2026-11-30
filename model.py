"""Content-based book recommendations using TF-IDF and cosine similarity."""

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import PROCESSED_DATA_PATH


TEXT_COLUMNS = ["title", "author", "genres", "description"]


def build_book_profiles(books: pd.DataFrame) -> pd.Series:
    """Combine the available book text fields into one profile per book."""
    missing_columns = set(TEXT_COLUMNS).difference(books.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Book data is missing text columns: {missing}")

    text = books[TEXT_COLUMNS].fillna("").astype("string")
    return text.agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()


class ContentBasedRecommender:
    """Fit TF-IDF book vectors and rank books by cosine similarity."""

    def __init__(self, books: pd.DataFrame) -> None:
        if books.empty:
            raise ValueError("Cannot build a recommender from an empty book dataset.")

        self.books = books.reset_index(drop=True).copy()
        self.profiles = build_book_profiles(self.books)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=30_000,
            sublinear_tf=True,
        )
        try:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.profiles)
        except ValueError as error:
            raise ValueError(
                "Could not create TF-IDF features. Check that book profiles contain "
                "enough meaningful text."
            ) from error

    def recommend(self, book_index: int, n: int = 5) -> pd.DataFrame:
        """Return up to n similar books, excluding the selected book itself."""
        if not isinstance(book_index, int) or isinstance(book_index, bool):
            raise TypeError("book_index must be an integer row position.")
        if book_index < 0 or book_index >= len(self.books):
            raise IndexError(f"book_index must be between 0 and {len(self.books) - 1}.")
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError("n must be a positive integer.")
        if n < 1:
            raise ValueError("n must be a positive integer.")

        query_vector = self.tfidf_matrix[book_index]
        if query_vector.nnz == 0:
            raise ValueError(
                "The selected book has no usable TF-IDF terms; choose another book."
            )

        similarities = cosine_similarity(query_vector, self.tfidf_matrix).ravel()
        similarities[book_index] = -1.0
        ranked_indices = similarities.argsort()[::-1]
        ranked_indices = [
            index
            for index in ranked_indices
            if similarities[index] > 0
        ][:n]

        recommendations = self.books.iloc[ranked_indices].copy()
        recommendations.insert(
            0,
            "book_index",
            ranked_indices,
        )
        recommendations["similarity"] = [
            float(similarities[index]) for index in ranked_indices
        ]
        recommendations["reason"] = [
            self._explain_match(query_vector, index) for index in ranked_indices
        ]
        return recommendations.reset_index(drop=True)

    def _explain_match(self, query_vector: csr_matrix, candidate_index: int) -> str:
        """Describe the strongest shared weighted words or phrases."""
        shared_weights = query_vector.multiply(
            self.tfidf_matrix[candidate_index]
        ).tocoo()
        if shared_weights.nnz == 0:
            return "The book profiles have similar overall wording."

        strongest_positions = shared_weights.data.argsort()[::-1][:3]
        feature_names = self.vectorizer.get_feature_names_out()
        terms = [
            feature_names[shared_weights.col[position]]
            for position in strongest_positions
        ]
        return f"Shares these distinctive terms: {', '.join(terms)}."


def load_recommender(
    data_path: str = str(PROCESSED_DATA_PATH),
) -> ContentBasedRecommender:
    """Load the preprocessed CSV and construct a recommender."""
    books = pd.read_csv(data_path)
    return ContentBasedRecommender(books)
