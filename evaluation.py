"""Reproducible offline diagnostics for the book recommender."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from model import ContentBasedRecommender, load_recommender


def evaluate_recommender(
    recommender: ContentBasedRecommender,
    k: int = 5,
    query_sample_size: int = 200,
    random_state: int = 42,
) -> dict[str, float | int | None]:
    """Measure content-similarity diagnostics on a deterministic query sample.

    These diagnostics do not replace user-feedback ranking metrics. Genre agreement
    and text similarity are proxies derived from the same item metadata as the model.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")
    if query_sample_size < 1:
        raise ValueError("query_sample_size must be a positive integer.")

    eligible = np.flatnonzero(
        np.asarray(recommender.tfidf_matrix.getnnz(axis=1)).ravel() > 0
    )
    if eligible.size < 2:
        raise ValueError("At least two books with usable text are required.")

    rng = np.random.default_rng(random_state)
    query_indices = rng.choice(
        eligible,
        size=min(query_sample_size, eligible.size),
        replace=False,
    )

    recommended_indices: set[int] = set()
    similarity_scores: list[float] = []
    genre_matches = 0
    genre_comparisons = 0
    diversity_scores: list[float] = []
    query_count = 0

    for query_index in query_indices:
        recommendations = recommender.recommend(int(query_index), n=k)
        if recommendations.empty:
            continue

        query_count += 1
        indices = recommendations["book_index"].astype(int).tolist()
        recommended_indices.update(indices)
        similarity_scores.extend(recommendations["similarity"].astype(float).tolist())

        query_genre = recommender.books.iloc[query_index]["genres"]
        if query_genre is not None and str(query_genre).strip().casefold() not in {
            "",
            "nan",
        }:
            for candidate_index in indices:
                candidate_genre = recommender.books.iloc[candidate_index]["genres"]
                if candidate_genre is None or str(candidate_genre).strip().casefold() in {
                    "",
                    "nan",
                }:
                    continue
                genre_comparisons += 1
                genre_matches += (
                    str(candidate_genre).strip().casefold()
                    == str(query_genre).strip().casefold()
                )

        if len(indices) > 1:
            item_vectors = recommender.tfidf_matrix[indices]
            pairwise_similarities = cosine_similarity(item_vectors)
            upper_triangle = pairwise_similarities[
                np.triu_indices(len(indices), k=1)
            ]
            diversity_scores.extend((1 - upper_triangle).tolist())

    return {
        "query_count": query_count,
        "k": k,
        "catalog_coverage": len(recommended_indices) / len(recommender.books),
        "unique_recommended_books": len(recommended_indices),
        "mean_recommendation_similarity": (
            float(np.mean(similarity_scores)) if similarity_scores else None
        ),
        "exact_genre_match_rate": (
            genre_matches / genre_comparisons if genre_comparisons else None
        ),
        "genre_comparison_count": genre_comparisons,
        "mean_intra_list_diversity": (
            float(np.mean(diversity_scores)) if diversity_scores else None
        ),
    }


def main() -> None:
    recommender = load_recommender()
    metrics = evaluate_recommender(recommender)

    print(f"Evaluated queries: {metrics['query_count']}")
    print(f"Recommendation list size (k): {metrics['k']}")
    print(
        f"Catalog coverage: {metrics['catalog_coverage']:.1%} "
        f"({metrics['unique_recommended_books']} unique books recommended)"
    )
    print(f"Mean recommendation similarity: {metrics['mean_recommendation_similarity']}")
    print(
        f"Exact genre-match rate: {metrics['exact_genre_match_rate']} "
        f"({metrics['genre_comparison_count']} comparable recommendation pairs)"
    )
    print(f"Mean intra-list diversity: {metrics['mean_intra_list_diversity']}")
    print(
        "\nInterpret these as metadata-based diagnostics, not proof of user relevance. "
        "Use held-out user interactions for Precision@K, Recall@K, or NDCG."
    )


if __name__ == "__main__":
    main()
