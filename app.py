"""Streamlit interface for the content-based book recommender."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model import ContentBasedRecommender
from preprocessing import PROCESSED_DATA_PATH, preprocess_books


st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_recommender(data_path: str, modified_time: float) -> ContentBasedRecommender:
    """Load book data and fit the text model once per app process."""
    del modified_time
    path = Path(data_path)
    if not path.is_file():
        preprocess_books(output_path=path)
    books = pd.read_csv(path)
    return ContentBasedRecommender(books)


def display_book_details(book: pd.Series) -> None:
    """Show the available metadata without displaying missing values."""
    author = book.get("author")
    genres = book.get("genres")
    rating = book.get("rating")
    rating_count = book.get("rating_count")

    details = []
    if pd.notna(author) and str(author).strip():
        details.append(f"**Author:** {author}")
    if pd.notna(genres) and str(genres).strip():
        details.append(f"**Genre:** {genres}")
    if pd.notna(rating):
        details.append(f"**Rating:** {float(rating):.2f}/5")
    if pd.notna(rating_count):
        details.append(f"**Rating count:** {int(rating_count):,}")
    st.markdown("  \n".join(details) if details else "_No additional metadata available._")


@st.cache_data
def get_dataset_statistics(data_path: str, modified_time: float) -> dict:
    """Calculate display statistics from the cleaned dataset."""
    del modified_time
    books = pd.read_csv(data_path)
    rated = books["rating"].dropna()
    genres = books["genres"].fillna("").str.strip()
    genres = genres.loc[genres.ne("")].value_counts().head(10)

    return {
        "book_count": len(books),
        "description_count": int(books["description"].fillna("").str.strip().ne("").sum()),
        "genre_count": int(books["genres"].fillna("").str.strip().ne("").sum()),
        "rated_count": int(rated.size),
        "average_rating": float(rated.mean()) if not rated.empty else None,
        "rating_values": rated.tolist(),
        "top_genres": genres,
    }


def show_home(statistics: dict) -> None:
    st.title("📚 Book Recommendation System")
    st.write(
        "Discover books with similar content. Select a book and the system compares "
        "its title, author, genre, and description with other books in the dataset."
    )
    st.info(
        "This is a content-based learning project. It uses text similarity, not your "
        "reading history, and recommendations are not guarantees of personal preference."
    )

    first, second, third = st.columns(3)
    first.metric("Books in dataset", f"{statistics['book_count']:,}")
    second.metric("Books with descriptions", f"{statistics['description_count']:,}")
    third.metric("Books with genres", f"{statistics['genre_count']:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Rating distribution")
        if statistics["rating_values"]:
            figure, axis = plt.subplots(figsize=(7, 4))
            sns.histplot(
                statistics["rating_values"],
                bins=20,
                binrange=(1, 5),
                ax=axis,
                color="#4C78A8",
            )
            axis.set(xlabel="Average rating", ylabel="Number of books", xlim=(1, 5))
            st.pyplot(figure)
            plt.close(figure)
        else:
            st.caption("No valid ratings are available.")

    with right:
        st.subheader("Most common genres")
        if not statistics["top_genres"].empty:
            figure, axis = plt.subplots(figsize=(7, 4))
            sns.barplot(
                x=statistics["top_genres"].values,
                y=statistics["top_genres"].index,
                ax=axis,
                color="#72B7B2",
            )
            axis.set(xlabel="Number of books", ylabel="Genre")
            st.pyplot(figure)
            plt.close(figure)
        else:
            st.caption("No genre labels are available.")

    if statistics["average_rating"] is not None:
        st.caption(
            f"Mean rating among books with a valid rating: "
            f"{statistics['average_rating']:.2f}/5. "
            "Ratings describe the source data; they are not model predictions."
        )


def show_recommendations(recommender: ContentBasedRecommender) -> None:
    st.title("Find similar books")
    st.write("Search by title, author, or genre, then choose a book to use as your starting point.")

    query = st.text_input("Search books", placeholder="For example: fantasy, Jessica, or a title")
    books = recommender.books
    searchable_text = (
        books[["title", "author", "genres"]]
        .fillna("")
        .astype("string")
        .agg(" ".join, axis=1)
    )
    if query.strip():
        matching_indices = [
            index
            for index, value in searchable_text.items()
            if query.casefold() in value.casefold()
        ]
    else:
        matching_indices = list(books.index)

    if not matching_indices:
        st.info("No books matched that search. Try another title, author, or genre.")
        return

    labels = {
        index: " — ".join(
            part
            for part in (
                str(books.at[index, "title"]),
                str(books.at[index, "author"])
                if pd.notna(books.at[index, "author"])
                else "",
                f"record {index + 1}",
            )
            if part
        )
        for index in matching_indices
    }
    selected_index = st.selectbox(
        "Select a book",
        options=matching_indices,
        format_func=lambda index: labels[index],
    )
    display_book_details(books.iloc[selected_index])

    if st.button("Recommend five books", type="primary"):
        try:
            recommendations = recommender.recommend(selected_index, n=5)
        except (IndexError, TypeError, ValueError) as error:
            st.error(f"Could not generate recommendations: {error}")
            return

        if recommendations.empty:
            st.warning("No books with matching text were found in this dataset.")
            return

        st.subheader(f"Books similar to {books.iloc[selected_index]['title']}")
        for rank, (_, recommendation) in enumerate(recommendations.iterrows(), start=1):
            with st.container(border=True):
                st.markdown(f"### {rank}. {recommendation['title']}")
                display_book_details(recommendation)
                st.write(recommendation["reason"])
                st.caption(
                    f"Cosine similarity: {recommendation['similarity']:.3f} "
                    "(higher means more similar text in this dataset)"
                )


def show_about() -> None:
    st.title("About this project")
    st.markdown(
        """
        **Content-based filtering** recommends items by comparing their descriptive
        features. Here, title, author, genre, and description text are combined into
        a profile for each book.

        **TF-IDF** converts words and short phrases into numeric weights. A term gets
        more weight when it is useful for distinguishing a book profile and less weight
        when it appears across many profiles.

        **Cosine similarity** compares two TF-IDF vectors:

        `similarity(A, B) = (A · B) / (||A|| ||B||)`

        The score ranges from 0 to 1 for these non-negative vectors. The app ranks
        books by this score and excludes the selected book itself.

        **Limitations:** text overlap is only a proxy for relevance; missing or noisy
        descriptions and reader-created genres can reduce quality. The system does
        not learn from individual users, and similarity scores are not predicted
        ratings. The dataset is small and its source provides limited provenance.
        """
    )
    st.markdown(
        "Dataset: [Goodreads Books Detail on Hugging Face]"
        "(https://huggingface.co/datasets/samir1120/Goodreads_Books_Detail)."
    )


def main() -> None:
    if not PROCESSED_DATA_PATH.is_file():
        try:
            preprocess_books()
        except (FileNotFoundError, ValueError, OSError) as error:
            st.error(f"Could not prepare the book dataset: {error}")
            st.stop()

    data_modified_time = PROCESSED_DATA_PATH.stat().st_mtime
    try:
        recommender = get_recommender(str(PROCESSED_DATA_PATH), data_modified_time)
        statistics = get_dataset_statistics(str(PROCESSED_DATA_PATH), data_modified_time)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load the book recommendation data: {error}")
        st.stop()

    with st.sidebar:
        st.title("Navigation")
        page = st.radio("Go to", ["Home", "Recommendations", "About Project"])

    if page == "Home":
        show_home(statistics)
    elif page == "Recommendations":
        show_recommendations(recommender)
    else:
        show_about()


if __name__ == "__main__":
    main()
