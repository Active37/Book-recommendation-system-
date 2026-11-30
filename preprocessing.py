"""Load and clean the Goodreads CSV for the recommendation project."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "goodread.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "books.csv"

REQUIRED_COLUMNS = {
    "Title",
    "Auther",
    "Rating",
    "Genres",
    "Release_date",
    "Review",
    "Number_of_votes",
}


def _clean_text(values: pd.Series) -> pd.Series:
    """Trim text and collapse repeated whitespace while preserving capitalization."""
    return (
        values.fillna("")
        .astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def preprocess_books(
    input_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Clean the source CSV and save a consistent, app-ready books table."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}. Download goodread.csv into data/raw/."
        )

    raw_books = pd.read_csv(input_path)
    missing_columns = REQUIRED_COLUMNS.difference(raw_books.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    books = raw_books.rename(
        columns={
            "Title": "title",
            "Auther": "author",
            "Rating": "rating",
            "Genres": "genres",
            "Release_date": "release_date",
            "Review": "description",
            "Number_of_votes": "rating_count",
        }
    ).copy()

    text_columns = ["title", "author", "genres", "description", "release_date"]
    for column in text_columns:
        books[column] = _clean_text(books[column])

    # This source uses zero for books without a recorded rating.
    books["rating"] = pd.to_numeric(books["rating"], errors="coerce")
    books["rating"] = books["rating"].where(books["rating"].between(1, 5))

    books["rating_count"] = pd.to_numeric(
        books["rating_count"].astype("string").str.replace(",", "", regex=False),
        errors="coerce",
    )
    books["rating_count"] = books["rating_count"].where(books["rating_count"] >= 0)

    # A title is required to identify and display a recommendation.
    books = books.loc[books["title"].ne("")].copy()

    # Remove only exact duplicate records; equal titles can refer to distinct books.
    books = books.drop_duplicates().reset_index(drop=True)

    output_columns = [
        "title",
        "author",
        "genres",
        "description",
        "rating",
        "rating_count",
        "release_date",
    ]
    books = books[output_columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    books.to_csv(output_path, index=False)
    return books


if __name__ == "__main__":
    cleaned_books = preprocess_books()
    print(f"Saved {len(cleaned_books):,} books to {PROCESSED_DATA_PATH}")
    print(f"Books with descriptions: {cleaned_books['description'].ne('').sum():,}")
    print(f"Books with genres: {cleaned_books['genres'].ne('').sum():,}")
    print(f"Books with ratings: {cleaned_books['rating'].notna().sum():,}")
