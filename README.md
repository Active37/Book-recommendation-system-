# Book Recommendation System

A beginner-friendly content-based book recommender built with Python, Pandas,
scikit-learn, TF-IDF, cosine similarity, and Streamlit. The project is intended
for learning and academic demonstration; it does not claim to predict an
individual reader's preferences.

## Project structure

```text
book_recommendation_system/
├── app.py
├── model.py
├── preprocessing.py
├── evaluation.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   │   └── goodread.csv
│   └── processed/
│       └── books.csv
└── notebooks/
```

The raw dataset is intentionally kept separate from the cleaned app data. Do not
commit large or licensed datasets unless their terms allow redistribution.

## Dataset

This project uses the [Goodreads Books Detail dataset on Hugging Face](https://huggingface.co/datasets/samir1120/Goodreads_Books_Detail).
The dataset page provides a CSV with title, author (spelled `Auther` in the
source), rating, genres, release date, review text, and number of votes.
The source file is small enough for a student project. Its dataset card declares
Apache 2.0; review the dataset card and any upstream terms before redistributing
the data.

The source calls the text field `Review`. In this project it is mapped to
`description` because the records commonly contain book-blurb-like text. That
interpretation is imperfect: the column can also contain review text, formatting
artifacts, or non-English text. The dataset has no consistent book identifier,
and titles can repeat.

Download the CSV to `data/raw/goodread.csv`:

```powershell
New-Item -ItemType Directory -Force data\raw
Invoke-WebRequest `
  -Uri "https://huggingface.co/datasets/samir1120/Goodreads_Books_Detail/resolve/main/goodread.csv?download=true" `
  -OutFile "data\raw\goodread.csv"
```

The repository does not include the dataset file itself.

## Setup and run

Use Python 3.10 or later in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python preprocessing.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

To run the offline evaluation diagnostics:

```powershell
python evaluation.py
```

For guided data exploration, open `notebooks/exploration.ipynb` in VS Code or
Jupyter and run its cells from top to bottom. Use the same environment where
`requirements.txt` has been installed.

The application can create the processed dataset from the raw CSV automatically
when the processed file is missing. Running `preprocessing.py` separately makes
the cleaning step and its summary visible.

## How it works

### 1. Data preprocessing

`preprocessing.py` uses Pandas to load the CSV, standardize column names, trim
text, parse ratings and vote counts as numeric values, remove rows without a
title, and remove exact duplicate rows. Zero or out-of-range ratings become
missing. Missing descriptions and genres remain empty; the program does not
fabricate them.

### 2. Text features

`model.py` joins each book's title, author, genre, and description into one
profile. `TfidfVectorizer` tokenizes this text and represents it as a sparse
numeric vector. This implementation considers unigrams and bigrams, removes
common English stop words, and uses sublinear term frequency.

Conceptually:

```text
TF-IDF(term, book) = term_frequency(term, book)
                     * inverse_document_frequency(term)
```

Terms that occur in many profiles receive less discriminative weight. TF-IDF is
feature extraction; fitting the vectorizer does not mean that a supervised
preference-prediction model has been trained.

### 3. Similarity and ranking

The system computes cosine similarity between a selected book vector and every
other book vector:

```text
cosine_similarity(A, B) = dot(A, B) / (norm(A) * norm(B))
```

The selected book is excluded from the results. Up to five candidates with
positive text similarity are returned, ranked by score. The app shows shared
weighted terms as a simple explanation. The score is text similarity, not a
predicted rating or probability that a person will enjoy the book.

### 4. Streamlit interface

`app.py` provides Home, Recommendations, and About Project views. The
recommendation view supports search over title, author, and genre, book
selection, and display of book metadata and matching terms. The home view shows
dataset statistics and plots rating and genre distributions.

## Evaluation and its limitations

The dataset provides item metadata and aggregate rating information, but not
user-level histories or a held-out set of user-book relevance judgments. It
therefore cannot support valid user-preference claims or standard offline
ranking evaluation such as Precision@K, Recall@K, or NDCG. Ratings and vote
counts alone do not tell us whether a particular recommendation is relevant to
a particular user.

`evaluation.py` reports reproducible diagnostics over a seeded sample of
queries:

- **Catalog coverage:** fraction of all books appearing in at least one sampled
  recommendation list. Higher coverage means recommendations reach more of
  this catalog, not necessarily that they are better.
- **Mean recommendation similarity:** average cosine score for returned books.
  Higher means closer text profiles and may also indicate repetitive results.
- **Exact genre-match rate:** proportion of query/recommendation pairs with the
  same non-empty genre string. It is a metadata proxy, not a relevance label;
  genre labels may be missing, noisy, or inconsistently formatted.
- **Mean intra-list diversity:** average `1 - cosine_similarity` among pairs of
  books within the same recommendation list. Higher indicates more varied text
  profiles, but not necessarily greater usefulness.

Run `python evaluation.py` to calculate these values for the current data and
implementation. The output is an observed diagnostic for that run, not a
benchmark against a validated ground truth. A stronger evaluation would collect
user judgments or use timestamped interaction data with an appropriate
train/test split, then report ranking metrics and compare against a simple
baseline.

## Known limitations

- The corpus is small and the source describes only its general provenance.
- The `Review` field is used as description-like text, though not every row
  contains a clean description.
- Reader-created genres are not necessarily official classifications.
- Repeated titles cannot always be distinguished by a source ID.
- Content-based recommendations can overemphasize shared words and may be
  repetitive; they do not model reader behavior or collaborative signals.
- Missing metadata reduces useful text, and the English stop-word list may not
  suit every language present in the records.

## Academic presentation

In a report, document the dataset source and date accessed, preprocessing
decisions, vectorizer settings, recommendation formula, exact evaluation
sample size and random seed, computed diagnostic values, and limitations.
Distinguish clearly between observed metadata diagnostics and user relevance.

## Suggested report outline

1. Abstract and project objective
2. Background: recommender systems and content-based filtering
3. Dataset source, schema, licensing, and limitations
4. Data cleaning and exploratory statistics
5. TF-IDF representation and cosine similarity
6. Application design and recommendation workflow
7. Evaluation design, observed diagnostics, and interpretation
8. Limitations, ethical considerations, and future improvements
9. Conclusion and references
