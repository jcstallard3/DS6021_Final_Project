"""Build the small data files the Streamlit app reads.

The full data lives in data/ (gitignored, since some of it is too large for GitHub). The deployed
app cannot see data/, so this script copies just the rows and columns the app uses into
app_data/ as gzipped CSVs, which are small enough to commit.

Run it from the project folder after the notebooks have produced data/processed/ and data/raw/:

    python build_app_data.py

Re-run it whenever the processed data changes, then commit app_data/.
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
OUT = PROJECT / "app_data"

# source file -> (output name, columns to keep; None keeps all)
FILES = {
    PROCESSED / "imdb_cleaned.csv": (
        "imdb.csv.gz",
        ["tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres", "averageRating", "numVotes"],
    ),
    PROCESSED / "oscars_cleaned.csv": ("oscars.csv.gz", None),
    PROCESSED / "tmdb_top10_per_year.csv": ("tmdb_top10_per_year.csv.gz", None),
    RAW / "tmdb_movies.csv": (
        "tmdb_movies.csv.gz",
        ["tmdb_id", "imdb_id", "popularity", "cast_count", "crew_count", "n_directors", "vfx_crew",
         "review_total", "budget", "revenue", "vote_average", "vote_count"],
    ),
    PROCESSED / "review_features_by_movie.csv": ("review_features_by_movie.csv.gz", None),
    PROCESSED / "movielens_ratings_cleaned.csv": ("movielens_ratings.csv.gz", None),
    PROCESSED / "movielens_movies_cleaned.csv": ("movielens_movies.csv.gz", None),
    RAW / "movielens" / "links.csv": ("movielens_links.csv.gz", ["movieId", "tmdbId"]),
}


def main():
    OUT.mkdir(exist_ok=True)
    for source, (name, columns) in FILES.items():
        # Keep IDs as text so leading zeros and the tt prefix survive the round trip
        data = pd.read_csv(source, usecols=columns, dtype={"tconst": "str", "imdb_id": "str"})
        target = OUT / name
        data.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0})
        print(f"{target.relative_to(PROJECT)}: {len(data):,} rows, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
