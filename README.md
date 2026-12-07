# DS 6021 Final Project

Group 7: Carlos Orellana, Jacob Stallard, Conor Stewart

Final project for DS 6021, using IMDb, Oscar, TMDB and MovieLens data to test whether older films
are rated higher on fair terms, what predicts a Best Picture nomination, and how to recommend films
from rating patterns.

Findings and limitations are in the presentation and on the app's pages:
**https://ds6021finalproject-d2f5l5hirvv7gnjsfzxzjc.streamlit.app/**.

Presentation: **[Final Project Presentation.pdf](Final%20Project%20Presentation.pdf)**.

## Repository map

| Path | What it is | Writes |
|---|---|---|
| `notebooks/movie_dataset.ipynb` | Downloads the Kaggle Oscars file and the two IMDb tables | `data/raw/` |
| `notebooks/movie_data_wrangling.ipynb` | Cleans both, joins the IMDb ratings, reports every drop | `data/processed/{oscars,imdb}_cleaned.csv` |
| `notebooks/tmdb_pull.ipynb` | Every TMDB film with 100+ votes, with reviews | `data/raw/tmdb_{population,movies,reviews}.csv` |
| `notebooks/tmdb_top10_pull.ipynb` | Each year's ten most-voted films, for the app's EDA tab | `data/processed/tmdb_top10_per_year.csv` |
| `notebooks/review_features.ipynb` | Scores review text against `review_lexicons.csv` | `data/processed/review_features*.csv` |
| `notebooks/movie_rate_data.ipynb` | Downloads MovieLens | `data/raw/movielens/`, `data/processed/movielens_*.csv` |
| `notebooks/movie_eda.ipynb` | IMDb and Oscar data by decade | nothing |
| `notebooks/movie_rate_eda.ipynb` | MovieLens distribution and sparsity | nothing |
| `notebooks/era_comparison.ipynb` | The era analysis, OLS, Ridge, Lasso | nothing |
| `notebooks/award_modeling.ipynb` | Best Picture logistic regression | nothing |
| `notebooks/movie_rating_knn.ipynb` | Popularity, KNN, hybrid, K-means + KNN | nothing |
| `build_app_data.py` | Slims `data/` into the files the app reads | `app_data/*.csv.gz` |
| `build_precomputed.py` | Runs the app's slow model evaluations once and saves the results, so the deployed app loads them instead of refitting | `app_data/precomputed/*.pkl` |
| `app.py`, `app_pages/` | The Streamlit app, five pages | nothing |

## Data

| Source | How to get it | Lands in |
|---|---|---|
| IMDb | `datasets.imdbws.com`, `title.basics.tsv.gz` and `title.ratings.tsv.gz` | `data/raw/imdb_{movies,ratings}.csv` |
| Oscars | Kaggle `unanimad/the-oscar-award` | `data/raw/oscars.csv` |
| TMDB | The TMDB API, every film with 100+ votes plus its reviews | `data/raw/tmdb_*.csv` |
| MovieLens | Kaggle `grouplens/movielens-latest-small` | `data/raw/movielens/` |

`data/` is not committed, 210 MB raw and 64 MB processed, and every file in it rebuilds with the
pipeline below. `app_data/` is committed: 17 MB of gzipped CSV holding only the columns the app
reads, so a fresh clone can run the app with no download and no key.

### How the joins work

| From | To | Key |
|---|---|---|
| Oscars nominations | IMDb movies | `FilmId` holds pipe-separated IMDb `tconst` values |
| IMDb ratings | IMDb movies | `tconst` |
| TMDB movies | IMDb movies | `imdb_id` = `tconst` |
| TMDB reviews | TMDB movies | `tmdb_id` |
| MovieLens ratings | TMDB movies | `movieId` to `tmdbId` via `links.csv` |

## Setup

Python 3.11 or newer.

```bash
pip install -r requirements.txt             # the app only
pip install -r requirements-notebooks.txt   # notebooks; this file already includes requirements.txt
```

The two TMDB notebooks need an API key in a `.env` file in the project root:

```
TMDB_API_KEY=your_key_here
```

Neither `.env` nor `.streamlit/secrets.toml` is committed. The app reads the key from `.env`
locally, and from Streamlit secrets when deployed.

## Running it

In order. Each step reads what the step above wrote.

1. `notebooks/movie_dataset.ipynb`, downloads the Oscars and IMDb files.
2. `notebooks/movie_data_wrangling.ipynb`, cleans them.
3. `notebooks/tmdb_pull.ipynb`, needs the key.
4. `notebooks/tmdb_top10_pull.ipynb`, needs the key.
5. `notebooks/review_features.ipynb`, scores the review text.
6. `notebooks/movie_rate_data.ipynb`, downloads MovieLens.
7. Any of `movie_eda`, `movie_rate_eda`, `era_comparison`, `award_modeling`, `movie_rating_knn`.
8. `python build_app_data.py`, rebuilds the files the app reads.
9. `python build_precomputed.py`, saves the slow model results the app loads (CV, penalty tuning,
   the k-means search, the recommender evaluation). If a file is missing, the page fits the models live.
10. `streamlit run app.py`.

Steps 1, 3, 4 and 6 need network, and 3 and 4 also need the key. Everything after them runs from
local files.

## The app

Five pages: home, exploratory analysis, era comparison, Oscar prediction, and the recommender with
its tuning and cluster tabs. Public deployment:
**https://ds6021finalproject-d2f5l5hirvv7gnjsfzxzjc.streamlit.app/**.

## AI use

See [AI_USE.md](AI_USE.md) for which code and text was written with AI assistance and how it was
checked.
