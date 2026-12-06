# Generative AI use

Group 7: Carlos Orellana, Jacob Stallard, Conor Stewart

## 1. How we used AI

### Conor

I used an agentic assistant, Hermes, running DeepSeek V4.1 on OpenRouter and Qwen3.8 Flash Next on a
local server, as a coding assistant. With its help I created most of the code in my three notebooks:
the TMDB request loop with its timeouts and resume logic, the review scoring loop built around a
lexicon-to-category mapping I designed, and the Oscar model from candidate pool through holdout
evaluation. The notebook headers, the chart captions and the README I created with the same
assistance, and every figure and path in those was checked against the cell or file it describes.

### Jacob

[1 to 2 sentences: what Claude Code generated in `app.py` and `app_pages/`, what you designed, what
you changed or rejected.]

### Carlos

[1 to 2 sentences on the KNN and K-means work.]

## 2. Where AI-generated or AI-edited code lives

| File | What was AI-generated or AI-edited | Reviewed by |
|---|---|---|
| `notebooks/tmdb_pull.ipynb` | Written with AI assistance: request loop, pagination, batching, timeouts, resume from `pull.jsonl`, CSV flattening | Conor |
| `notebooks/review_features.ipynb` | Written with AI assistance: the scoring loop and length normalisation. The lexicon-to-category mapping is Conor's own design | Conor |
| `notebooks/award_modeling.ipynb` | Written with AI assistance: candidate pool, imputation, penalty selection, holdout evaluation | Conor |
| `notebooks/*.ipynb`, header cells and chart captions | Created with the help of AI; figures checked against each notebook's output | Conor |
| `README.md`, `AI_USE.md` | Created with the help of AI; every path, count and command checked against the repository | Conor |
| `app.py`, `app_pages/*.py` | [JACOB: what was AI-generated, and what you wrote or changed] | Jacob |
| `notebooks/era_comparison.ipynb`, `movie_eda.ipynb`, `tmdb_top10_pull.ipynb` | [JACOB: what was AI-written] | Jacob |
| `notebooks/movie_dataset.ipynb`, `movie_data_wrangling.ipynb`, `movie_rate_data.ipynb`, `movie_rate_eda.ipynb`, `movie_rating_knn.ipynb` | [CARLOS: what was AI-written] | Carlos |

## 3. How we tested the AI-generated code

- Every notebook was re-executed end to end on 6 December 2026. `imdb_cleaned.csv` and
  `oscars_cleaned.csv` reproduced byte for byte, 56,406,496 and 1,954,900 bytes. The review files
  changed when the TMDB pull was refreshed the same day and the new reviews were scored, which is why
  the Oscar outputs differ slightly from the morning run.
- The TMDB pull was checked against its own output: 23,915 films with no duplicate `tmdb_id`, and
  27,346 reviews across 11,581 films. The pull appends each finished film to `pull.jsonl` and skips
  films already on disk when it is rerun, so a rerun fetches only new films and resumes an
  interrupted run instead of restarting.
- The review scoring was validated against an independent signal. Positivity scores correlate +0.257
  with the reviewer's own star rating and negativity correlates -0.357, which is what should happen
  if the scoring measures tone rather than noise.
- The app was installed from `requirements.txt` into a fresh Python 3.14 environment and run from a
  clean clone. All five pages rendered with no exceptions, including the K-means tab on the
  recommender page.
- The headline numbers on the app pages were compared with the notebook outputs. Where they differ,
  the cause is the app's separate, slimmer `app_data` snapshot, and each page labels its own split.
  Example: recommender Hit@10 is 0.413 on the app split against 0.522 on the notebook test split.
- [JACOB and CARLOS: add the checks you ran on your own parts.]

## 4. CLAUDE.md and Claude Skills

[One line: name any `CLAUDE.md` or Claude Skills used and link where they live, or state that none
were used.]

## 5. Prompts

A list of the prompts we actually typed. The rubric does not require versioning, only enough detail
to show how AI was used for both modelling and the dashboard.

### Conor

- "Pull every TMDB film with at least 100 votes, with its reviews attached. Use retries and a timeout so the API is not overloaded, and save partial progress so an interrupted run can resume."
- "Clean the IMDb and Oscars files: keep movies only, drop future release years, join the ratings on `tconst`, and report how many rows each step removes."
- "Fit the same rating regression for each era and compare OLS, Ridge and Lasso by cross-validation. Then test whether knowing the era improves holdout prediction, and report the era coefficient with a robust confidence interval."
- "Predict Best Picture nominations with logistic regression, and fit a second model that uses only information available before release, so we can see how much of the signal comes from hindsight."
- "Score every review against the lexicons, normalise for review length, average the scores per film, and check whether they agree with the reviewer's own star rating."

### Jacob

- [3 to 6 prompts, in your words]

### Carlos

- [3 to 6 prompts, in your words]
