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

I used Claude Code (Claude Opus 5.5) as a coding assistant for the Streamlit app. It helped me publish the app on Streamlit Community Cloud and fine-tune the website. Before the development of the dashboard, I used it to research where our data was available online, comparing sources like the IMDb datasets, the Oscars data on Kaggle, and the TMDB API, and to work out whether we would need web scraping or could use downloads and APIs instead. For the analysis itself, I mainly worked from our class notes and only used AI when I got stuck applying them to our data, mostly to get the right syntax or to understand why an error was happening.

### Carlos

I used ChatGPT to assist with code generation, refine the logic of my initial design, and suggest alternative approaches in the Movie Rating KNN notebook (which contains the three recommendation models), the TMDB notebook (which handles API calls), and parts of the data wrangling notebook. I verified the correctness of the code by ensuring it followed my original design and reviewing the results, and found AI particularly helpful for cleaning up code and exploring alternative approaches when designing my models.

## 2. Where AI-generated or AI-edited code lives

| File                                                                                                                                     | What was AI-generated or AI-edited                                                                                                                                                                                                                                                                                      | Reviewed by |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| `notebooks/tmdb_pull.ipynb`                                                                                                              | Written with AI assistance: request loop, pagination, batching, timeouts, resume from `pull.jsonl`, CSV flattening                                                                                                                                                                                                      | Conor       |
| `notebooks/review_features.ipynb`                                                                                                        | Written with AI assistance: the scoring loop and length normalisation. The lexicon-to-category mapping is Conor's own design                                                                                                                                                                                            | Conor       |
| `notebooks/award_modeling.ipynb`                                                                                                         | Written with AI assistance: candidate pool, imputation, penalty selection, holdout evaluation                                                                                                                                                                                                                           | Conor       |
| `notebooks/*.ipynb`, header cells and chart captions                                                                                     | Created with the help of AI; figures checked against each notebook's output                                                                                                                                                                                                                                             | Conor       |
| `README.md`, `AI_USE.md`                                                                                                                 | Created with the help of AI; every path, count and command checked against the repository                                                                                                                                                                                                                               | Conor       |
| `app.py`, `app_pages/*.py`                                                                                                               | [JACOB: what was AI-generated, and what you wrote or changed]                                                                                                                                                                                                                                                           | Jacob       |
| `notebooks/era_comparison.ipynb`, `movie_eda.ipynb`, `tmdb_top10_pull.ipynb`                                                             | [JACOB: what was AI-written]                                                                                                                                                                                                                                                                                            | Jacob       |
| `notebooks/movie_dataset.ipynb`, `movie_data_wrangling.ipynb`, `movie_rate_data.ipynb`, `movie_rate_eda.ipynb`, `movie_rating_knn.ipynb` | Written with AI assistance: data collection, cleaning, preprocessing, visualizations, model implementation. AI also helped refine the initial design, suggest alternative modeling approaches, and improve code structure. All code and results were reviewed for correctness and consistency with the original design. | Carlos      |
| `app_pages/tmdb.py`                                                                                                                                | Written with AI assistance: API calls and movie poster retrieval.                                                                                                                                                                                                                                                       | Carlos      |

## 3. How we tested the AI-generated code

- The analysis notebooks were re-executed end to end on 6 December 2026, and the repository holds
  their outputs with no error cells. `movie_dataset.ipynb` is the exception: it is one-time
  acquisition, and its two download cells are left unexecuted so the committed data does not drift.
  `imdb_cleaned.csv` and `oscars_cleaned.csv` reproduced byte for byte, 56,406,496 and 1,954,900
  bytes. The review files changed when the TMDB pull was refreshed the same day and the new reviews
  were scored, which is why the Oscar outputs differ slightly from the morning run.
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

- [JACOB: add the checks you ran on your own parts.]

- The recommendation models were evaluated using five-fold cross-validation
  to compare distance metrics, tune hyperparameters, and select the best
  model. The selected ratings-only KNN model was then evaluated on a
  separate test set, achieving a Hit Rate@10 of 0.522 and a Recall@10 of 0.061.
- The K-means model was evaluated using the elbow method and silhouette
  scores. The resulting three clusters were reviewed to ensure they
  provided meaningful groups based on average rating, rating variability,
  and popularity.
- Approximate Nearest Neighbor (ANN) search was compared against exact
  KNN search to verify that it maintained comparable recommendation
  performance while reducing evaluation time by approximately 87.3%.
- AI-generated code was reviewed to ensure it followed the original
  model design. Intermediate outputs, visualizations, and evaluation
  results were inspected to verify that the models behaved as expected.

## 4. CLAUDE.md and Claude Skills

[One line: name any `CLAUDE.md` or Claude Skills used and link where they live, or state that none
were used.]

## 5. Prompts

Prompts we typed, three to six per person.

### Conor

- "Pull every TMDB film with at least 100 votes, with its reviews attached. Use retries and a timeout so the API is not overloaded, and save partial progress so an interrupted run can resume."
- "Clean the IMDb and Oscars files: keep movies only, drop future release years, join the ratings on `tconst`, and report how many rows each step removes."
- "Fit the same rating regression for each era and compare OLS, Ridge and Lasso by cross-validation. Then test whether knowing the era improves holdout prediction, and report the era coefficient with a robust confidence interval."
- "Predict Best Picture nominations with logistic regression, and fit a second model that uses only information available before release, so we can see how much of the signal comes from hindsight."
- "Score every review against the lexicons, normalise for review length, average the scores per film, and check whether they agree with the reviewer's own star rating."

### Jacob

- [3 to 6 prompts, in your words]

### Carlos

- "Review my initial KNN implementation and suggest ways to improve the code structure while keeping my original design and logic, keep the code clean, modular, and easy to understand."
- "Compare different distance metrics and use five-fold cross-validation to tune the minimum number of ratings, shared users, and candidate neighbors. Evaluate the models using Hit Rate@10 and Recall@10."
- "Explore Approximate Nearest Neighbor search to improve computational efficiency and compare its performance against exact KNN."
- "I want to extend my existing KNN model by incorporating movie genres. How can I combine these features and evaluate the effect of different weights?"
- "Use K-means to group movies based on average rating, rating variability, and popularity. Use the elbow method and silhouette scores to select the number of clusters, then evaluate recommendations within each cluster."
- "Use the TMDB API to retrieve movie posters and display them alongside the recommendations in Streamlit. Keep the existing recommendation tables and add a movie search bar with suggestions."
