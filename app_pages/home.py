"""Home page: the question, why it matters, the data, and the headline result from each model."""
import pandas as pd
import streamlit as st

from app_pages.ui import page_header, section

# Headline numbers, copied from the model pages so this page loads without fitting any models.
# If the data or a model changes, update these from: Era comparison > Overview / Models,
# Oscar prediction > Overview, Movie recommender > Comparison.
ERA_GAP_OLD = 0.56     # Old vs. new rating gap, all else equal
ERA_GAP_MIDDLE = 0.28  # Middle vs. new rating gap, all else equal
OSCAR_AUC_FULL = 0.957
OSCAR_AUC_PRE = 0.875
KNN_HIT_RATE = 0.413
BASELINE_HIT_RATE = 0.026

DATA_SOURCES = pd.DataFrame([
    {"Source": "IMDb datasets", "What it gives us": "Every movie's year, runtime, genres, average rating and number of votes",
     "How we got it": "Downloaded from datasets.imdbws.com (title.basics, title.ratings)", "Size": "708,304 movies"},
    {"Source": "Oscars", "What it gives us": "Every nomination and win, 1927 on, linked to IMDb IDs",
     "How we got it": "Kaggle: unanimad/the-oscar-award", "Size": "12,137 nominations"},
    {"Source": "TMDB", "What it gives us": "Budget, revenue, cast and crew size, popularity, and user reviews",
     "How we got it": "TMDB API: every film with 100+ votes, plus its reviews", "Size": "23,795 films, 27,348 reviews"},
    {"Source": "MovieLens", "What it gives us": "Individual users' star ratings, for recommendations",
     "How we got it": "Kaggle: grouplens/movielens-latest-small", "Size": "100,836 ratings by 610 users"},
])

PAGES = pd.DataFrame([
    {"Page": "Exploratory data analysis", "What it shows": "Ratings, runtime, Oscars and box office over the decades"},
    {"Page": "Era comparison", "What it shows": "Are older movies rated higher once we compare them fairly? (ANOVA, OLS, Ridge, Lasso)"},
    {"Page": "Oscar prediction", "What it shows": "Which films get a Best Picture nomination? (logistic regression)"},
    {"Page": "Movie recommender", "What it shows": "Recommend movies from how people rated them (item-based KNN)"},
])


def render():
    page_header("Are older movies better than newer ones?",
                "DS 6021 final project, Group 7: Carlos Orellana, Jacob Stallard, Conor Stewart")

    section("The question")
    st.markdown(
        "People often say \"they don't make them like they used to.\" IMDb seems to agree: old movies have "
        "higher average ratings. But that comparison is unfair. The old movies people still watch and "
        "rate today are mostly the classics, while every new release gets rated, good or bad. "
        "This is **survivorship bias**.\n\n"
        "So we ask whether older movies are still rated higher **once we compare like with like**: "
        "movies equally popular within their own era, with the same runtime, genres and Oscar recognition. "
        "Then we look at what makes a film stand out (Oscar nominations) and how viewers find movies they'll like "
        "(recommendations)."
    )

    section("Headline results", "Details, checks and interactive versions are on each model's page.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Old movies' rating edge, all else equal", f"+{ERA_GAP_OLD:.2f} points",
                help=f"Movies before 1980 vs. movies from 2000 on, on IMDb's 1-10 scale, holding popularity "
                     f"within era, runtime, genres and Oscar nominations equal. 1980-1999 movies: "
                     f"+{ERA_GAP_MIDDLE:.2f}.")
    col2.metric("Best Picture nominations predicted (AUC)", f"{OSCAR_AUC_FULL:.3f}",
                help=f"Holdout AUC of the full logistic regression. Using only what is known before "
                     f"release: {OSCAR_AUC_PRE:.3f}.")
    col3.metric("Users who got a movie they liked (top 10)", f"{KNN_HIT_RATE:.1%}",
                help=f"Hit rate of the item-based KNN recommender, vs. {BASELINE_HIT_RATE:.1%} for "
                     f"recommending the most popular movies.")

    section("The data", "Four sources, joined on IMDb and TMDB IDs.")
    st.table(DATA_SOURCES.set_index("Source"))  # st.table wraps long text; st.dataframe cuts it off

    section("How to use this app", "Use the tabs at the top. Each page has its own sections, in order.")
    st.table(PAGES.set_index("Page"))
