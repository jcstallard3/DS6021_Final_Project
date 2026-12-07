"""Precompute the app's slow model evaluations so the deployed app doesn't refit them.

The free Streamlit Cloud tier throttles apps that use a lot of CPU. Without these files, every
restart refits the era regressions (5-fold CV), the Oscar models (10-fold CV over a grid of
penalties), the k-means cluster search, and the recommender evaluation. This script runs that same
model code once, locally, and saves the results to app_data/precomputed/.

Nothing about the models changes: the code that fits them stays in app_pages/, and each page
falls back to fitting live if its file is missing or unreadable.

Run from the project folder after build_app_data.py, and again whenever the models change:
    python build_precomputed.py
Then commit app_data/precomputed/.
"""
import logging
import time
import warnings

from app_pages import awards, era, recommender, ui

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)  # no "missing ScriptRunContext" noise

ui.USE_PRECOMPUTED = False  # always recompute here, never read the old files

JOBS = {
    "era_model_results": era.model_results,
    "awards_model_results": awards.model_results,
    "recommender_clustering_results": recommender.clustering_results,
    "recommender_evaluation_results": recommender.evaluation_results,
}

for name, function in JOBS.items():
    start = time.time()
    ui.save_precomputed(name, function())
    print(f"{name:34s} {time.time() - start:5.1f}s  -> app_data/precomputed/{name}.pkl")
