import os

import requests
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p/w500"
CACHE_TTL = 86400
REQUEST_TIMEOUT = 10

load_dotenv()


def get_api_key():
    """Return the TMDB key from Streamlit secrets (deployed app) or .env (local), or None."""
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:  # no secrets.toml, or the key is not in it
        return os.getenv("TMDB_API_KEY")


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_movie_details(tmdb_id, api_key):
    """Retrieve movie metadata from TMDB."""
    response = requests.get(
        f"{BASE_URL}/movie/{tmdb_id}",
        params={"api_key": api_key},
        timeout=REQUEST_TIMEOUT
    )

    if response.status_code != 200:
        return {}

    return response.json()


def get_movie_poster(tmdb_id):
    """Return the movie poster URL if available."""
    api_key = get_api_key()
    if pd.isna(tmdb_id) or not api_key:
        return None

    try:
        movie = get_movie_details(int(tmdb_id), api_key)
        poster_path = movie.get("poster_path")

        return f"{IMAGE_URL}{poster_path}" if poster_path else None

    except requests.RequestException:
        return None