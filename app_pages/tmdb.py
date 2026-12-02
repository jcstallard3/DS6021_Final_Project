import requests
import streamlit as st
import pandas as pd

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p/w500"
CACHE_TTL = 86400
REQUEST_TIMEOUT = 10


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_movie_details(tmdb_id):
    """Retrieve movie metadata from TMDB."""
    response = requests.get(
        f"{BASE_URL}/movie/{tmdb_id}",
        params={"api_key": st.secrets["TMDB_API_KEY"]},
        timeout=REQUEST_TIMEOUT
    )

    if response.status_code != 200:
        return {}

    return response.json()


def get_movie_poster(tmdb_id):
    """Return the movie poster URL if available."""
    if pd.isna(tmdb_id):
        return None

    try:
        movie = get_movie_details(int(tmdb_id))
        poster_path = movie.get("poster_path")

        return f"{IMAGE_URL}{poster_path}" if poster_path else None

    except requests.RequestException:
        return None