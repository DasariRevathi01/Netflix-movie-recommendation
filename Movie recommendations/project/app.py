import streamlit as st
import pandas as pd

from model import (
    get_recommendations_by_genre,
    get_recommendations_by_title,
    model_is_trained,
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ---------------- UI CSS ----------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: #0d0d0d;
}

/* Movie Card */
.movie-card {
    background: #111827;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
    color: #f9fafb;
    box-shadow: 0 4px 10px rgba(0,0,0,0.4);
}

/* Title */
.movie-title {
    color: #ffffff;
    font-size: 18px;
    font-weight: bold;
}

/* Meta text */
.movie-meta {
    color: #d1d5db;
    font-size: 14px;
}

/* Genre text */
.movie-genre {
    color: #9ca3af;
    font-size: 13px;
}

/* Headings */
h1, h2, h3 {
    color: white !important;
}

/* Input fields (FIXED) */
input, textarea {
    color: #111827 !important;
    background-color: #ffffff !important;
    border-radius: 6px;
    padding: 6px;
}

/* Selectbox */
select {
    color: #111827 !important;
    background-color: #ffffff !important;
}

/* Buttons */
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    padding: 8px 16px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- CHECK MODEL ----------------
if not model_is_trained():
    st.warning("⚠ Run this first: python model.py")
    st.stop()

# ---------------- HELPER FUNCTION ----------------
def render_movie_card(row, rank, show_similarity=False):
    title = row["title"]
    rating = row["rating"]
    year = row["year"]
    genres = row["genres"]

    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-title">#{rank} {title}</div>
        <div class="movie-meta">⭐ {rating} • {year}</div>
        <div class="movie-genre">{genres}</div>
    </div>
    """, unsafe_allow_html=True)

    # Progress bar
    if show_similarity:
        similarity = float(row["similarity"])
        st.write(f"Match Score: {int(similarity * 100)}%")
        st.progress(similarity)

# ---------------- MAIN UI ----------------
st.title("🎬 CineMatch – Movie Recommender")

tab1, tab2 = st.tabs(["🔍 Search by Title", "🎭 Browse by Genre"])

# ---------------- TAB 1 ----------------
with tab1:
    movie = st.text_input("Enter movie name")
    n = st.selectbox("Number of results", [5, 10])

    if st.button("Recommend Movies"):
        results, info = get_recommendations_by_title(movie, n)

        if results is None:
            st.error(info)
        else:
            st.subheader(f"Movies similar to: {info}")
            for i, row in results.iterrows():
                render_movie_card(row, i + 1, True)

# ---------------- TAB 2 ----------------
with tab2:
    genre = st.selectbox(
        "Select Genre",
        ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Horror"]
    )
    n = st.selectbox("Number of results ", [5, 10])

    if st.button("Recommend by Genre"):
        results, info = get_recommendations_by_genre(genre, n)

        if results is None:
            st.error(info)
        else:
            st.subheader(f"Top {genre} Movies")
            for i, row in results.iterrows():
                render_movie_card(row, i + 1)