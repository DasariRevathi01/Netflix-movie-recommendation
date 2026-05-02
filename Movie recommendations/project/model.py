"""
Movie Recommendation Neural Network
====================================
Trains an autoencoder to learn compact movie embeddings from genre,
rating, and year features. These embeddings are then used for
cosine-similarity-based recommendations.

Usage:
    python model.py          # train and save the model
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer

import tensorflow as tf
from tensorflow import keras

DATA_PATH  = os.path.join("dataset", "movies.csv")
MODEL_DIR  = "saved_model"
EMBED_DIM  = 16   # dimension of the learned embedding vector
EPOCHS     = 150
BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_and_preprocess():
    """
    Reads movies.csv and builds a numeric feature matrix X where every row
    represents one movie.

    Features per movie
    ------------------
    - Multi-hot genre vector  (one column per unique genre)
    - Normalised rating       (0–1)
    - Normalised release year (0–1)
    """
    df = pd.read_csv(DATA_PATH)

    # Split the pipe-separated genre strings into Python lists
    df["genre_list"] = df["genres"].str.split("|")

    # Multi-hot encode genres
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df["genre_list"]).astype(np.float32)

    # Scale rating and year independently to [0, 1]
    scaler_rating = MinMaxScaler()
    scaler_year   = MinMaxScaler()
    rating_norm   = scaler_rating.fit_transform(df[["rating"]]).astype(np.float32)
    year_norm     = scaler_year.fit_transform(df[["year"]]).astype(np.float32)

    # Stack all features into a single matrix  (n_movies × n_features)
    X = np.hstack([genre_matrix, rating_norm, year_norm])

    return df, X, mlb, scaler_rating, scaler_year


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

def build_autoencoder(input_dim: int, encoding_dim: int = EMBED_DIM):
    """
    Symmetric autoencoder:
        Input  → 64  → 32  → encoding_dim   (encoder)
                           → 32  → 64  → Input  (decoder)

    The encoder sub-model is extracted separately to generate embeddings.
    """
    inputs = keras.Input(shape=(input_dim,), name="movie_features")

    # ---- Encoder ----
    x = keras.layers.Dense(64, activation="relu")(inputs)
    x = keras.layers.Dropout(0.1)(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    embedding = keras.layers.Dense(encoding_dim, activation="relu",
                                   name="embedding")(x)

    # ---- Decoder ----
    x = keras.layers.Dense(32, activation="relu")(embedding)
    x = keras.layers.Dense(64, activation="relu")(x)
    reconstruction = keras.layers.Dense(input_dim, activation="sigmoid",
                                        name="reconstruction")(x)

    autoencoder = keras.Model(inputs, reconstruction, name="autoencoder")
    encoder     = keras.Model(inputs, embedding,      name="encoder")

    autoencoder.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return autoencoder, encoder


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model():
    """
    Full training pipeline:
      1. Load & preprocess data
      2. Build autoencoder
      3. Train (with early stopping)
      4. Persist encoder, embeddings, and metadata to saved_model/
    """
    print("=" * 50)
    print("  Movie Recommendation – Model Training")
    print("=" * 50)

    print("\n[1/4] Loading dataset …")
    df, X, mlb, scaler_rating, scaler_year = load_and_preprocess()
    print(f"      Movies : {len(df)}")
    print(f"      Genres : {len(mlb.classes_)}  →  {list(mlb.classes_)}")
    print(f"      Feature vector size : {X.shape[1]}")

    print("\n[2/4] Building autoencoder …")
    autoencoder, encoder = build_autoencoder(input_dim=X.shape[1])
    autoencoder.summary()

    print("\n[3/4] Training …")
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1,
    )
    history = autoencoder.fit(
        X, X,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    print("\n[4/4] Saving model and embeddings …")
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save the encoder (used at inference time)
    encoder.save(os.path.join(MODEL_DIR, "encoder"))

    # Pre-compute and store embeddings for all movies
    embeddings = encoder.predict(X)
    np.save(os.path.join(MODEL_DIR, "embeddings.npy"), embeddings)

    # Persist preprocessing objects
    with open(os.path.join(MODEL_DIR, "mlb.pkl"), "wb") as fh:
        pickle.dump(mlb, fh)

    # Persist the processed dataframe (with genre_list column)
    df.to_csv(os.path.join(MODEL_DIR, "movies_processed.csv"), index=False)

    final_loss = history.history["loss"][-1]
    print(f"\n  Training complete. Final loss: {final_loss:.6f}")
    print(f"  Artifacts saved to:  {MODEL_DIR}/\n")

    return df, embeddings


# ---------------------------------------------------------------------------
# Inference helpers (used by app.py)
# ---------------------------------------------------------------------------

def _load_artifacts():
    """
    Lazy-loads the encoder, embeddings, and processed DataFrame.
    Returns (encoder, embeddings, df, mlb) or raises RuntimeError if
    the model has not been trained yet.
    """
    encoder_path = os.path.join(MODEL_DIR, "encoder")
    if not os.path.exists(encoder_path):
        raise RuntimeError(
            "Model not found. Please run  python model.py  first."
        )

    encoder   = keras.models.load_model(encoder_path)
    embeddings = np.load(os.path.join(MODEL_DIR, "embeddings.npy"))
    df         = pd.read_csv(os.path.join(MODEL_DIR, "movies_processed.csv"))

    with open(os.path.join(MODEL_DIR, "mlb.pkl"), "rb") as fh:
        mlb = pickle.load(fh)

    return encoder, embeddings, df, mlb


def get_recommendations_by_title(movie_title: str, top_n: int = 10):
    """
    Find movies similar to `movie_title` using cosine similarity in
    embedding space.

    Returns
    -------
    (results_df, info_message)
        results_df   : DataFrame with title, genres, rating, year, similarity
                       columns, sorted by similarity descending.
                       None on error.
        info_message : name of the matched movie, or an error string.
    """
    try:
        _, embeddings, df, _ = _load_artifacts()
    except RuntimeError as err:
        return None, str(err)

    # Case-insensitive partial match in title
    mask = df["title"].str.lower().str.contains(
        movie_title.strip().lower(), na=False, regex=False
    )

    if not mask.any():
        return None, (
            f"No movie found matching \"{movie_title}\". "
            "Try a different name or check the spelling."
        )

    # Among matches, pick the one with the highest rating
    best_idx   = df[mask]["rating"].idxmax()
    query_emb  = embeddings[best_idx].reshape(1, -1)
    match_name = df.loc[best_idx, "title"]

    # Cosine similarity against every movie
    sims = cosine_similarity(query_emb, embeddings)[0]

    # Sort descending, skip the query movie itself
    ranked = np.argsort(sims)[::-1]
    ranked = [i for i in ranked if i != best_idx][:top_n]

    results = df.iloc[ranked][["title", "genres", "rating", "year"]].copy()
    results["similarity"] = np.round(sims[ranked], 4)
    results = results.reset_index(drop=True)

    return results, match_name


def get_recommendations_by_genre(genre: str, top_n: int = 10):
    """
    Return the top-rated movies that contain `genre` in their genre list.

    Returns
    -------
    (results_df, info_message)
        results_df   : DataFrame with title, genres, rating, year columns.
                       None on error.
        info_message : genre string, or an error string.
    """
    try:
        _, _, df, _ = _load_artifacts()
    except RuntimeError as err:
        return None, str(err)

    mask = df["genres"].str.contains(genre, case=False, na=False)

    if not mask.any():
        return None, f"No movies found for genre \"{genre}\"."

    results = (
        df[mask]
        .sort_values("rating", ascending=False)
        .head(top_n)[["title", "genres", "rating", "year"]]
        .reset_index(drop=True)
    )

    return results, genre


def model_is_trained() -> bool:
    """Quick check – returns True if saved model artifacts exist."""
    return os.path.exists(os.path.join(MODEL_DIR, "encoder"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_model()
