from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Paths

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "ml-100k"

RATINGS_PATH = DATA_DIR / "u.data"
MOVIES_PATH = DATA_DIR / "u.item"


# Load data

def load_data():
    ratings = pd.read_csv(
        RATINGS_PATH,
        sep="\t",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
    )

    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")

    movies = pd.read_csv(
        MOVIES_PATH,
        sep="|",
        header=None,
        names=[
            "movie_id",
            "movie_title",
            "release_date",
            "empty_column",
            "url",
            "unknown",
            "Action",
            "Adventure",
            "Animation",
            "Children's",
            "Comedy",
            "Crime",
            "Documentary",
            "Drama",
            "Fantasy",
            "Film-Noir",
            "Horror",
            "Musical",
            "Mystery",
            "Romance",
            "Sci-Fi",
            "Thriller",
            "War",
            "Western",
        ],
        encoding="latin-1",
    )

    movies = movies.drop(["empty_column", "url"], axis=1)

    return ratings, movies


# Prepare data

def prepare_data(ratings, movies):
    merged = pd.merge(
        ratings,
        movies,
        how="left",
        on="movie_id",
    )

    merged = merged[merged["movie_title"] != "unknown"]

    movies_stats = (
        merged.groupby("movie_title")
        .agg(
            rating_count=("rating", "size"),
            avg_rating=("rating", "mean"),
        )
        .reset_index()
    )

    movies_stats_filtered = movies_stats[
        movies_stats["rating_count"] >= 50
    ].copy()

    movies_stats_filtered["score"] = (
        movies_stats_filtered["rating_count"]
        * movies_stats_filtered["avg_rating"]
    )

    popularity_based_recommendation = (
        movies_stats_filtered
        .sort_values("score", ascending=False)
        .head(10)
    )

    movies_full = (
        movies[movies["movie_title"] != "unknown"]
        .merge(movies_stats, on="movie_title", how="left")
        .reset_index(drop=True)
    )

    return (
        merged,
        movies_stats,
        popularity_based_recommendation,
        movies_full,
    )


# Popularity-Based

def recommend_by_popularity(movies_stats, top_n=10, min_ratings=50):
    filtered = movies_stats[
        movies_stats["rating_count"] >= min_ratings
    ].copy()

    filtered["score"] = (
        filtered["rating_count"] * filtered["avg_rating"]
    )

    return (
        filtered
        .sort_values("score", ascending=False)
        .head(top_n)
        [["movie_title", "rating_count", "avg_rating", "score"]]
        .reset_index(drop=True)
    )


# Content-Based

GENRE_COLS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def find_movie_by_title(title, df):
    query = title.strip().casefold()

    exact = df[
        df["movie_title"].str.casefold().eq(query)
    ]

    if not exact.empty:
        return exact

    return df[
        df["movie_title"].str.contains(
            query,
            case=False,
            na=False,
            regex=False,
        )
    ]


def recommend_by_genres(title, movies_full, top_n=10):
    found = find_movie_by_title(title, movies_full)

    if found.empty:
        return pd.DataFrame()

    movie = found.iloc[0]
    target_genres = movie[GENRE_COLS].astype(int)

    selected_genres = target_genres[
        target_genres == 1
    ].index

    same_genre_mask = (
        movies_full[GENRE_COLS]
        .eq(1)
        .loc[:, selected_genres]
        .any(axis=1)
    )

    candidates = movies_full[
        same_genre_mask
        & (movies_full["movie_title"] != movie["movie_title"])
    ].copy()

    return (
        candidates
        .sort_values(
            ["avg_rating", "rating_count"],
            ascending=False,
        )
        .head(top_n)
        [["movie_title", "rating_count", "avg_rating"]]
        .reset_index(drop=True)
    )


def build_tfidf(movies_full):
    genre_matrix = movies_full[GENRE_COLS].values

    genres_text = [
        " ".join(
            [
                GENRE_COLS[i]
                for i in range(len(GENRE_COLS))
                if row[i] == 1
            ]
        )
        for row in genre_matrix
    ]

    movies_full = movies_full.copy()
    movies_full["content_text"] = (
        pd.Series(genres_text, index=movies_full.index)
        + " "
        + movies_full["movie_title"].fillna("")
    )

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(
        movies_full["content_text"]
    )

    cosine_sim = cosine_similarity(
        tfidf_matrix,
        tfidf_matrix,
    )

    return movies_full, cosine_sim


def recommend_by_tfidf(
    title,
    movies_full,
    cosine_sim,
    top_n=10,
):
    found = find_movie_by_title(title, movies_full)

    if found.empty:
        return pd.DataFrame()

    movie_idx = found.index[0]

    sim_scores = list(
        enumerate(cosine_sim[movie_idx])
    )

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True,
    )[1 : top_n * 3 + 1]

    candidates_idx = [
        idx for idx, _ in sim_scores
    ]

    scores_dict = dict(sim_scores)

    result = movies_full.loc[
        candidates_idx,
        ["movie_title", "rating_count", "avg_rating"],
    ].copy()

    result["similarity"] = [
        round(scores_dict[idx], 2)
        for idx in candidates_idx
    ]

    return (
        result
        .sort_values(
            ["similarity", "avg_rating", "rating_count"],
            ascending=False,
        )
        .head(top_n)
        .reset_index(drop=True)
    )


# Collaborative Filtering
# User-Based

def build_user_item_matrix(ratings):
    return ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating",
    )


def find_similar_users(
    user_id,
    df,
    top_n=10,
    min_common_movies=20,
):
    if user_id not in df.index:
        return pd.DataFrame(
            columns=[
                "user_id",
                "similarity",
                "common_movies",
            ]
        )

    target = df.loc[user_id]

    common_counts = (
        df.notna()
        .mul(target.notna(), axis=1)
        .sum(axis=1)
    )

    valid_mask = (
        (common_counts >= min_common_movies)
        & (df.index != user_id)
    )

    candidates_df = df[valid_mask]

    if candidates_df.empty:
        return pd.DataFrame(
            columns=[
                "user_id",
                "similarity",
                "common_movies",
            ]
        )

    target_vector = (
        target.fillna(0)
        .values
        .reshape(1, -1)
    )

    candidates_matrix = (
        candidates_df.fillna(0).values
    )

    sims = cosine_similarity(
        target_vector,
        candidates_matrix,
    )[0]

    result = pd.DataFrame(
        {
            "user_id": candidates_df.index,
            "similarity": sims,
            "common_movies": common_counts.loc[
                candidates_df.index
            ].values,
        }
    )

    return (
        result
        .sort_values(
            ["similarity", "common_movies"],
            ascending=[False, False],
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def recommend_user_based(
    user_id,
    df,
    top_n=10,
):
    similar_users = find_similar_users(
        user_id=user_id,
        df=df,
    )

    if similar_users.empty:
        return pd.DataFrame(
            columns=[
                "movie_id",
                "predicted_rating",
            ]
        )

    sim_users_ids = (
        similar_users["user_id"].values
    )

    sim_scores = (
        similar_users
        .set_index("user_id")["similarity"]
    )

    target_ratings = df.loc[user_id]

    unseen_movies = target_ratings[
        target_ratings.isna()
    ].index

    sim_users_matrix = df.loc[
        sim_users_ids,
        unseen_movies,
    ]

    weighted_ratings = (
        sim_users_matrix
        .mul(sim_scores, axis=0)
    )

    sim_sums = (
        sim_users_matrix.notna()
        .mul(sim_scores, axis=0)
        .sum(axis=0)
    )

    predicted_ratings = (
        weighted_ratings.sum(axis=0)
        / sim_sums
    )

    result = (
        predicted_ratings
        .dropna()
        .reset_index()
    )

    result.columns = [
        "movie_id",
        "predicted_rating",
    ]

    return (
        result
        .sort_values(
            "predicted_rating",
            ascending=False,
        )
        .head(top_n)
        .reset_index(drop=True)
    )


# Main

def main():
    ratings, movies = load_data()

    (
        merged,
        movies_stats,
        popularity_recommendations,
        movies_full,
    ) = prepare_data(
        ratings,
        movies,
    )

    print("Dataset loaded:")
    print(f"Ratings: {len(ratings)}")
    print(f"Users: {ratings['user_id'].nunique()}")
    print(f"Movies: {ratings['movie_id'].nunique()}")

    print("\nPopularity-Based:")
    print(
        recommend_by_popularity(
            movies_stats
        )
    )

    movies_full, cosine_sim = build_tfidf(
        movies_full
    )

    print("\nContent-Based by genres:")
    print(
        recommend_by_genres(
            "Toy Story (1995)",
            movies_full,
        )
    )

    print("\nContent-Based by TF-IDF:")
    print(
        recommend_by_tfidf(
            "Toy Story (1995)",
            movies_full,
            cosine_sim,
        )
    )

    user_item_matrix = build_user_item_matrix(
        ratings
    )

    print("\nUser-Based Collaborative Filtering:")
    recommendations = recommend_user_based(
        user_id=1,
        df=user_item_matrix,
    )

    print(recommendations)


if __name__ == "__main__":
    main()
