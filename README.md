# MovieLens Movie Recommendation System

A Python implementation of a movie recommendation engine using the MovieLens 100k dataset. This project demonstrates three fundamental approaches to building recommendation systems: Popularity-Based, Content-Based, and User-Based Collaborative Filtering.

## Overview

This project implements three distinct recommendation algorithms to suggest movies to users based on different strategies:

1. **Popularity-Based**: Recommends universally popular movies
2. **Content-Based**: Finds similar movies based on genre and title similarity
3. **Collaborative Filtering**: Predicts user preferences based on similar users' ratings

The MovieLens 100k dataset contains 100,000 ratings from 943 users on 1,682 movies.

## Features

### Popularity-Based Recommendations

- Calculates top-rated movies using a weighted score formula: `score = rating_count * avg_rating`
- Filters out cold-start items with insufficient evaluations (minimum 50 ratings)
- Avoids skewing results with obscure, highly-rated movies

### Content-Based Filtering

#### Genre Matching (Simple)
- Identifies movies sharing overlapping genres with a target title
- Filters candidates that share at least one genre
- Sorts results by average user rating and number of ratings
- Returns top 10 recommendations

#### TF-IDF + Cosine Similarity (Advanced)
- Constructs text representations combining genres and movie titles
- Vectorizes content using TfidfVectorizer
- Calculates similarity scores using cosine similarity
- Provides similarity scores for each recommendation
- More nuanced similarity detection based on feature importance

### User-Based Collaborative Filtering

- Builds a sparse User-Item rating matrix (943 x 1682)
- Computes cosine similarity between target user and candidates based on commonly rated items
- Requires minimum 20 shared rated movies to establish user similarity
- Predicts unobserved movie ratings via weighted averages from similar users
- Handles sparse data by only considering explicitly rated items