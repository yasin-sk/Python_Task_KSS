# ============================================================
# IGN DATA ANALYSIS + FASTAPI JWT AUTHENTICATION
# Uses ONLY the 5 scenarios from the original main.py
# ============================================================

# Install required packages:
# pip install fastapi uvicorn python-jose pandas numpy matplotlib

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
from jose import JWTError, jwt
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI()


# ============================================================
# JWT CONFIGURATION (from Todo_Token 2.py)
# ============================================================

SECRET_KEY = "mysecretkey"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE = timedelta(minutes=5)


class Login(BaseModel):
    username: str
    password: str


def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + ACCESS_TOKEN_EXPIRE
    to_encode.update({"exp": expire})

    encoded_jwt = jwt.encode(
        to_encode,
        SECRET_KEY,
        algorithm=ALGORITHM
    )
    return encoded_jwt


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


def verify_token(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        username = payload.get("sub")

        if username is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid token"
            )

        return username

    except JWTError:
        raise HTTPException(
            status_code=401,
            detail="Token expired or invalid"
        )


# ============================================================
# DATASET
# ============================================================

# Keep ign.csv in the same folder as main.py.
DATASET_PATH = "ign.csv"


def load_and_preprocess_data():
    # SCENARIO 1: Data Loading & Preprocessing

    data = pd.read_csv(DATASET_PATH)

    data.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")

    required_columns = [
        "score", "genre", "platform",
        "release_year", "release_month", "release_day"
    ]

    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset is missing required columns: {missing_columns}"
        )

    # Check missing values in score, genre and platform.
    missing_values_before = data[["score", "genre", "platform"]].isnull().sum()

    # Convert score to numeric and fill missing values with mean.
    data["score"] = pd.to_numeric(data["score"], errors="coerce")
    average_score = data["score"].mean()
    data["score"] = data["score"].fillna(average_score)

    # Fill categorical missing values with mode.
    for column in ["genre", "platform"]:
        mode_values = data[column].mode()
        if not mode_values.empty:
            data[column] = data[column].fillna(mode_values[0])

    # Ensure the requested data types.
    data["score"] = data["score"].astype("float64")

    for column in ["release_year", "release_month", "release_day"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].fillna(0).astype("int32")

    missing_values_after = data[["score", "genre", "platform"]].isnull().sum()

    return data, missing_values_before, missing_values_after


# ============================================================
# HOME API
# ============================================================

@app.get("/")
def home():
    return {
        "message": "IGN Data Analysis with FastAPI and JWT Authentication"
    }


# ============================================================
# LOGIN API
# ============================================================

@app.post("/login")
def login(user: Login):
    if user.username != "admin" or user.password != "admin123":
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password"
        )

    access_token = create_access_token(
        data={"sub": user.username}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": "5 minutes"
    }


# ============================================================
# SCENARIO 1: DATA LOADING & PREPROCESSING
# ============================================================

@app.get("/scenario1")
def scenario1(user: str = Depends(verify_token)):
    data, missing_before, missing_after = load_and_preprocess_data()

    return {
        "scenario": "Scenario 1: Data Loading & Preprocessing",
        "first_5_rows": data.head().replace({np.nan: None}).to_dict(orient="records"),
        "last_5_rows": data.tail().replace({np.nan: None}).to_dict(orient="records"),
        "shape": list(data.shape),
        "missing_values_before": missing_before.to_dict(),
        "missing_values_after": missing_after.to_dict(),
        "data_types": {
            "score": str(data["score"].dtype),
            "release_year": str(data["release_year"].dtype),
            "release_month": str(data["release_month"].dtype),
            "release_day": str(data["release_day"].dtype)
        }
    }


# ============================================================
# SCENARIO 2: LINE GRAPH (SCORE TREND) + SAVE
# ============================================================

@app.get("/scenario2")
def scenario2(user: str = Depends(verify_token)):
    data, _, _ = load_and_preprocess_data()

    grouped_year = data.groupby("release_year")["score"].mean()

    years = grouped_year.index.to_numpy()
    avg_scores = grouped_year.values

    plt.figure()
    plt.plot(years, avg_scores, marker="o")
    plt.title("Average Game Score Over Years")
    plt.xlabel("release_year")
    plt.ylabel("average_score")
    plt.tight_layout()
    plt.savefig("avg_score_trend.png")
    plt.close()

    return {
        "scenario": "Scenario 2: Line Graph (Score Trend) + Save",
        "average_score_per_year": grouped_year.to_dict(),
        "graph_saved_as": "avg_score_trend.png"
    }


# ============================================================
# SCENARIO 3: FILTERING + BAR CHART + SAVE
# ============================================================

@app.get("/scenario3")
def scenario3(user: str = Depends(verify_token)):
    data, _, _ = load_and_preprocess_data()

    filtered_data = data[data["score"] > 7]

    if "title" in filtered_data.columns:
        top_rated_games = filtered_data.groupby("platform")["title"].count()
    else:
        top_rated_games = filtered_data.groupby("platform").size()

    top_10 = top_rated_games.sort_values(ascending=False).head(10)

    platforms = top_10.index.to_numpy()
    counts = top_10.values

    plt.figure()
    plt.bar(platforms, counts)
    plt.title("Top 10 Platforms by High-Rated Games")
    plt.xlabel("Platform")
    plt.ylabel("Number of Games")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("top_platforms_bar.png")
    plt.close()

    return {
        "scenario": "Scenario 3: Filtering + Bar Chart + Save",
        "top_10_platforms": top_10.to_dict(),
        "graph_saved_as": "top_platforms_bar.png"
    }


# ============================================================
# SCENARIO 4: AGGREGATION + PIE CHART + SAVE
# ============================================================

@app.get("/scenario4")
def scenario4(user: str = Depends(verify_token)):
    data, _, _ = load_and_preprocess_data()

    genre_counts = data["genre"].value_counts()
    top_5 = genre_counts.head(5)

    genres = top_5.index.to_numpy()
    counts = top_5.values

    plt.figure()
    plt.pie(counts, labels=genres, autopct="%1.1f%%")
    plt.title("Genre Distribution")
    plt.tight_layout()
    plt.savefig("genre_distribution.png")
    plt.close()

    return {
        "scenario": "Scenario 4: Aggregation + Pie Chart + Save",
        "top_5_genres": top_5.to_dict(),
        "graph_saved_as": "genre_distribution.png"
    }


# ============================================================
# SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS
# ============================================================

@app.get("/scenario5")
def scenario5(user: str = Depends(verify_token)):
    data, _, _ = load_and_preprocess_data()

    # Part 1: Feature Engineering
    data["score_category"] = np.where(
        data["score"] >= 9,
        "Excellent",
        np.where(data["score"] >= 7, "Good", "Average")
    )

    if "editors_choice" not in data.columns:
        raise HTTPException(
            status_code=400,
            detail="Dataset is missing the editors_choice column required for Scenario 5"
        )

    data["editors_choice"] = data["editors_choice"].map({"Y": 1, "N": 0})

    # Part 2: NumPy Analysis
    yearly_avg = data.groupby("release_year")["score"].mean()

    years = yearly_avg.index.to_numpy()
    avg_scores = yearly_avg.values

    score_growth = np.diff(avg_scores)

    # Part 3: Visualizations

    # Line Graph
    plt.figure()
    plt.plot(years, avg_scores, marker="o")
    plt.title("Average Score Trend Over Years")
    plt.xlabel("Release Year")
    plt.ylabel("Average Score")
    plt.tight_layout()
    plt.savefig("score_trend.png")
    plt.close()

    # Stacked Bar Chart
    category_counts = data.pivot_table(
        index="release_year",
        columns="score_category",
        aggfunc="size",
        fill_value=0
    )

    category_counts.plot(kind="bar", stacked=True)
    plt.title("Score Category Distribution per Year")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Games")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("score_category_stacked.png")
    plt.close()

    # Histogram
    plt.figure()
    plt.hist(data["score"], bins=20)
    plt.title("Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("score_distribution.png")
    plt.close()

    # Part 5: Insights
    max_year = yearly_avg.idxmax()
    max_score = yearly_avg.max()

    if len(score_growth) > 0 and score_growth.mean() > 0:
        trend = "Scores are increasing over time"
    else:
        trend = "Scores are decreasing or fluctuating"

    editors_avg = data.groupby("editors_choice")["score"].mean()

    if 1 in editors_avg.index and 0 in editors_avg.index:
        editors_choice_insight = (
            "Editors' Choice games generally have higher scores"
            if editors_avg.loc[1] > editors_avg.loc[0]
            else "Editors' Choice does not strongly correlate with higher scores"
        )
    else:
        editors_choice_insight = "Not enough Y and N editor-choice values to compare"

    return {
        "scenario": "Scenario 5: Advanced Analysis + Multiple Graphs",
        "yearly_score_growth": score_growth.tolist(),
        "year_with_highest_average_score": int(max_year),
        "highest_average_score": float(max_score),
        "overall_trend": trend,
        "average_score_by_editors_choice": editors_avg.to_dict(),
        "editors_choice_insight": editors_choice_insight,
        "graphs_saved": [
            "score_trend.png",
            "score_category_stacked.png",
            "score_distribution.png"
        ]
    }


# ============================================================
# RUN SERVER
# ============================================================

# Run in terminal:
# uvicorn main:app --reload
#
# Swagger documentation:
# http://127.0.0.1:8000/docs
#
# First call POST /login with:
# username: admin
# password: admin123
#
# Click Authorize in Swagger and enter the returned access token.
# Then call /scenario1, /scenario2, /scenario3, /scenario4 or /scenario5.
