# ============================================================================
#                         IGN GAME REVIEWS ANALYSIS
# ============================================================================
# Project: IGN Game Reviews Dataset (2010 to 2024)
# Libraries: Pandas, NumPy, Matplotlib
#
# All generated graphs are saved in the ./graphs folder.
# ============================================================================

# ------------------------------ IMPORT LIBRARIES ----------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------ FILE PATHS ----------------------------------
DATA_FILE = "unique_ign_reviews.csv"
GRAPH_DIR = "graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

# ------------------------------ LOAD DATA -----------------------------------
# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(DATA_FILE)

# Remove accidental spaces from column names, if any.
df.columns = df.columns.str.strip()

print("=" * 78)
print("                      IGN GAME REVIEWS ANALYSIS")
print("=" * 78)
print("\nDataset loaded successfully!")
print("Raw dataset shape (rows, columns):", df.shape)

# Confirm that the required columns are available.
required_columns = [
    "score_phrase",
    "title",
    "url",
    "platform",
    "score",
    "genre",
    "editors_choice",
    "release_year",
    "release_month",
    "release_day",
]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Required column(s) missing from CSV: {missing_columns}")

# ============================================================================
# SCENARIO 1: DATA LOADING & PREPROCESSING
# ============================================================================
# Tasks:
# 1. Inspect the first 5 rows, last 5 rows, and shape of the dataset.
# 2. Drop unnecessary index columns (Unnamed: 0) if present.
# 3. Check and impute missing values in score, genre, and platform.
# 4. Verify and convert column data types.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 1: DATA LOADING & PREPROCESSING")
print("=" * 78)

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nLast 5 rows of the dataset:")
print(df.tail())

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values check BEFORE cleaning:")
print(df[["score", "genre", "platform"]].isnull().sum())

# Fill missing values using mean for numeric score and mode for categorical columns.
mean_score = float(df["score"].mean())
df["score"] = df["score"].fillna(mean_score)

mode_genre = str(df["genre"].mode()[0])
df["genre"] = df["genre"].fillna(mode_genre)

mode_platform = str(df["platform"].mode()[0])
df["platform"] = df["platform"].fillna(mode_platform)

# Convert columns to proper data types.
df["score"] = df["score"].astype(float)
df["release_year"] = df["release_year"].astype(int)
df["release_month"] = df["release_month"].astype(int)
df["release_day"] = df["release_day"].astype(int)

print("\nMissing values check AFTER cleaning:")
print(df.isnull().sum())

print("\nData types after conversion:")
print(df.dtypes)

# ============================================================================
# SCENARIO 2: LINE GRAPH + SAVE (SCORE TREND OVER YEARS)
# ============================================================================
# Tasks:
# 1. Group data by release_year and calculate average score.
# 2. Convert arrays using NumPy.
# 3. Plot release year against average review score.
# 4. Add title, axis labels, and grid.
# 5. Save as scenario2_avg_score_trend.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 2: LINE GRAPH OF SCORE TREND OVER YEARS")
print("=" * 78)

yearly_avg_series = df.groupby("release_year")["score"].mean()
years_arr = yearly_avg_series.index.to_numpy()
avg_scores_arr = yearly_avg_series.to_numpy()

print("\nAverage Review Score by Year:")
for yr, sc in zip(years_arr, avg_scores_arr):
    print(f"  - {yr}: {sc:.2f}")

plt.figure(figsize=(10, 5))
plt.plot(years_arr, avg_scores_arr, marker="o", color="royalblue", linewidth=2)
plt.title("Average Game Score Over Years")
plt.xlabel("Release Year")
plt.ylabel("Average Review Score")
plt.xticks(years_arr, rotation=45)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario2_avg_score_trend.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario2_avg_score_trend.png")

# ============================================================================
# SCENARIO 3: BAR CHART + SAVE (TOP PLATFORMS WITH SCORE > 7)
# ============================================================================
# Tasks:
# 1. Filter games with review scores greater than 7.
# 2. Count top 10 platforms and convert results into NumPy arrays.
# 3. Plot a bar chart comparing high-rated game counts per platform.
# 4. Save as scenario3_top_platforms_bar.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 3: TOP PLATFORMS (SCORE > 7)")
print("=" * 78)

high_rated_df = df[df["score"] > 7]
top_platforms_series = high_rated_df["platform"].value_counts().head(10)
platforms_arr = top_platforms_series.index.to_numpy()
platform_counts_arr = top_platforms_series.to_numpy()

print("\nHigh-Rated Game Counts by Platform:")
print(top_platforms_series.to_string())
print(f"\nDominating platform (Score > 7): {top_platforms_series.idxmax()}")

plt.figure(figsize=(10, 5))
plt.bar(platforms_arr, platform_counts_arr, color="teal", width=0.6)
plt.title("Top Platforms by High-Rated Games (Score > 7)")
plt.xlabel("Gaming Platform")
plt.ylabel("Count of High-Rated Games")
plt.xticks(rotation=40, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario3_top_platforms_bar.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario3_top_platforms_bar.png")

# ============================================================================
# SCENARIO 4: PIE CHART + SAVE (TOP 5 GENRE DISTRIBUTION)
# ============================================================================
# Tasks:
# 1. Count game releases for the top 5 genres.
# 2. Prepare labels and values as NumPy arrays.
# 3. Plot a pie chart with percentage labels.
# 4. Save as scenario4_genre_distribution.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 4: PIE CHART OF TOP 5 GAME GENRES")
print("=" * 78)

top_genres_series = df["genre"].value_counts().head(5)
genre_labels = top_genres_series.index.to_numpy()
genre_values = top_genres_series.to_numpy()

top_genre_name = top_genres_series.idxmax()
top_genre_share = (top_genres_series.max() / top_genres_series.sum()) * 100

print("\nTop 5 Game Genres:")
print(top_genres_series.to_string())
print(f"\nTop Contributing Genre: {top_genre_name} ({top_genre_share:.1f}% of top 5)")

plt.figure(figsize=(8, 8))
plt.pie(
    genre_values,
    labels=genre_labels,
    autopct="%.1f%%",
    startangle=140,
    colors=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
)
plt.title("Top 5 Game Genre Distribution")
plt.axis("equal")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario4_genre_distribution.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario4_genre_distribution.png")

# ============================================================================
# SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS
# ============================================================================
# Part 1 - Feature Engineering: Classify scores & encode Editors' Choice.
# Part 2 - NumPy Usage: Calculate year-over-year differences using np.diff().
# Part 3 - Create score trend, stacked category bar, and Editors' Choice charts.
# Part 4 - Save all graphs in the graphs folder.
# Part 5 - Print data-driven insights and final conclusion.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 5: ADVANCED ANALYSIS & FINAL INSIGHTS")
print("=" * 78)

# --------------------------- PART 1: FEATURE CREATION -----------------------
def classify_score(val):
    if val >= 9.0:
        return "Excellent"
    elif val >= 7.0:
        return "Good"
    else:
        return "Average"

df["score_category"] = df["score"].apply(classify_score)
df["editors_choice_num"] = df["editors_choice"].map({"Y": 1, "N": 0})

print("\nScore Category Counts:")
print(df["score_category"].value_counts().to_string())

# --------------------------- PART 2: NUMPY USAGE ----------------------------
yearly_score_growth = np.diff(avg_scores_arr)
growth_years = years_arr[1:]
best_year_idx = int(np.argmax(avg_scores_arr))
best_year = years_arr[best_year_idx]
best_year_score = avg_scores_arr[best_year_idx]

print("\nYear-over-Year Score Growth using np.diff():")
for yr, delta in zip(growth_years, yearly_score_growth):
    print(f"  - {yr}: {delta:+.2f}")

# --------------------------- PART 3A: SCORE TREND LINE GRAPH ----------------
plt.figure(figsize=(10, 5))
plt.plot(years_arr, avg_scores_arr, marker="s", color="darkgreen", linewidth=2)
plt.title("Average Review Score Trend per Release Year")
plt.xlabel("Release Year")
plt.ylabel("Average Score")
plt.xticks(years_arr, rotation=45)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario5a_score_trend.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario5a_score_trend.png")

