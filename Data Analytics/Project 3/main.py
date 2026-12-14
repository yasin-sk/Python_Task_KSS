# ============================================================================
#                         SCOTTISH HILLS DATA ANALYSIS
# ============================================================================
# Project: Q3 - Scottish Hills Dataset
# Libraries: Pandas, NumPy, Matplotlib
#
# IMPORTANT DATASET NOTE:
# The supplied CSV contains these columns:
# Hill Name, Height, Latitude, Longitude, and Osgrid.
# It DOES NOT contain a Region column. To complete the questions that require
# Region, this script creates a reproducible approximate Region from the
# median Latitude and Longitude:
#   Latitude >= median  -> North; otherwise South
#   Longitude >= median -> East; otherwise West
# This creates North-East, North-West, South-East, and South-West groups.
# These are coordinate-based quadrants, not official Scottish administrative
# or mountain regions. Change the rule if your instructor supplied a specific
# geographic mapping.
#
# Height-category rule follows the QUESTION (not the slightly different range
# printed in the PDF report):
#   Height >= 1000       -> Very High
#   800 <= Height < 1000 -> High
#   Height < 800         -> Moderate
#
# All generated graphs are saved in the ./graphs folder.
# ============================================================================

# ------------------------------ IMPORT LIBRARIES ----------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------ FILE PATHS ----------------------------------
DATA_FILE = "scottish_hills.csv"
GRAPH_DIR = "graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

# ------------------------------ LOAD DATA -----------------------------------
# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(DATA_FILE)

# Remove accidental spaces from column names, if any.
df.columns = df.columns.str.strip()

print("=" * 78)
print("                 SCOTTISH HILLS DATA ANALYSIS")
print("=" * 78)
print("\nDataset loaded successfully!")
print("Dataset shape (rows, columns):", df.shape)

# Confirm that the columns required by the assignment are available.
required_columns = ["Hill Name", "Height", "Latitude", "Longitude"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Required column(s) missing from CSV: {missing_columns}")

# ============================================================================
# SCENARIO 1: DATA LOADING & BASIC CLEANING
# ============================================================================
# Tasks:
# 1. Load the dataset using Pandas.
# 2. Display the first 5 rows and column names.
# 3. Check missing values in Height and Region.
# 4. Fill Height with mean and Region with mode.
# 5. Convert Height to numeric if required.
#
# Note: Region is not present in the original CSV. It is created below from
# Latitude and Longitude so the later Region-based tasks can be performed.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 1: DATA LOADING & BASIC CLEANING")
print("=" * 78)

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

# Convert Height to numeric. Invalid values become NaN and are handled below.
df["Height"] = pd.to_numeric(df["Height"], errors="coerce")

# Create Region because the supplied CSV has no Region column.
# Median coordinate splits provide a simple, transparent four-quadrant grouping.
latitude_midpoint = df["Latitude"].median()
longitude_midpoint = df["Longitude"].median()

north_south = np.where(df["Latitude"] >= latitude_midpoint, "North", "South")
east_west = np.where(df["Longitude"] >= longitude_midpoint, "East", "West")
df["Region"] = [f"{ns}-{ew}" for ns, ew in zip(north_south, east_west)]

print("\nRegion column was not in the source CSV.")
print("A coordinate-based Region column has been created using median splits:")
print(f"Latitude median: {latitude_midpoint:.6f}")
print(f"Longitude median: {longitude_midpoint:.6f}")

# Check missing values in the two requested columns.
print("\nMissing values BEFORE cleaning:")
print(df[["Height", "Region"]].isnull().sum())

# Fill missing Height values using the column mean.
height_mean = df["Height"].mean()
if df["Height"].isnull().any():
    df["Height"] = df["Height"].fillna(height_mean)

# Fill missing Region values using the most frequent value (mode).
region_mode = df["Region"].mode()
if df["Region"].isnull().any() and not region_mode.empty:
    df["Region"] = df["Region"].fillna(region_mode.iloc[0])

print("\nMissing values AFTER cleaning:")
print(df[["Height", "Region"]].isnull().sum())
print("\nHeight data type after conversion:", df["Height"].dtype)
print("\nRegion distribution:")
print(df["Region"].value_counts())

# ============================================================================
# SCENARIO 2: LINE GRAPH + SAVE
# ============================================================================
# Tasks:
# 1. Select Hill Name and Height.
# 2. Take the first 10 rows.
# 3. Convert Height into a NumPy array.
# 4. Plot index (0-9) against Height.
# 5. Add title and axis labels.
# 6. Save as hill_heights_line.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 2: LINE GRAPH OF FIRST 10 HILLS")
print("=" * 78)

first_ten_hills = df[["Hill Name", "Height"]].head(10).copy()
height_array_first_ten = first_ten_hills["Height"].to_numpy()
index_array_first_ten = np.arange(len(height_array_first_ten))

print("\nFirst 10 hills selected:")
print(first_ten_hills.to_string(index=False))
print("\nNumPy Height array:")
print(height_array_first_ten)

plt.figure(figsize=(10, 5))
plt.plot(index_array_first_ten, height_array_first_ten, marker="o", linewidth=2)
plt.title("Height Variation of First 10 Scottish Hills")
plt.xlabel("Index (0-9)")
plt.ylabel("Height (meters)")
plt.xticks(index_array_first_ten)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "hill_heights_line.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/hill_heights_line.png")

# ============================================================================
# SCENARIO 3: FILTERING + BAR CHART + SAVE
# ============================================================================
# Tasks:
# 1. Filter hills where Height > 900.
# 2. Count hills per Region.
# 3. Select top regions.
# 4. Convert results into NumPy arrays.
# 5. Plot Region vs count and rotate labels.
# 6. Save as tall_hills_bar.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 3: TALL HILLS PER REGION (HEIGHT > 900)")
print("=" * 78)

tall_hills = df[df["Height"] > 900].copy()
tall_hills_per_region = tall_hills["Region"].value_counts().head(10)

regions_array = tall_hills_per_region.index.to_numpy()
tall_hill_counts_array = tall_hills_per_region.to_numpy()

print("\nNumber of hills taller than 900 meters:", len(tall_hills))
print("\nTop regions by number of hills taller than 900 meters:")
print(tall_hills_per_region)

plt.figure(figsize=(10, 6))
plt.bar(regions_array, tall_hill_counts_array)
plt.title("Number of Tall Hills (Height > 900 m) per Region")
plt.xlabel("Region")
plt.ylabel("Number of Hills")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "tall_hills_bar.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/tall_hills_bar.png")

# ============================================================================
# SCENARIO 4: PIE CHART (REGION DISTRIBUTION) + SAVE
# ============================================================================
# Tasks:
# 1. Count hills per Region.
# 2. Select the top 5 regions.
# 3. Prepare labels and values.
# 4. Plot a pie chart with percentage labels.
# 5. Save as region_distribution.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 4: PIE CHART OF HILL DISTRIBUTION BY REGION")
print("=" * 78)

hills_per_region = df["Region"].value_counts()
top_five_regions = hills_per_region.head(5)
region_labels = top_five_regions.index.to_numpy()
region_values = top_five_regions.to_numpy()

print("\nTop 5 regions by total number of hills:")
print(top_five_regions)

plt.figure(figsize=(8, 8))
plt.pie(
    region_values,
    labels=region_labels,
    autopct="%.1f%%",
    startangle=90,
    counterclock=False
)
plt.title("Distribution of Scottish Hills by Region (Top 5)")
plt.axis("equal")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "region_distribution.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/region_distribution.png")

# ============================================================================
# SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS
# ============================================================================
# Part 1 - Create Height Category:
#   Height >= 1000       -> Very High
#   800 <= Height < 1000 -> High
#   Height < 800         -> Moderate
#
# Part 2 - Convert Height to NumPy array and calculate consecutive differences
#          using np.diff(). The difference follows the row order in the CSV;
#          it is NOT a time-based or geographic progression.
#
# Part 3 - Create a line graph, stacked bar chart, and histogram.
# Part 4 - Save all three graphs in the graphs folder.
# Part 5 - Print insights based on the actual dataset.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS")
print("=" * 78)

# --------------------------- PART 1: FEATURE CREATION -----------------------
# pd.cut() assigns each hill to one of the three requested height ranges.
# The bins are left-inclusive for High and Very High, as specified.
df["Height Category"] = pd.cut(
    df["Height"],
    bins=[-np.inf, 800, 1000, np.inf],
    labels=["Moderate", "High", "Very High"],
    right=False
)

# --------------------------- PART 2: NUMPY USAGE ----------------------------
height_array = df["Height"].to_numpy()
height_differences = np.diff(height_array)

print("\nFirst 10 Height values as a NumPy array:")
print(height_array[:10])
print("\nFirst 10 consecutive height differences using np.diff():")
print(height_differences[:10])

# --------------------------- PART 3A: LINE GRAPH -----------------------------
# Plot the height of every hill using its row index as the X-axis.
fig_trend = plt.figure(figsize=(12, 5))
plt.plot(np.arange(len(height_array)), height_array, linewidth=1.2)
plt.title("Height Trend of All Scottish Hills")
plt.xlabel("Hill Index (CSV row order)")
plt.ylabel("Height (meters)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()

# --------------------------- PART 3B: STACKED BAR CHART ----------------------
# Count each Height Category inside every Region.
# reindex() guarantees that all three categories appear, even if a category
# has zero hills in the supplied dataset.
category_order = ["Moderate", "High", "Very High"]
category_region_counts = pd.crosstab(df["Region"], df["Height Category"])
category_region_counts = category_region_counts.reindex(columns=category_order, fill_value=0)

print("\nHeight Category counts per Region:")
print(category_region_counts)

category_region_counts.plot(kind="bar", stacked=True, figsize=(10, 6))
fig_category_stacked = plt.gcf()
plt.title("Height Category Distribution per Region")
plt.xlabel("Region")
plt.ylabel("Number of Hills")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Height Category")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

# --------------------------- PART 3C: HISTOGRAM ------------------------------
# A histogram shows how frequently different height ranges occur.
fig_histogram = plt.figure(figsize=(10, 5))
plt.hist(df["Height"], bins=15, edgecolor="black")
plt.title("Distribution of Scottish Hill Heights")
plt.xlabel("Height (meters)")
plt.ylabel("Frequency (number of hills)")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

# --------------------------- PART 4: SAVE ALL GRAPHS ------------------------
# Save the three Scenario 5 figures created in Part 3.
# Keeping the figure objects in variables lets us save each exact graph here.
fig_trend.savefig(os.path.join(GRAPH_DIR, "height_trend.png"), dpi=300, bbox_inches="tight")
fig_category_stacked.savefig(
    os.path.join(GRAPH_DIR, "height_category_stacked.png"),
    dpi=300,
    bbox_inches="tight"
)
fig_histogram.savefig(os.path.join(GRAPH_DIR, "height_histogram.png"), dpi=300, bbox_inches="tight")

print("\nPART 4: ALL SCENARIO 5 GRAPHS SAVED SUCCESSFULLY")
print("1. graphs/height_trend.png")
print("2. graphs/height_category_stacked.png")
print("3. graphs/height_histogram.png")

# Display the completed Scenario 5 graphs after saving them.
plt.show()
plt.close("all")

# --------------------------- PART 5: DATA-DRIVEN INSIGHTS --------------------
# Tallest region by average height (the measure used in the reference report).
average_height_by_region = df.groupby("Region")["Height"].mean().sort_values(ascending=False)
tallest_average_region = average_height_by_region.index[0]
tallest_average_value = average_height_by_region.iloc[0]

# Also identify the region containing the single tallest hill.
tallest_hill_row = df.loc[df["Height"].idxmax()]

# Find the most common height category.
category_counts = df["Height Category"].value_counts().reindex(category_order, fill_value=0)
most_common_category = category_counts.idxmax()
most_common_category_count = int(category_counts.max())

print("\n" + "-" * 78)
print("KEY INSIGHTS")
print("-" * 78)
print("\n1. Region with the highest AVERAGE hill height:")
print(f"   {tallest_average_region}: {tallest_average_value:.2f} meters")
print("\nAverage height by region:")
print(average_height_by_region.round(2))

print("\n2. Region containing the single tallest hill:")
print(f"   Hill: {tallest_hill_row['Hill Name']}")
print(f"   Height: {tallest_hill_row['Height']:.2f} meters")
print(f"   Region: {tallest_hill_row['Region']}")

print("\n3. Most common Height Category:")
print(f"   {most_common_category}: {most_common_category_count} hills")
print("\nHeight Category totals:")
print(category_counts)

print("\n4. Height distribution summary:")
print(f"   Minimum height: {df['Height'].min():.2f} meters")
print(f"   Maximum height: {df['Height'].max():.2f} meters")
print(f"   Mean height:    {df['Height'].mean():.2f} meters")
print(f"   Median height:  {df['Height'].median():.2f} meters")

print("\n5. Interpretation of consecutive height differences:")
print(f"   Positive differences: {(height_differences > 0).sum()}")
print(f"   Negative differences: {(height_differences < 0).sum()}")
print(f"   Zero differences:     {(height_differences == 0).sum()}")
print("   Note: These differences compare consecutive CSV rows only.")

# --------------------------- FINAL CONCLUSION -------------------------------
print("\n" + "=" * 78)
print("FINAL CONCLUSION")
print("=" * 78)
print(
    f"The dataset contains {len(df)} hills. The tallest average-height region "
    f"under the coordinate-based grouping is {tallest_average_region} "
    f"({tallest_average_value:.2f} m). The most common height category is "
    f"{most_common_category} ({most_common_category_count} hills). The line "
    "graph shows height variation in CSV row order, the stacked bar chart "
    "compares height categories across the derived regions, and the histogram "
    "shows the frequency distribution of hill heights. Because the source CSV "
    "does not include an official Region field, all region-based conclusions "
    "depend on the stated latitude/longitude median-split assumption."
)

print("\nAll graphs have been saved successfully in the 'graphs' folder.")
print("=" * 78)
