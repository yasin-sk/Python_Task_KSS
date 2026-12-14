# ============================================================================
#                         RAILWAY GAUGE TRENDS ANALYSIS
# ============================================================================
# Project: Railway Tracks Dataset (Post-2000: 2001-02 to 2019-20)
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
DATA_FILE = "railway_tracks_data.csv"
GRAPH_DIR = "graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

# ------------------------------ LOAD DATA -----------------------------------
# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(DATA_FILE)

# Remove accidental spaces from column names, if any.
df.columns = df.columns.str.strip()

print("=" * 78)
print("                 RAILWAY GAUGE TRENDS ANALYSIS (POST-2000)")
print("=" * 78)
print("\nDataset loaded successfully!")
print("Raw dataset shape (rows, columns):", df.shape)

# Confirm that the required columns are available.
required_columns = ["Year", "Broad Gauge", "Metre Gauge", "Narrow Gauge", "Total"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Required column(s) missing from CSV: {missing_columns}")

# ============================================================================
# SCENARIO 1: DATA LOADING, BASIC CLEANING & POST-2000 FILTERING
# ============================================================================
# Tasks:
# 1. Load the dataset using Pandas.
# 2. Clean numeric columns and extract Start_Year.
# 3. Filter dataset to keep only years after 2000 (Start_Year > 2000).
# 4. Display the first 5 rows, column names, and missing value checks.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 1: DATA LOADING & BASIC CLEANING (AFTER 2000)")
print("=" * 78)

# Convert gauge columns and Total to numeric, filling invalid/missing values with 0.
gauge_cols = ["Broad Gauge", "Metre Gauge", "Narrow Gauge"]
for col in gauge_cols + ["Total"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Extract numeric start year and keep only records after 2000.
df["Start_Year"] = df["Year"].str[:4].astype(int)
df = df[df["Start_Year"] > 2000].reset_index(drop=True)

print(f"\nFiltered dataset shape (years after 2000): {df.shape}")
print("\nFirst 5 rows of the post-2000 dataset:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values check:")
print(df.isnull().sum())

print("\nData types after conversion:")
print(df.dtypes)

# ============================================================================
# SCENARIO 2: LINE GRAPH + SAVE (TOTAL TRACK GROWTH AFTER 2000)
# ============================================================================
# Tasks:
# 1. Select Year and Total track length.
# 2. Convert arrays using NumPy.
# 3. Plot Year against Total track length.
# 4. Add title, axis labels, and grid.
# 5. Save as scenario2_total_growth.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 2: LINE GRAPH OF TOTAL RAILWAY NETWORK GROWTH (AFTER 2000)")
print("=" * 78)

years_array = df["Year"].to_numpy()
total_track_array = df["Total"].to_numpy()

first_year_total = total_track_array[0]
last_year_total = total_track_array[-1]
net_growth = last_year_total - first_year_total

print(f"\nFirst Year ({years_array[0]}) Total : {first_year_total:,.0f} km")
print(f"Last Year  ({years_array[-1]}) Total : {last_year_total:,.0f} km")
print(f"Net Expansion          : +{net_growth:,.0f} km (INCREASING trend)")

plt.figure(figsize=(10, 5))
plt.plot(years_array, total_track_array, marker="o", color="navy", linewidth=2)
plt.title(f"Growth of Total Railway Network ({years_array[0]} to {years_array[-1]})")
plt.xlabel("Fiscal Year")
plt.ylabel("Total Track Length (km)")
plt.xticks(range(0, len(years_array), 2), years_array[::2], rotation=45)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario2_total_growth.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario2_total_growth.png")

# ============================================================================
# SCENARIO 3: GROUPED BAR CHART + SAVE (GAUGE COMPARISON AFTER 2000)
# ============================================================================
# Tasks:
# 1. Calculate cumulative track-kilometers per gauge after 2000.
# 2. Convert results into NumPy arrays.
# 3. Plot a grouped bar chart comparing gauges across post-2000 years.
# 4. Save as scenario3_grouped_bar.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 3: RAILWAY GAUGE COMPARISON AFTER YEAR 2000")
print("=" * 78)

post_2000_sums = df[gauge_cols].sum()

broad_modern_array = df["Broad Gauge"].to_numpy()
metre_modern_array = df["Metre Gauge"].to_numpy()
narrow_modern_array = df["Narrow Gauge"].to_numpy()
x_idx = np.arange(len(years_array))
width = 0.26

print(f"\nCumulative Track-Kilometers ({years_array[0]} to {years_array[-1]}):")
print(post_2000_sums.to_string())
print(f"\nDominating gauge after 2000: {post_2000_sums.idxmax()}")

plt.figure(figsize=(12, 6))
plt.bar(x_idx - width, broad_modern_array, width, label="Broad Gauge", color="#1f77b4")
plt.bar(x_idx, metre_modern_array, width, label="Metre Gauge", color="#ff7f0e")
plt.bar(x_idx + width, narrow_modern_array, width, label="Narrow Gauge", color="#2ca02c")
plt.title("Comparison of Railway Gauges After Year 2000")
plt.xlabel("Fiscal Year")
plt.ylabel("Track Length (km)")
plt.xticks(x_idx, years_array, rotation=45, ha="right")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario3_grouped_bar.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario3_grouped_bar.png")

# ============================================================================
# SCENARIO 4: PIE CHART (OVERALL GAUGE CONTRIBUTION AFTER 2000) + SAVE
# ============================================================================
# Tasks:
# 1. Sum total track length for each gauge across post-2000 years.
# 2. Prepare labels and values as NumPy arrays.
# 3. Plot a pie chart with percentage labels.
# 4. Save as scenario4_contribution_pie.png.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 4: PIE CHART OF GAUGE SHARE AFTER YEAR 2000")
print("=" * 78)

all_time_totals = df[gauge_cols].sum()
gauge_labels = all_time_totals.index.to_numpy()
gauge_values = all_time_totals.to_numpy()

top_gauge_name = all_time_totals.idxmax()
top_gauge_share = (all_time_totals.max() / all_time_totals.sum()) * 100

print(f"\nCumulative Track Length by Gauge ({years_array[0]} to {years_array[-1]}):")
print(all_time_totals.to_string())
print(f"\nTop Contributing Gauge: {top_gauge_name} ({top_gauge_share:.1f}% of all track)")

plt.figure(figsize=(8, 8))
plt.pie(
    gauge_values,
    labels=gauge_labels,
    autopct="%.1f%%",
    startangle=140,
    explode=(0.06, 0, 0),
    colors=["#1f77b4", "#ff7f0e", "#2ca02c"],
)
plt.title(f"Share of Each Railway Gauge ({years_array[0]} to {years_array[-1]})")
plt.axis("equal")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "scenario4_contribution_pie.png"), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Graph saved: graphs/scenario4_contribution_pie.png")

# ============================================================================
# SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS (AFTER 2000)
# ============================================================================
# Part 1 - Feature Engineering: Calculate percentage share for each gauge.
# Part 2 - NumPy Usage: Calculate year-over-year differences using np.diff().
# Part 3 - Create a percentage share line graph and a stacked bar chart.
# Part 4 - Save both graphs in the graphs folder.
# Part 5 - Print data-driven insights and final conclusion.
# ============================================================================

print("\n" + "=" * 78)
print("SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS (AFTER 2000)")
print("=" * 78)

# --------------------------- PART 1: FEATURE CREATION -----------------------
df["% Broad Gauge"] = (df["Broad Gauge"] / df["Total"]) * 100
df["% Metre Gauge"] = (df["Metre Gauge"] / df["Total"]) * 100
df["% Narrow Gauge"] = (df["Narrow Gauge"] / df["Total"]) * 100

# --------------------------- PART 2: NUMPY USAGE ----------------------------
yearly_growth = np.diff(total_track_array)
growth_years = years_array[1:]
max_growth_idx = int(np.argmax(yearly_growth))

print("\nFirst 10 Total Track values (post-2000) as a NumPy array:")
print(total_track_array[:10])
print("\nFirst 10 year-over-year track changes using np.diff():")
print(yearly_growth[:10])

# --------------------------- PART 3A: PERCENTAGE LINE GRAPH -----------------
fig_pct_line = plt.figure(figsize=(11, 5))
plt.plot(years_array, df["% Broad Gauge"], marker="o", label="% Broad Gauge", color="#1f77b4", linewidth=2)
plt.plot(years_array, df["% Metre Gauge"], marker="s", label="% Metre Gauge", color="#ff7f0e", linewidth=2)
plt.plot(years_array, df["% Narrow Gauge"], marker="^", label="% Narrow Gauge", color="#2ca02c", linewidth=2)
plt.title(f"Percentage Share Trend of Railway Gauges ({years_array[0]} to {years_array[-1]})")
plt.xlabel("Fiscal Year")
plt.ylabel("Percentage of Total Network (%)")
