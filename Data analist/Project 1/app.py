# ==============================================================================
# PROJECT: RAILWAY GAUGE TRENDS - ALL 5 SCENARIOS (FIXED & COMPLETE)
# ==============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CSV_FILENAME = "railway_tracks_data.csv"
OUTPUT_FOLDER = "graphs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

UNIQUE_DATASET = """Year,Broad Gauge,Metre Gauge,Narrow Gauge,Total
1995-96,40620,18500,3790,62910
1996-97,41970,17210,3680,62860
1997-98,43080,15980,3610,62670
1998-99,44210,15120,3500,62830
1999-00,44380,15010,3390,62780
2000-01,44770,14980,3310,63060
2001-02,45090,14770,3280,63140
2002-03,45620,14360,3140,63120
2003-04,46800,13290,3120,63210
2004-05,47740,12660,3060,63460
2005-06,48570,11830,2930,63330
2006-07,49820,10620,2880,63320
2007-08,51080,9440,2750,63270
2008-09,52800,8470,2740,64010
2009-10,54250,7180,2540,63970
2010-11,55180,6800,2470,64450
2011-12,55950,6340,2310,64600
2012-13,57140,5990,2310,65440
2013-14,58170,5330,2300,65800
2014-15,58820,4900,2290,66010
2015-16,60510,3880,2290,66680
2016-17,61680,3470,2210,67360
2017-18,62040,3200,1690,66930
2018-19,62890,2810,1660,67360
2019-20,63950,2400,1600,67950
"""

with open(CSV_FILENAME, "w", encoding="utf-8") as file:
    file.write(UNIQUE_DATASET.strip() + "\n")

# ==============================================================================
# SCENARIO 1: BASIC DATA LOADING & CLEANING
# ==============================================================================
print("\n" + "=" * 70)
print("SCENARIO 1: BASIC DATA LOADING & CLEANING")
print("=" * 70)

df = pd.read_csv(CSV_FILENAME)
print("\n[Task 2a] First 5 rows:")
print(df.head())

print("\n[Task 2b] Column names:", list(df.columns))
print("\n[Task 3a] Missing values before cleaning:\n", df.isnull().sum())

df = df.fillna(0)
gauge_cols = ["Broad Gauge", "Metre Gauge", "Narrow Gauge"]
for col in gauge_cols + ["Total"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

print("\n[Task 4] Data types after conversion:\n", df.dtypes)
df["Start_Year"] = df["Year"].str[:4].astype(int)

# ==============================================================================
# SCENARIO 2: SIMPLE VISUALIZATION (TOTAL TRACK GROWTH)
# ==============================================================================
print("\n" + "=" * 70)
print("SCENARIO 2: SIMPLE VISUALIZATION (TOTAL TRACK GROWTH)")
print("=" * 70)

first_year_total = df["Total"].iloc[0]
last_year_total = df["Total"].iloc[-1]
net_growth = last_year_total - first_year_total

print(f"First Year ({df['Year'].iloc[0]}) Total : {first_year_total:,} km")
print(f"Last Year  ({df['Year'].iloc[-1]}) Total : {last_year_total:,} km")
print(f"Net Expansion          : +{net_growth:,} km (INCREASING trend)")

# ==============================================================================
# SCENARIO 3: FILTERING + GROUPED BAR CHART (YEARS AFTER 2000)
# ==============================================================================
print("\n" + "=" * 70)
print("SCENARIO 3: FILTERING + GROUPED BAR CHART (YEARS AFTER 2000)")
print("=" * 70)

modern_df = df[df["Start_Year"] > 2000]
modern_gauges = modern_df[["Year"] + gauge_cols]
post_2000_sums = modern_gauges[gauge_cols].sum()

print("Cumulative Track-Kilometers (2001-02 to 2019-20):")
print(post_2000_sums.to_string())
print(f"Dominating gauge after 2000: {post_2000_sums.idxmax()}")

# ==============================================================================
# SCENARIO 4: FEATURE ENGINEERING + PIE CHART (OVERALL CONTRIBUTION)
# ==============================================================================
print("\n" + "=" * 70)
print("SCENARIO 4: FEATURE ENGINEERING + PIE CHART (OVERALL SHARE)")
print("=" * 70)

all_time_totals = df[gauge_cols].sum()
top_gauge_name = all_time_totals.idxmax()
top_gauge_share = (all_time_totals.max() / all_time_totals.sum()) * 100

print(all_time_totals.to_string())
print(f"Top Contributing Gauge: {top_gauge_name} ({top_gauge_share:.1f}% of all track)")

# ==============================================================================
# SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS
# ==============================================================================
print("\n" + "=" * 70)
print("SCENARIO 5: ADVANCED ANALYSIS + MULTIPLE GRAPHS")
print("=" * 70)

df["% Broad Gauge"] = (df["Broad Gauge"] / df["Total"]) * 100
df["% Metre Gauge"] = (df["Metre Gauge"] / df["Total"]) * 100
df["% Narrow Gauge"] = (df["Narrow Gauge"] / df["Total"]) * 100

yearly_growth = np.diff(df["Total"].to_numpy())
growth_years = df["Year"].to_numpy()[1:]
max_growth_idx = int(np.argmax(yearly_growth))

print(f"Highest Yearly Growth: +{yearly_growth[max_growth_idx]:,} km in {growth_years[max_growth_idx]}")
print("\nLong-Term Gauge Change (1995-96 vs. 2019-20):")
for col in gauge_cols:
    diff_km = df[col].iloc[-1] - df[col].iloc[0]
    status = "EXPANDED" if diff_km > 0 else "DECLINED"
    print(f"  • {col:<14}: {diff_km:+8,.0f} km ({status})")

start_bg_pct = df["% Broad Gauge"].iloc[0]
end_bg_pct = df["% Broad Gauge"].iloc[-1]
print(f"\nFINAL CONCLUSION: YES. Broad Gauge rose from {start_bg_pct:.1f}% to {end_bg_pct:.1f}%,")
print("confirming a clear shift toward a single dominant gauge.")

# ==============================================================================
# DISPLAY ALL 5 CHARTS (CLOSE EACH WINDOW TO SEE THE NEXT ONE)
# ==============================================================================
print("\n[Opening 5 charts now — close each chart window (X) to view the next...]")

# Chart 1 (Scenario 2): Line Graph
plt.figure(figsize=(10, 5))
plt.plot(df["Year"], df["Total"], marker="o", color="navy", linewidth=2)
plt.title("Scenario 2: Growth of Total Railway Network Over Time (1995–2020)")
plt.xlabel("Fiscal Year")
plt.ylabel("Total Track Length (km)")
plt.xticks(range(0, len(df), 3), df["Year"][::3], rotation=45)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "scenario2_total_growth.png"))
plt.show()

# Chart 2 (Scenario 3): Grouped Bar Chart
x_idx = np.arange(len(modern_gauges))
width = 0.26
plt.figure(figsize=(12, 6))
plt.bar(x_idx - width, modern_gauges["Broad Gauge"], width, label="Broad Gauge", color="#1f77b4")
plt.bar(x_idx,         modern_gauges["Metre Gauge"], width, label="Metre Gauge", color="#ff7f0e")
plt.bar(x_idx + width, modern_gauges["Narrow Gauge"], width, label="Narrow Gauge", color="#2ca02c")
plt.title("Scenario 3: Comparison of Railway Gauges After Year 2000")
plt.xlabel("Fiscal Year")
plt.ylabel("Track Length (km)")
plt.xticks(x_idx, modern_gauges["Year"], rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "scenario3_grouped_bar.png"))
plt.show()

# Chart 3 (Scenario 4): Pie Chart
plt.figure(figsize=(7, 7))
plt.pie(
    all_time_totals,
    labels=all_time_totals.index,
    autopct="%1.1f%%",
    startangle=140,
    explode=(0.06, 0, 0),
    colors=["#1f77b4", "#ff7f0e", "#2ca02c"],
)
plt.title("Scenario 4: Historical Share of Each Railway Gauge (1995–2020)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "scenario4_contribution_pie.png"))
plt.show()

# Chart 4 (Scenario 5a): Percentage Composition Line Graph
plt.figure(figsize=(11, 5))
plt.plot(df["Year"], df["% Broad Gauge"], marker="o", label="% Broad Gauge", color="#1f77b4", linewidth=2)
plt.plot(df["Year"], df["% Metre Gauge"], marker="s", label="% Metre Gauge", color="#ff7f0e", linewidth=2)
plt.plot(df["Year"], df["% Narrow Gauge"], marker="^", label="% Narrow Gauge", color="#2ca02c", linewidth=2)
plt.title("Scenario 5a: Percentage Share Trend of Railway Gauges (1995–2020)")
plt.xlabel("Fiscal Year")
plt.ylabel("Percentage of Total Network (%)")
plt.xticks(range(0, len(df), 3), df["Year"][::3], rotation=45)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "scenario5a_percentage_line.png"))
plt.show()

# Chart 5 (Scenario 5b): Stacked Bar Chart
plt.figure(figsize=(11, 5))
plt.bar(df["Year"], df["Broad Gauge"], label="Broad Gauge", color="#1f77b4")
plt.bar(df["Year"], df["Metre Gauge"], bottom=df["Broad Gauge"], label="Metre Gauge", color="#ff7f0e")
plt.bar(df["Year"], df["Narrow Gauge"], bottom=df["Broad Gauge"] + df["Metre Gauge"], label="Narrow Gauge", color="#2ca02c")
plt.title("Scenario 5b: Stacked Composition of Total Railway Track (km)")
plt.xlabel("Fiscal Year")
plt.ylabel("Track Length (km)")
plt.xticks(range(0, len(df), 3), df["Year"][::3], rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "scenario5b_stacked_bar.png"))
plt.show()
