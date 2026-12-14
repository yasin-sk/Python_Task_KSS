# =====================================================================
#
#   ___ _  _  ___  _   _ ___ ___   ___ ___ _    ___ ___
#  | __| || |/ _ \| | | / __| __| / __| __| |  | __/ __|
#  | _|| __ | (_) | |_| \__ \ _|  \__ \ _|| |__| _|\__ \
#  |_| |_||_|\___/ \___/|___/___| |___/___|____|___|___/
#
#   ======================  HOUSE SALES ANALYSIS  ========================
#
#   PROJECT NAME : King County House Sales - Who Pays a Million?
#   DATASET      : kc_house_data.csv (21,613 house sales in King County,
#                  Washington, sold between May 2014 and May 2015)
#   TOOLS USED   : Pandas (data), NumPy (maths), Matplotlib (graphs)
#   STORY: Houses sell for very different prices. In this project we
#          clean the sales data, look at the expensive houses, compare
#          price groups and find out how prices are spread out.
#
#   HOW TO RUN : keep main.py and kc_house_data.csv in the same folder, then
#                python main.py
#   NOTE       : All graphs are saved automatically inside a folder called
#                "graphs" (created for you if it does not exist)
# =====================================================================


# =====================================================================
# IMPORTS  (everything the project needs, with the reason for each)
# =====================================================================
import os                          # to find file paths and create the "graphs" folder
import pandas as pd                # to load the CSV and work with tables (DataFrame)
import numpy as np                 # for maths: np.diff, np.select, np.array
import matplotlib.pyplot as plt    # to draw and save the graphs
from matplotlib.ticker import FuncFormatter   # to show axis numbers with thousand separators

comma_fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")   # 550000 -> 550,000


# =====================================================================
# SETTINGS  (change them here only, nowhere else)
# =====================================================================
# BASE_DIR is the folder where main.py lives, so the project works
# no matter which folder you run the command from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_FILE = os.path.join(BASE_DIR, "kc_house_data.csv")     # the dataset
GRAPH_FOLDER = os.path.join(BASE_DIR, "graphs")            # where all graphs are saved

TOP_N_BEDROOMS = 5          # how many bedroom categories the pie chart and filtered bar chart show
MIN_HOUSES_PER_GROUP = 20   # groups with fewer houses are too small to compare fairly
LUXURY_PRICE = 1_000_000    # the "expensive houses" threshold from the task

# Create the graphs folder. exist_ok=True means "no error if it already exists"
os.makedirs(GRAPH_FOLDER, exist_ok=True)


# =====================================================================
# SCENARIO 1 : Data Loading & Basic Cleaning
# =====================================================================
"""You are given the kc_house_data.csv dataset containing house sales.
Tasks:
1. Load the dataset using Pandas.
2. Display the first 5 rows and the column names.
3. Check for missing values in bedrooms, bathrooms, sqft_living and price.
4. Fill missing values: bedrooms -> mode, bathrooms -> mean, sqft_living -> mean, price -> mean.
5. Convert these columns to numeric if required."""

print("\n" + "=" * 60)
print("SCENARIO 1 : Data Loading & Basic Cleaning")
print("=" * 60)

# 1. Load the dataset
df = pd.read_csv(CSV_FILE)

# 2. Display first 5 rows and the column names
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(list(df.columns))
print("\nShape (rows, columns):", df.shape)

# 3. Check for missing values in the four key columns
key_cols = ["bedrooms", "bathrooms", "sqft_living", "price"]
print("\nMissing values before cleaning:")
print(df[key_cols].isnull().sum())

# 4. Fill missing values (these rules run even if nothing is missing,
#    so the project still works on a dataset that has gaps)
df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].mode()[0])   # mode = most common value
df["bathrooms"] = df["bathrooms"].fillna(df["bathrooms"].mean())   # mean = average value
df["sqft_living"] = df["sqft_living"].fillna(df["sqft_living"].mean())
df["price"] = df["price"].fillna(df["price"].mean())

# 5. Convert to numeric. errors="coerce" turns any text that is not a number into NaN
for col in key_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nMissing values after cleaning:")
print(df[key_cols].isnull().sum())
print("\nData types of the key columns:")
print(df[key_cols].dtypes)

# Dates are stored as text such as 20141013T000000; convert them for the monthly trend
df["sale_date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
print("\nSales period:", df["sale_date"].min().date(), "to", df["sale_date"].max().date())


# =====================================================================
# SCENARIO 2 : Line Graph + Save (first 10 houses)
# =====================================================================
"""Analyse how house prices change across a small sample.
Tasks:
1. Select id and price.
2. Take the first 10 rows only.
3. Convert price into a NumPy array.
4. Plot a line graph: X-axis -> index (0-9), Y-axis -> price.
5. Add a title and axis labels.
6. Save the graph as house_prices_line.png."""

print("\n" + "=" * 60)
print("SCENARIO 2 : First 10 Houses - Price Line Graph")
print("=" * 60)

# 1 & 2. Select id and price, keep the first 10 rows
sample = df[["id", "price"]].head(10)
print(sample)

# 3. Convert price into a NumPy array
sample_prices = sample["price"].to_numpy()

# 4. X-axis = position 0 to 9, Y-axis = price
x_positions = np.arange(len(sample_prices))

# 5 & 6. Plot, label and save
plt.figure(figsize=(10, 5))
plt.plot(x_positions, sample_prices, marker="o", color="darkblue")
plt.title("Prices of the First 10 Houses")
plt.xlabel("House index (0 to 9)")
plt.ylabel("Price (USD)")
plt.gca().yaxis.set_major_formatter(comma_fmt)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "house_prices_line.png"), dpi=150)
plt.show()
plt.close()


# =====================================================================
# SCENARIO 3 : Filtering + Bar Chart + Save (expensive houses)
# =====================================================================
"""Analyse the expensive houses.
Tasks:
1. Filter houses where price > 1,000,000.
2. Count the number of houses per bedrooms.
3. Select the top bedroom categories.
4. Convert the results to NumPy arrays.
5. Plot a bar chart: X-axis -> Bedrooms, Y-axis -> Count.
6. Rotate labels if needed.
7. Save as expensive_houses_bar.png."""

print("\n" + "=" * 60)
print("SCENARIO 3 : Expensive Houses by Bedrooms (Bar Chart)")
print("=" * 60)

# 1. Filter: price strictly greater than 1,000,000
expensive = df[df["price"] > LUXURY_PRICE]
print(f"Houses priced above {LUXURY_PRICE:,}: {len(expensive):,} out of {len(df):,}")

# 2. Count houses per bedroom count
expensive_counts = expensive.groupby("bedrooms").size()

# 3. Select the top bedroom categories (most houses first)
top_expensive = expensive_counts.sort_values(ascending=False).head(TOP_N_BEDROOMS)
print("\nTop bedroom categories among expensive houses:")
print(top_expensive)

# 4. Convert to NumPy arrays
bed_labels = top_expensive.index.to_numpy().astype(str)   # text labels for the axis
bed_counts = top_expensive.to_numpy()

# 5 & 6. Bar chart; labels are short, so no rotation is needed
plt.figure(figsize=(9, 5))
plt.bar(bed_labels, bed_counts, color="steelblue")
plt.title(f"Expensive Houses (Price > {LUXURY_PRICE:,}) by Bedrooms")
plt.xlabel("Bedrooms")
plt.ylabel("Number of houses")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "expensive_houses_bar.png"), dpi=150)
plt.show()
plt.close()


# =====================================================================
# SCENARIO 4 : Pie Chart (Bedroom Distribution) + Save
# =====================================================================
"""See how the houses are spread across bedroom categories.
Tasks:
1. Count the number of houses by bedrooms.
2. Select the top 5 bedroom categories.
3. Prepare labels and values.
4. Plot a pie chart with percentage labels.
5. Save as bedroom_distribution.png."""

print("\n" + "=" * 60)
print("SCENARIO 4 : Bedroom Distribution (Pie Chart)")
print("=" * 60)

# 1 & 2. Count houses per bedroom count, keep the top 5
bedroom_counts = df["bedrooms"].value_counts()
top5_bedrooms = bedroom_counts.head(TOP_N_BEDROOMS)
print(top5_bedrooms)

# 3. Labels and values
pie_labels = [f"{int(b)} bedrooms" for b in top5_bedrooms.index]
pie_values = top5_bedrooms.to_numpy()

# 4 & 5. Pie chart. The percentages are shares of these top 5 groups only.
plt.figure(figsize=(8, 8))
plt.pie(pie_values, labels=pie_labels, autopct="%1.1f%%", startangle=90)
plt.title("Bedroom Distribution (Top 5 Categories)")
plt.axis("equal")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "bedroom_distribution.png"), dpi=150)
plt.show()
plt.close()


# =====================================================================
# SCENARIO 5 : Advanced Analysis + Multiple Graphs
# =====================================================================
"""Deeper insights from the house data.
Part 1 - Feature creation: Price Category
  price >= 1,000,000 -> "Luxury"; 500,000 to 999,999 -> "Mid Range"; < 500,000 -> "Affordable".
Part 2 - NumPy usage: convert price to a NumPy array and use np.diff().
Part 3 - Visualisations: line graph of the price trend, stacked bar chart of
  Price Category per bedrooms, and a histogram of price.
Part 4 - Save all graphs: price_trend.png, price_category_stacked.png, price_histogram.png.
Part 5 - Insights: most expensive bedroom group, most common price category,
  and the shape of the price distribution."""

print("\n" + "=" * 60)
print("SCENARIO 5 : Advanced Analysis + Multiple Graphs")
print("=" * 60)

# ---- Part 1. Feature creation: Price Category ----
# np.select checks the conditions in order and picks the matching label.
df["price_category"] = np.select(
    [df["price"] >= LUXURY_PRICE,
     (df["price"] >= 500_000) & (df["price"] < LUXURY_PRICE)],
    ["Luxury", "Mid Range"],
    default="Affordable",
)
print("Price Category counts:")
print(df["price_category"].value_counts())

# ---- Part 2. NumPy usage ----
# Convert the whole price column to a NumPy array
price_array = df["price"].to_numpy()
print(f"\nPrice array: {price_array.size:,} values, mean {price_array.mean():,.0f}, "
      f"median {np.median(price_array):,.0f}")

# Monthly average price: the trend over the sales period.
# (Houses in the file are not in date order, so the monthly view gives a clear trend.)
monthly = (df.set_index("sale_date")["price"]
             .resample("MS").mean())             # "MS" = month start
month_labels = monthly.index.strftime("%b %Y")
monthly_array = monthly.to_numpy()

# np.diff: change in average price from one month to the next
price_changes = np.diff(monthly_array)
print("\nMonthly average price (USD):")
print(monthly.round(0).to_string())
print(f"\nNumber of month-to-month changes: {price_changes.size}")
print(f"Largest rise: +{price_changes.max():,.0f} | Largest fall: {price_changes.min():,.0f}")
print(f"Months with a rise: {(price_changes > 0).sum()} of {price_changes.size}")

# ---- Part 3a. Line graph: price trend over the sales period ----
plt.figure(figsize=(11, 5))
plt.plot(monthly.index, monthly_array, marker="o", color="darkblue")
plt.title("Average House Price per Month (Price Trend)")
plt.xlabel("Sale month")
plt.ylabel("Average price (USD)")
plt.gca().yaxis.set_major_formatter(comma_fmt)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "price_trend.png"), dpi=150)
plt.show()
plt.close()

# ---- Part 3b. Stacked bar chart: Price Category count per bedrooms ----
# Only bedroom groups with enough houses are shown, so tiny groups do not distort the picture.
cat_by_bed = pd.crosstab(df["bedrooms"], df["price_category"])
cat_by_bed = cat_by_bed[cat_by_bed.sum(axis=1) >= MIN_HOUSES_PER_GROUP]
cat_by_bed = cat_by_bed[["Affordable", "Mid Range", "Luxury"]]

plt.figure(figsize=(10, 6))
bottom = np.zeros(len(cat_by_bed))            # where the next layer starts
bed_x = cat_by_bed.index.to_numpy().astype(str)
for category, color in zip(["Affordable", "Mid Range", "Luxury"], ["tab:gray", "tab:cyan", "gold"]):
    values = cat_by_bed[category].to_numpy()
    plt.bar(bed_x, values, bottom=bottom, label=category, color=color)
    bottom = bottom + values                   # the next layer sits on top of this one
plt.title("Price Category Count by Number of Bedrooms (Stacked)")
plt.xlabel("Bedrooms")
plt.ylabel("Number of houses")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "price_category_stacked.png"), dpi=150)
plt.show()
plt.close()

# ---- Part 3c. Histogram: distribution of price ----
# A few very expensive houses stretch the axis, so the plot is cut at the 99th percentile.
# The cut-off is shown in the title, and the houses above it are counted.
cut_off = np.percentile(price_array, 99)
above_cut = (price_array > cut_off).sum()
plt.figure(figsize=(10, 5))
plt.hist(price_array[price_array <= cut_off], bins=60, color="steelblue", edgecolor="white")
plt.axvline(np.mean(price_array), color="red", linestyle="--", label=f"Mean = {np.mean(price_array):,.0f}")
plt.axvline(np.median(price_array), color="gold", linestyle="-.", label=f"Median = {np.median(price_array):,.0f}")
plt.title(f"Distribution of House Prices (up to 99th percentile = {cut_off:,.0f})")
plt.xlabel("Price (USD)")
plt.gca().xaxis.set_major_formatter(comma_fmt)
plt.ylabel("Number of houses")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_FOLDER, "price_histogram.png"), dpi=150)
plt.show()
plt.close()
print(f"\nHouses above the histogram cut-off ({cut_off:,.0f}): {above_cut:,} (not shown in the histogram)")

# ---- Part 5. Insights ----
print("\n" + "-" * 60)
print("INSIGHTS")
print("-" * 60)

# Q1. Which bedroom category has the most expensive houses?
bed_summary = df.groupby("bedrooms")["price"].agg(["count", "mean"])
bed_summary = bed_summary[bed_summary["count"] >= MIN_HOUSES_PER_GROUP]
most_by_mean = bed_summary["mean"].idxmax()
luxury_by_bed = df[df["price_category"] == "Luxury"].groupby("bedrooms").size()
most_luxury = luxury_by_bed.idxmax()
print("\nQ1. Which bedroom category has the most expensive houses?")
print("Average price by bedroom group (groups with 20+ houses):")
print(bed_summary.round(0).to_string())
print(f"Highest average price: {most_by_mean} bedrooms ({bed_summary.loc[most_by_mean, 'mean']:,.0f} USD)")
print(f"Most Luxury houses: {most_luxury} bedrooms ({luxury_by_bed.max():,} houses)")

# Q2. Which price category is most common?
common = df["price_category"].value_counts()
print("\nQ2. Which price category is most common?")
print(f"{common.index[0]}: {common.iloc[0]:,} houses ({common.iloc[0] / len(df) * 100:.1f}%)")

# Q3. Distribution pattern of house prices
skew = pd.Series(price_array).skew()
mean_p, median_p = np.mean(price_array), np.median(price_array)
print("\nQ3. What is the distribution pattern of house prices?")
print(f"Mean {mean_p:,.0f} vs median {median_p:,.0f}; skewness {skew:.2f}")
if skew > 1:
    print("Shape: strongly RIGHT-SKEWED. Most houses are cheap, with a long tail of very expensive ones.")
elif skew > 0.5:
    print("Shape: RIGHT-SKEWED (moderately).")
elif skew < -0.5:
    print("Shape: LEFT-SKEWED.")
else:
    print("Shape: roughly symmetric (close to normal).")
print(f"Share of houses below 500,000: {(df['price'] < 500_000).mean() * 100:.1f}%")


# =====================================================================
#   END OF PROJECT - HOUSE SALES ANALYSIS
#   All 5 scenarios done. Check the "graphs" folder for the saved images.
# =====================================================================
