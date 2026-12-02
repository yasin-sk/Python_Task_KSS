# ============================================================
# Q5: CAR DATA ANALYSIS PROJECT
# Libraries: Pandas, NumPy, Matplotlib
# Dataset: cardata.csv
#
# This program covers all 10 scenarios in the assignment.
# All generated graphs are saved in the "graphs" folder.
# ============================================================

# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ------------------------------------------------------------
# 2. FILE AND FOLDER SETUP
# ------------------------------------------------------------

# CSV file should be in the same folder as this Python program.
CSV_FILE = Path(__file__).resolve().parent / "cardata.csv"

# Create a folder to store all generated graphs.
OUTPUT_FOLDER = Path(__file__).resolve().parent / "graphs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

print("\n========== CAR DATA ANALYSIS PROJECT ==========\n")

df = pd.read_csv(CSV_FILE)

# Check whether all required columns are available.
required_columns = [
    "Car_Name",
    "Selling_Price",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Year",
    "Transmission",
    "Seller_Type",
    "Owner"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns in CSV: {missing_columns}"
    )

print("Dataset loaded successfully!")


# ============================================================
# SCENARIO 1: DATA LOADING & BASIC CLEANING
# ============================================================

print("\n========== SCENARIO 1 ==========\n")

# Display first five rows.
print("FIRST 5 ROWS:")
print(df.head())

# Display last five rows.
print("\nLAST 5 ROWS:")
print(df.tail())

# Display column names.
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Display dataset shape.
print("\nDATASET SHAPE:")
print(df.shape)

# Display data types.
print("\nDATA TYPES:")
print(df.dtypes)

# Convert numeric columns into proper numeric types.
numeric_columns = [
    "Selling_Price",
    "Present_Price",
    "Kms_Driven",
    "Year"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Check missing values in the required columns.
cleaning_columns = [
    "Selling_Price",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type"
]

print("\nMISSING VALUES BEFORE CLEANING:")
print(df[cleaning_columns].isnull().sum())

# Fill numerical missing values using the mean.
for column in [
    "Selling_Price",
    "Present_Price",
    "Kms_Driven"
]:
    mean_value = df[column].mean()

    if pd.isna(mean_value):
        raise ValueError(
            f"Cannot calculate mean for {column}; "
            "the column contains no valid numeric values."
        )

    df[column] = df[column].fillna(mean_value)

# Fill Fuel_Type missing values using the mode.
fuel_mode = df["Fuel_Type"].mode()

if not fuel_mode.empty:
    df["Fuel_Type"] = df["Fuel_Type"].fillna(
        fuel_mode.iloc[0]
    )

# Convert numeric columns again to ensure correct types.
for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

print("\nMISSING VALUES AFTER CLEANING:")
print(df[cleaning_columns].isnull().sum())

# Convert Selling_Price and Kms_Driven into NumPy arrays.
selling_price_array = df["Selling_Price"].to_numpy()
kms_array = df["Kms_Driven"].to_numpy()

# Calculate minimum, maximum and average selling price.
print("\nSELLING PRICE STATISTICS:")

print(
    "Minimum Selling Price:",
    np.min(selling_price_array)
)

print(
    "Maximum Selling Price:",
    np.max(selling_price_array)
)

print(
    "Average Selling Price:",
    np.mean(selling_price_array)
)


# ============================================================
# SCENARIO 2: SELLING PRICE TREND (LINE GRAPH)
# ============================================================

print("\n========== SCENARIO 2 ==========\n")

# Select Car_Name and Selling_Price.
first_ten_cars = df[
    ["Car_Name", "Selling_Price"]
].head(10)

print("FIRST 10 CARS:")
print(first_ten_cars)

# Convert selling price into NumPy array.
price_array = first_ten_cars[
    "Selling_Price"
].to_numpy()

# X-axis represents row indexes from 0 to 9.
x_values = np.arange(len(price_array))

# Create line graph.
plt.figure(figsize=(10, 5))

plt.plot(
    x_values,
    price_array,
    marker="o",
    linestyle="-",
    linewidth=2
)

plt.title("Selling Price Trend - First 10 Cars")
plt.xlabel("Row Index")
plt.ylabel("Selling Price")

plt.xticks(x_values)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save graph.
plt.savefig(
    OUTPUT_FOLDER / "selling_price_trend.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 3: EXPENSIVE CARS ANALYSIS (FILTERING + BAR)
# ============================================================

print("\n========== SCENARIO 3 ==========\n")

# Filter cars with Selling_Price greater than 10.
expensive_cars = df[
    df["Selling_Price"] > 10
].copy()

print("EXPENSIVE CARS:")
print(expensive_cars[
    ["Car_Name", "Selling_Price", "Fuel_Type"]
])

# Group expensive cars by Fuel_Type and count them.
expensive_fuel_counts = (
    expensive_cars.groupby("Fuel_Type")
    .size()
    .sort_values(ascending=False)
)

print("\nEXPENSIVE CARS BY FUEL TYPE:")
print(expensive_fuel_counts)

# Convert labels and counts into NumPy arrays.
fuel_labels = expensive_fuel_counts.index.to_numpy()
fuel_counts = expensive_fuel_counts.to_numpy()

# Plot bar chart.
plt.figure(figsize=(8, 5))

plt.bar(
    fuel_labels,
    fuel_counts,
    width=0.6
)

plt.title("Fuel Types Among Expensive Cars")
plt.xlabel("Fuel Type")
plt.ylabel("Number of Expensive Cars")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "expensive_cars_by_fuel.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 4: FUEL TYPE DISTRIBUTION (PIE CHART)
# ============================================================

print("\n========== SCENARIO 4 ==========\n")

# Count cars belonging to each fuel type.
fuel_distribution = df["Fuel_Type"].value_counts()

print("OVERALL FUEL TYPE DISTRIBUTION:")
print(fuel_distribution)

# Prepare labels and values.
fuel_labels = fuel_distribution.index.to_numpy()
fuel_values = fuel_distribution.to_numpy()

# Plot pie chart.
plt.figure(figsize=(8, 7))

plt.pie(
    fuel_values,
    labels=fuel_labels,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Overall Fuel Type Distribution")
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "fuel_type_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 5: PRESENT PRICE VS SELLING PRICE (SCATTER PLOT)
# ============================================================

print("\n========== SCENARIO 5 ==========\n")

# Select the required columns and remove missing values.
price_data = df[
    ["Present_Price", "Selling_Price"]
].dropna()

# Take the first 100 rows as a smaller sample.
price_sample = price_data.head(100)

# Convert both columns into NumPy arrays.
present_price_array = price_sample[
    "Present_Price"
].to_numpy()

selling_price_array = price_sample[
    "Selling_Price"
].to_numpy()

# Calculate correlation using the complete valid data.
if len(price_data) > 1:
    correlation = price_data[
        "Present_Price"
    ].corr(price_data["Selling_Price"])

    print("Correlation between Present Price and Selling Price:")
    print(correlation)

# Plot scatter graph.
plt.figure(figsize=(9, 6))

plt.scatter(
    present_price_array,
    selling_price_array,
    alpha=0.7
)

plt.title("Present Price vs Selling Price")
plt.xlabel("Present Price")
plt.ylabel("Selling Price")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "present_vs_selling_price.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 6: CAR AGE CATEGORY ANALYSIS + BAR CHART
# ============================================================

print("\n========== SCENARIO 6 ==========\n")

# Create a function to categorize cars according to their year.
def categorize_car(year):

    if pd.isna(year):
        return np.nan

    elif year >= 2015:
        return "New"

    elif year >= 2010:
        return "Medium"

    else:
        return "Old"


# Apply the function to create a new column.
df["Car Age Category"] = df["Year"].apply(
    categorize_car
)

print("CAR AGE CATEGORY:")
print(df[
    ["Car_Name", "Year", "Car Age Category"]
].head(10))

# Count the number of cars in each category.
age_counts = (
    df["Car Age Category"]
    .value_counts()
    .reindex(["New", "Medium", "Old"], fill_value=0)
)

print("\nCAR AGE CATEGORY COUNTS:")
print(age_counts)

# Convert category names and counts into NumPy arrays.
age_labels = age_counts.index.to_numpy()
age_values = age_counts.to_numpy()

# Plot bar chart.
plt.figure(figsize=(8, 5))

plt.bar(
    age_labels,
    age_values,
    width=0.6
)

plt.title("Car Distribution by Age Category")
plt.xlabel("Car Age Category")
plt.ylabel("Number of Cars")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "car_age_category.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 7: KMS DRIVEN DISTRIBUTION (HISTOGRAM)
# ============================================================

print("\n========== SCENARIO 7 ==========\n")

# Select Kms_Driven and convert it into a NumPy array.
kms_array = df["Kms_Driven"].dropna().to_numpy()

print("TOTAL VALID KMS RECORDS:", len(kms_array))

print("MINIMUM KMS DRIVEN:", np.min(kms_array))
print("MAXIMUM KMS DRIVEN:", np.max(kms_array))
print("AVERAGE KMS DRIVEN:", np.mean(kms_array))

# Plot histogram.
plt.figure(figsize=(9, 5))

plt.hist(
    kms_array,
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of Kilometers Driven")
plt.xlabel("Kilometers Driven")
plt.ylabel("Frequency")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "kms_driven_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 8: TRANSMISSION-WISE SELLING PRICE COMPARISON
# ============================================================

print("\n========== SCENARIO 8 ==========\n")

# Group data by Transmission and calculate average selling price.
transmission_average = (
    df.groupby("Transmission")["Selling_Price"]
    .mean()
    .sort_values(ascending=False)
)

print("AVERAGE SELLING PRICE BY TRANSMISSION:")
print(transmission_average)

# Convert transmission labels and averages into NumPy arrays.
transmission_labels = transmission_average.index.to_numpy()
average_prices = transmission_average.to_numpy()

# Identify transmission type with the highest average price.
if not transmission_average.empty:
    print(
        "\nHighest average selling price:",
        transmission_average.idxmax()
    )

# Plot bar chart.
plt.figure(figsize=(8, 5))

plt.bar(
    transmission_labels,
    average_prices,
    width=0.6
)

plt.title("Average Selling Price by Transmission")
plt.xlabel("Transmission")
plt.ylabel("Average Selling Price")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "transmission_price_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 9: SELLER TYPE ANALYSIS
# ============================================================

print("\n========== SCENARIO 9 ==========\n")

# Count cars according to Seller_Type.
seller_counts = df["Seller_Type"].value_counts()

print("SELLER TYPE DISTRIBUTION:")
print(seller_counts)

# Convert results into NumPy arrays.
seller_labels = seller_counts.index.to_numpy()
seller_values = seller_counts.to_numpy()

# Identify the most common seller type.
if not seller_counts.empty:
    print(
        "\nMost common seller type:",
        seller_counts.idxmax()
    )

# Plot bar chart.
plt.figure(figsize=(8, 5))

plt.bar(
    seller_labels,
    seller_values,
    width=0.6
)

plt.title("Seller Type Distribution")
plt.xlabel("Seller Type")
plt.ylabel("Number of Cars")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "seller_type_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# SCENARIO 10: ADVANCED ANALYSIS + MULTIPLE GRAPHS
# ============================================================

print("\n========== SCENARIO 10 ==========\n")


# ------------------------------------------------------------
# PART 1: FEATURE CREATION
# ------------------------------------------------------------

# Price Difference represents the difference between
# Present Price and Selling Price.
df["Price Difference"] = (
    df["Present_Price"] - df["Selling_Price"]
)

print("PRICE DIFFERENCE:")
print(
    df[
        ["Car_Name", "Present_Price",
         "Selling_Price", "Price Difference"]
    ].head(10)
)


# ------------------------------------------------------------
# PART 2: NUMPY USAGE
# ------------------------------------------------------------

# Convert Selling_Price into a NumPy array.
selling_price_array = df[
    "Selling_Price"
].dropna().to_numpy()

# Calculate price changes between consecutive rows.
price_changes = np.diff(selling_price_array)

print("\nPRICE CHANGES BETWEEN CONSECUTIVE ROWS:")
print(price_changes)

# Convert Price Difference into a NumPy array.
depreciation_array = df[
    "Price Difference"
].dropna().to_numpy()

# Calculate depreciation statistics.
print("\nDEPRECIATION STATISTICS:")

print(
    "Average Depreciation:",
    np.mean(depreciation_array)
)

print(
    "Maximum Depreciation:",
    np.max(depreciation_array)
)

print(
    "Minimum Depreciation:",
    np.min(depreciation_array)
)


# ------------------------------------------------------------
# PART 3: VISUALIZATIONS
# ------------------------------------------------------------

# GRAPH 1: SELLING PRICE LINE GRAPH

plt.figure(figsize=(11, 5))

plt.plot(
    np.arange(len(selling_price_array)),
    selling_price_array,
    linewidth=1.5
)

plt.title("Selling Price Trend of All Cars")
plt.xlabel("Car Record Index")
plt.ylabel("Selling Price")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "all_cars_selling_price_trend.png",
    dpi=300
)

plt.show()


# GRAPH 2: AVERAGE SELLING PRICE BY FUEL TYPE

fuel_average = (
    df.groupby("Fuel_Type")["Selling_Price"]
    .mean()
    .sort_values(ascending=False)
)

fuel_average_labels = fuel_average.index.to_numpy()
fuel_average_values = fuel_average.to_numpy()

plt.figure(figsize=(8, 5))

plt.bar(
    fuel_average_labels,
    fuel_average_values,
    width=0.6
)

plt.title("Average Selling Price by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Average Selling Price")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "average_selling_price_by_fuel.png",
    dpi=300
)

plt.show()


# GRAPH 3: SELLING PRICE HISTOGRAM

plt.figure(figsize=(9, 5))

plt.hist(
    selling_price_array,
    bins=20,
    edgecolor="black"
)

plt.title("Selling Price Distribution")
plt.xlabel("Selling Price")
plt.ylabel("Frequency")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "selling_price_histogram.png",
    dpi=300
)

plt.show()


# ------------------------------------------------------------
# PART 4: DATA-BASED INSIGHTS
# ------------------------------------------------------------

print("\n========== SCENARIO 10 INSIGHTS ==========\n")

# 1. Fuel type with the highest average selling price.
if not fuel_average.empty:

    highest_fuel = fuel_average.idxmax()
    highest_fuel_price = fuel_average.max()

    print("1. Fuel Type with Highest Average Selling Price:")
    print(highest_fuel)
    print("Average Price:", highest_fuel_price)


# 2. Transmission type with the highest average selling price.
if not transmission_average.empty:

    highest_transmission = transmission_average.idxmax()

    print("\n2. Transmission with Higher Average Selling Price:")
    print(highest_transmission)

    print(
        "Average Price:",
        transmission_average.max()
    )


# 3. Identify whether cars are concentrated in lower
# or higher selling price ranges using the median.
median_price = np.median(selling_price_array)
mean_price = np.mean(selling_price_array)

print("\n3. Selling Price Distribution:")

if mean_price > median_price:
    print(
        "Selling prices are positively skewed; "
        "higher-priced cars pull the mean above the median."
    )
elif mean_price < median_price:
    print(
        "Selling prices are negatively skewed; "
        "the mean is below the median."
    )
else:
    print(
        "Mean and median selling prices are approximately equal."
    )

print("Mean Selling Price:", mean_price)
print("Median Selling Price:", median_price)


# 4. Check whether older cars tend to have lower selling prices.
valid_age_data = df[
    ["Year", "Selling_Price"]
].dropna()

if len(valid_age_data) > 1:

    age_price_correlation = valid_age_data[
        "Year"
    ].corr(valid_age_data["Selling_Price"])

    print("\n4. Relationship Between Year and Selling Price:")
    print("Correlation:", age_price_correlation)

    if age_price_correlation > 0:
        print(
            "Newer cars tend to have higher selling prices."
        )
    elif age_price_correlation < 0:
        print(
            "Newer cars tend to have lower selling prices "
            "in this dataset."
        )
    else:
        print(
            "There is no clear linear relationship."
        )


# ------------------------------------------------------------
# FINAL PROJECT SUMMARY
# ------------------------------------------------------------

print("\n========== PROJECT COMPLETED ==========\n")

print("Total number of cars:", len(df))

print("Graphs saved in:", OUTPUT_FOLDER)

print("\nGenerated graph files:")

for graph_file in sorted(OUTPUT_FOLDER.glob("*.png")):
    print("-", graph_file.name)

print("\nAll 10 scenarios executed successfully!")
