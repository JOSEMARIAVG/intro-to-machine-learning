# Step 1: Import Pandas
# Pandas is the primary library for data exploration and manipulation
import pandas as pd  # conventionally abbreviated as pd

# Step 2: Load data
# We'll use Melbourne housing data as an example
melbourne_file_path = '../input/melbourne-housing-snapshot/melb_data.csv'
melbourne_data = pd.read_csv(melbourne_file_path)  # load CSV into a DataFrame

# Step 3: Explore the data
# Use describe() to get a summary of numerical columns
melbourne_data.describe()

# What describe() returns for each column:
# count: number of non-missing values
# mean: average value
# std: standard deviation (spread of the data)
# min: minimum value
# 25%: 25th percentile (value below which 25% of data falls)
# 50%: median or 50th percentile
# 75%: 75th percentile
# max: maximum value

# Example columns in the dataset:
# Rooms, Price, Distance, Postcode, Bedroom2, Bathroom, Car, Landsize,
# BuildingArea, YearBuilt, Lattitude, Longtitude, Propertycount

# Notes:
# - Missing values appear when data is not collected (e.g., Bedroom2 for 1-bedroom houses)
# - This is the first step in any ML project: understanding your data
# - Further steps will handle missing data, categorical variables, and feature selection
