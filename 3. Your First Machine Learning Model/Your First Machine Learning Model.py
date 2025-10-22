# Step 1: Import Pandas and load data
import pandas as pd

melbourne_file_path = '../input/melbourne-housing-snapshot/melb_data.csv'
melbourne_data = pd.read_csv(melbourne_file_path)

# Step 2: Handle missing values
# Drop rows with missing data for simplicity
melbourne_data = melbourne_data.dropna(axis=0)

# Step 3: Select prediction target (y) and features (X)
# Prediction target (house price) selected with dot notation
y = melbourne_data.Price

# Select input features used to predict Price
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X = melbourne_data[melbourne_features]

# Step 4: Quick data check
print(X.describe())  # summary statistics
print(X.head())      # first 5 rows

# Step 5: Import and define the model
from sklearn.tree import DecisionTreeRegressor

# Create a Decision Tree model
# random_state ensures reproducible results
melbourne_model = DecisionTreeRegressor(random_state=1)

# Step 6: Fit model to data (train)
melbourne_model.fit(X, y)

# Step 7: Make predictions
# Predict house prices for the first 5 rows of training data
print("Making predictions for the following 5 houses:")
print(X.head())
print("The predictions are:")
print(melbourne_model.predict(X.head()))

# Notes:
# - Features (X) are the input variables used for prediction
# - Target (y) is what the model predicts
# - Fitting the model captures patterns from the training data
# - Predicting applies the learned patterns to new data
# - random_state ensures consistent results across runs
