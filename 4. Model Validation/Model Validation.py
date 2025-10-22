# Step 1: Import required libraries
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pandas as pd

# Load Melbourne housing data
melbourne_file_path = '../input/melbourne-housing-snapshot/melb_data.csv'
melbourne_data = pd.read_csv(melbourne_file_path)
melbourne_data = melbourne_data.dropna(axis=0)

# Select features and target
y = melbourne_data.Price
melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X = melbourne_data[melbourne_features]

# Step 2: Understand model evaluation
# Mean Absolute Error (MAE) is a simple metric:
# error = actual - predicted
# MAE = average of absolute values of errors
# It tells us, on average, how far off predictions are from actual values

# Step 3: Train-test split to avoid "in-sample" overfitting
# Using the same data for training and evaluation can give misleadingly low errors
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)

# Step 4: Define and fit model using training data
melbourne_model = DecisionTreeRegressor(random_state=1)
melbourne_model.fit(train_X, train_y)

# Step 5: Make predictions on validation data
val_predictions = melbourne_model.predict(val_X)

# Step 6: Calculate Mean Absolute Error on validation set
mae = mean_absolute_error(val_y, val_predictions)
print(f"Mean Absolute Error on validation data: {mae}")

# Notes:
# - In-sample MAE (using training data) can be very low, but not reliable
# - Out-of-sample MAE (using validation data) reflects real-world accuracy
# - Large differences indicate overfitting
# - Ways to improve the model:
#   * Use different features
#   * Try deeper trees or other model types
#   * Tune hyperparameters
