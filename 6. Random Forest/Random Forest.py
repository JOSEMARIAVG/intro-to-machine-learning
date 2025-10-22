# Step 1: Import libraries
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Step 2: Concept recap
# - Single decision trees face the trade-off:
#   * Deep tree -> overfitting
#   * Shallow tree -> underfitting
# - Random Forest mitigates this by averaging predictions of many trees
# - Generally improves predictive accuracy and is less sensitive to hyperparameters

# Step 3: Build Random Forest model
# Assume train_X, val_X, train_y, val_y are already defined

forest_model = RandomForestRegressor(random_state=1)  # default parameters
forest_model.fit(train_X, train_y)                    # train on training data

# Step 4: Predict on validation data
melb_preds = forest_model.predict(val_X)

# Step 5: Evaluate model performance
mae_forest = mean_absolute_error(val_y, melb_preds)
print(f"Mean Absolute Error (Random Forest): {mae_forest}")

# Step 6: Interpretation
# - Random Forest usually performs better than a single decision tree
#   due to averaging multiple trees and reducing overfitting
# - Further tuning of parameters (e.g., number of trees, max depth) can improve performance
# - Advantage: works reasonably well even with default parameters
