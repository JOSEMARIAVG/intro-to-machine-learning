# Step 1: Import libraries
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# Step 2: Concept recap
# - Tree depth controls model complexity
# - Shallow trees may underfit: fail to capture important patterns
# - Deep trees may overfit: capture noise, fail on new data
# - Goal: find the sweet spot for best predictive performance on validation data

# Step 3: Define a utility function to evaluate models with different max_leaf_nodes
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    """
    Train a Decision Tree with max_leaf_nodes and return MAE on validation data
    """
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return mae

# Step 4: Compare MAE for different values of max_leaf_nodes
# Assume train_X, val_X, train_y, val_y are already defined
for max_leaf_nodes in [5, 50, 500, 5000]:
    my_mae = get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y)
    print(f"Max leaf nodes: {max_leaf_nodes}  \t Mean Absolute Error: {my_mae}")

# Step 5: Interpretation
# - Smaller trees (fewer leaves) tend to underfit, giving high MAE
# - Very large trees tend to overfit, increasing MAE on validation data
# - Intermediate value (here 500 leaves) often gives best predictive performance
# - Using validation data allows us to pick a model that generalizes well

# Takeaways:
# 1. Overfitting: model matches training data too closely, poor on new data
# 2. Underfitting: model fails to capture patterns, poor even on training data
# 3. Use validation set to evaluate candidate models and choose the best one
