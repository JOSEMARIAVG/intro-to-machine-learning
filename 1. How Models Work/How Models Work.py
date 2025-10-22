# Introduction to Machine Learning with Decision Trees

# Scenario: Predicting house prices
# Your cousin has made money in real estate and offers to partner with you:
# - He provides the capital
# - You provide data-driven models to predict house prices

# How your cousin predicts:
# - Uses intuition based on past house prices
# - Essentially, he identifies patterns from historical data
# Machine learning works similarly, but systematically with models

# Step 1: First Decision Tree
# - A simple decision tree divides houses into two categories
# - Each category predicts the average price of historical houses in that category
# - This is the model "fitting" or "training" phase
# - Training data: the data used to fit the model

# Step 2: Applying the model
# - Once the tree is trained, we can predict prices for new houses
# - Each new house follows the path through the tree according to its features
# - The predicted price is found at the "leaf" of the tree

# Step 3: Improving the Decision Tree
# - A simple tree may only consider one feature (e.g., number of bedrooms)
# - A "deeper" tree adds more splits, considering additional features
#   such as number of bathrooms, lot size, or location
# - Deeper trees capture more factors affecting the target variable (price)

# Summary of Decision Tree concepts:
# 1. Split data based on feature values
# 2. Assign average value to leaves
# 3. Train on historical data
# 4. Predict new instances by following the tree path
# 5. Deeper trees = more features = better pattern capture
