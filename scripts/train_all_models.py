import pandas as pd
import pickle
import os
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("data/raw/sample_data.csv")
X = data.drop(columns=["target"])
y = data["target"]

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Train and save Linear Regression
lr = LinearRegression().fit(X, y)
with open("models/linear_model.pkl", "wb") as f: pickle.dump(lr, f)

# Train and save Decision Tree
dt = DecisionTreeRegressor(random_state=42).fit(X, y)
with open("models/decision_tree.pkl", "wb") as f: pickle.dump(dt, f)

# Train and save Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
with open("models/random_forest.pkl", "wb") as f: pickle.dump(rf, f)

print("All models trained and saved in 'models/' folder.")
