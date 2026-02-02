import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import os

# Ensure folders exist
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load dataset
data = pd.read_csv("data/raw/sample_data.csv")

# Split features and target
X = data[["feature1", "feature2"]]
y = data["target"]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a simple linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
score = model.score(X_test, y_test)
print(f"Model R^2 score: {score:.2f}")

# Save the trained model
with open("models/linear_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to models/linear_model.pkl")
