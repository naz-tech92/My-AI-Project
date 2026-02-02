import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("data/raw/sample_data.csv")
X = data[["feature1", "feature2"]]
y = data["target"]

# Load the trained model
with open("models/linear_model.pkl", "rb") as f:
    model = pickle.load(f)

# Make predictions
y_pred = model.predict(X)

# Calculate performance metrics
mse = mean_squared_error(y, y_pred)
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("=== Model Performance Metrics ===")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R² Score: {r2:.2f}")

# Plot actual vs predicted
plt.figure(figsize=(8,6))
plt.scatter(y, y_pred, color='blue', alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')  # perfect prediction line
plt.xlabel("Actual Target")
plt.ylabel("Predicted Target")
plt.title("Actual vs Predicted")
plt.grid(True)
plt.show()

# Optional: feature vs target plots
plt.figure(figsize=(8,6))
plt.scatter(data["feature1"], y, color='green', alpha=0.6, label='feature1')
plt.scatter(data["feature2"], y, color='orange', alpha=0.6, label='feature2')
plt.xlabel("Feature Value")
plt.ylabel("Target")
plt.title("Features vs Target")
plt.legend()
plt.grid(True)
plt.show()
