import pandas as pd
import numpy as np
import os

# Ensure directories exist
os.makedirs("data/raw", exist_ok=True)

# Create a sample dataset
np.random.seed(42)
data = pd.DataFrame({
    "feature1": np.random.rand(100),
    "feature2": np.random.rand(100),
    "target": np.random.rand(100) * 10
})

# Save to CSV
data.to_csv("data/raw/sample_data.csv", index=False)
print("Sample dataset created at data/raw/sample_data.csv")
