import pickle
import pandas as pd

# Load the trained model
with open("models/linear_model.pkl", "rb") as f:
    model = pickle.load(f)

print("=== Mini AI Prediction Tool ===")
print("Enter values for feature1 and feature2 to get a prediction.")
print("Type 'exit' to quit.\n")

while True:
    # Get user input
    f1 = input("Enter feature1 (0-1): ")
    if f1.lower() == 'exit':
        break
    f2 = input("Enter feature2 (0-1): ")
    if f2.lower() == 'exit':
        break

    try:
        # Convert input to float
        f1 = float(f1)
        f2 = float(f2)
    except ValueError:
        print("Invalid input! Please enter a number between 0 and 1.\n")
        continue

    # Make prediction
    new_data = pd.DataFrame({"feature1": [f1], "feature2": [f2]})
    prediction = model.predict(new_data)[0]

    print(f"Predicted target value: {prediction:.2f}\n")
