import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pickle
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import os

# Pre-train multiple models and save them if not already
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)
dataset_path = "data/raw/sample_data.csv"
data = pd.read_csv(dataset_path)
X = data.drop(columns=["target"])
y = data["target"]

# Dictionary to store models
model_dict = {}

# Linear Regression
lr_path = os.path.join(model_dir, "linear_model.pkl")
if not os.path.exists(lr_path):
    lr_model = LinearRegression().fit(X, y)
    with open(lr_path, "wb") as f: pickle.dump(lr_model, f)
model_dict["Linear Regression"] = lr_path

# Decision Tree
dt_path = os.path.join(model_dir, "decision_tree.pkl")
if not os.path.exists(dt_path):
    dt_model = DecisionTreeRegressor(random_state=42).fit(X, y)
    with open(dt_path, "wb") as f: pickle.dump(dt_model, f)
model_dict["Decision Tree"] = dt_path

# Random Forest
rf_path = os.path.join(model_dir, "random_forest.pkl")
if not os.path.exists(rf_path):
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
    with open(rf_path, "wb") as f: pickle.dump(rf_model, f)
model_dict["Random Forest"] = rf_path

# GUI Functions
def upload_and_predict():
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not file_path: return
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        messagebox.showerror("Error", f"Could not read file:\n{e}")
        return
    
    features = list(df.columns)
    if model_features:
        # Ensure required features exist in CSV
        for f in model_features:
            if f not in df.columns:
                messagebox.showerror("Error", f"CSV must contain columns: {', '.join(model_features)}")
                return
    
    # Load selected model
    model_name = model_selector.get()
    with open(model_dict[model_name], "rb") as f:
        model = pickle.load(f)
    
    # Predict
    X_input = df[model_features]
    df["predicted_target"] = model.predict(X_input)
    
    # Show first 5 predictions
    messagebox.showinfo("Predictions", f"Predictions added!\nFirst 5 rows:\n{df.head()[model_features + ['predicted_target']]}")
    
    # Plot
    ax.clear()
    if "target" in df.columns:
        ax.scatter(df["target"], df["predicted_target"], color='blue', alpha=0.6, label='Predicted vs Actual')
        ax.plot([df["target"].min(), df["target"].max()],
                [df["target"].min(), df["target"].max()],
                'r--', label='Perfect Prediction')
        ax.set_xlabel("Actual Target")
        ax.set_ylabel("Predicted Target")
        ax.set_title(f"{model_name}: Predicted vs Actual")
    else:
        ax.plot(df["predicted_target"], 'bo-', label='Predictions')
        ax.set_xlabel("Row Index")
        ax.set_ylabel("Predicted Target")
        ax.set_title(f"{model_name}: Predictions")
    ax.legend()
    ax.grid(True)
    canvas.draw()
    
    # Save predictions
    save_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
    if save_path:
        df.to_csv(save_path, index=False)
        messagebox.showinfo("Saved", f"Predictions saved to {save_path}")

# Load model features from training data
model_features = list(X.columns)

# GUI
root = tk.Tk()
root.title("Advanced AI Predictor")
root.geometry("750x550")

# Model selector dropdown
tk.Label(root, text="Select Model:").pack(pady=5)
model_selector = ttk.Combobox(root, values=list(model_dict.keys()))
model_selector.current(0)
model_selector.pack(pady=5)

# Upload & predict button
tk.Button(root, text="Upload CSV and Predict", command=upload_and_predict, width=30, bg="lightgreen").pack(pady=20)

# Matplotlib figure
fig = Figure(figsize=(6,3.5), dpi=100)
ax = fig.add_subplot(111)
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=10)

root.mainloop()
