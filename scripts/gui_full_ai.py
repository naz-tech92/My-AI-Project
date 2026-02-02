import sys
import os

# Helper to get path for PyInstaller bundled files
def resource_path(relative_path):
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pickle
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

# ---------------------------
# Setup Models
# ---------------------------
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

# Load sample training data
dataset_path = "data/raw/sample_data.csv"
data = pd.read_csv(dataset_path)
X = data.drop(columns=["target"])
y = data["target"]
model_features = list(X.columns)

# Dictionary to store model file paths
model_dict = {}

# Function to train and save a model if not exists
def train_model(model_name, model_obj, path):
    if not os.path.exists(path):
        model_obj.fit(X, y)
        with open(path, "wb") as f:
            pickle.dump(model_obj, f)
    model_dict[model_name] = path

# Train models
train_model("Linear Regression", LinearRegression(), os.path.join(model_dir, "linear_model.pkl"))
train_model("Decision Tree", DecisionTreeRegressor(random_state=42), os.path.join(model_dir, "decision_tree.pkl"))
train_model("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42), os.path.join(model_dir, "random_forest.pkl"))

# ---------------------------
# GUI Functions
# ---------------------------
def predict_manual():
    # Get slider values
    f_values = [slider.get() for slider in sliders]
    input_df = pd.DataFrame([f_values], columns=model_features)
    
    model_name = model_selector.get()
    with open(model_dict[model_name], "rb") as f:
        model = pickle.load(f)
    
    prediction = model.predict(input_df)[0]
    messagebox.showinfo("Prediction", f"Predicted target value: {prediction:.2f}")
    
    # Update plot
    update_plot(df=None, new_point=(f_values, prediction), model=model)

def upload_and_predict():
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not file_path: return
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        messagebox.showerror("Error", f"Could not read file:\n{e}")
        return
    
    # Check required features
    for f in model_features:
        if f not in df.columns:
            messagebox.showerror("Error", f"CSV must contain columns: {', '.join(model_features)}")
            return
    
    # Load model
    model_name = model_selector.get()
    with open(model_dict[model_name], "rb") as f:
        model = pickle.load(f)
    
    # Predict
    df["predicted_target"] = model.predict(df[model_features])
    
    # Show performance metrics if target exists
    if "target" in df.columns:
        mse = mean_squared_error(df["target"], df["predicted_target"])
        mae = mean_absolute_error(df["target"], df["predicted_target"])
        r2 = r2_score(df["target"], df["predicted_target"])
        messagebox.showinfo("Metrics", f"MSE: {mse:.2f}, MAE: {mae:.2f}, R²: {r2:.2f}")
    
    # Update plot
    update_plot(df=df, new_point=None, model=model)
    
    # Save predictions
    save_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
    if save_path:
        df.to_csv(save_path, index=False)
        messagebox.showinfo("Saved", f"Predictions saved to {save_path}")

def update_plot(df=None, new_point=None, model=None):
    ax.clear()
    if df is not None and "target" in df.columns:
        ax.scatter(df["target"], df["predicted_target"], color='blue', alpha=0.6, label='Predicted vs Actual')
        ax.plot([df["target"].min(), df["target"].max()],
                [df["target"].min(), df["target"].max()],
                'r--', label='Perfect Prediction')
    elif new_point:
        f_values, pred = new_point
        # plot new point only
        ax.scatter(pred, pred, color='red', s=100, label='Manual Prediction')
    
    ax.set_xlabel("Actual Target")
    ax.set_ylabel("Predicted Target")
    ax.set_title("Predictions Visualization")
    ax.legend()
    ax.grid(True)
    canvas.draw()

# ---------------------------
# GUI Layout
# ---------------------------
root = tk.Tk()
root.title("Professional Mini AI Tool")
root.geometry("800x600")

# Model selector
tk.Label(root, text="Select Model:").pack(pady=5)
model_selector = ttk.Combobox(root, values=list(model_dict.keys()))
model_selector.current(0)
model_selector.pack(pady=5)

# Sliders for manual input
slider_frame = tk.Frame(root)
slider_frame.pack(pady=10)
sliders = []
for f in model_features:
    tk.Label(slider_frame, text=f"{f} (0-1)").pack()
    slider = tk.Scale(slider_frame, from_=0, to=1, resolution=0.01, orient=tk.HORIZONTAL, length=300)
    slider.pack(pady=2)
    sliders.append(slider)

# Buttons
btn_frame = tk.Frame(root)
btn_frame.pack(pady=15)
tk.Button(btn_frame, text="Predict Manual Input", command=predict_manual, width=25, bg="lightblue").pack(side=tk.LEFT, padx=10)
tk.Button(btn_frame, text="Upload CSV & Predict", command=upload_and_predict, width=25, bg="lightgreen").pack(side=tk.LEFT, padx=10)

# Matplotlib figure
fig = Figure(figsize=(7,4), dpi=100)
ax = fig.add_subplot(111)
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=10)

root.mainloop()
