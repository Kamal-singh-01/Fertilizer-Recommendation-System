# train.py - Creates 3 separate ONNX models for browser (N, P, K)
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")
print(f"Dataset loaded: {df.shape[0]} rows, {df['label'].nunique()} crops")

# Features and targets
X = df[['temperature', 'humidity', 'ph', 'rainfall', 'label']]
y_N = df['N']
y_P = df['P']
y_K = df['K']

# Encode crop labels
le = LabelEncoder()
X_encoded = X.copy()
X_encoded['label'] = le.fit_transform(df['label'])

# Train 3 models (one per nutrient)
print("Training N, P, K models...")
model_N = RandomForestRegressor(n_estimators=300, random_state=42)
model_P = RandomForestRegressor(n_estimators=300, random_state=42)
model_K = RandomForestRegressor(n_estimators=300, random_state=42)

model_N.fit(X_encoded, y_N)
model_P.fit(X_encoded, y_P)
model_K.fit(X_encoded, y_K)

# Export to ONNX (separate files for browser compatibility)
initial_type = [('float_input', FloatTensorType([None, 5]))]  # 5 inputs: temp, hum, ph, rain, crop_code

# Nitrogen model
onnx_N = convert_sklearn(model_N, initial_types=initial_type, target_opset=12)
with open("n_model.onnx", "wb") as f:
    f.write(onnx_N.SerializeToString())

# Phosphorus model
onnx_P = convert_sklearn(model_P, initial_types=initial_type, target_opset=12)
with open("p_model.onnx", "wb") as f:
    f.write(onnx_P.SerializeToString())

# Potassium model
onnx_K = convert_sklearn(model_K, initial_types=initial_type, target_opset=12)
with open("k_model.onnx", "wb") as f:
    f.write(onnx_K.SerializeToString())

print("✅ Created: n_model.onnx, p_model.onnx, k_model.onnx")
print("Crops:", sorted(le.classes_))

# Evaluation Section: Split data (80% train, 20% test) and compute metrics
print("\nEvaluating model accuracy...")
X_train, X_test, y_N_train, y_N_test, y_P_train, y_P_test, y_K_train, y_K_test = train_test_split(
    X_encoded, y_N, y_P, y_K, test_size=0.2, random_state=42
)

# Retrain on train set only (for fair evaluation)
model_N.fit(X_train, y_N_train)
model_P.fit(X_train, y_P_train)
model_K.fit(X_train, y_K_train)

# Predict on test set
y_N_pred = model_N.predict(X_test)
y_P_pred = model_P.predict(X_test)
y_K_pred = model_K.predict(X_test)

# Print metrics for each nutrient
def print_metrics(y_true, y_pred, name):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n{name} Model Metrics (Test Set):")
    print(f"  R² Score: {r2:.4f} (1.0 = perfect fit)")
    print(f"  MAE: {mae:.2f} kg/ha (average error)")
    print(f"  RMSE: {rmse:.2f} kg/ha (sqrt of avg squared error)")

print_metrics(y_N_test, y_N_pred, "Nitrogen (N)")
print_metrics(y_P_test, y_P_pred, "Phosphorus (P)")
print_metrics(y_K_test, y_K_pred, "Potassium (K)")

import matplotlib.pyplot as plt

# Plot for N (repeat for P/K if wanted)
plt.figure(figsize=(6, 4))
plt.scatter(y_N_test, y_N_pred, alpha=0.6)
plt.plot([y_N_test.min(), y_N_test.max()], [y_N_test.min(), y_N_test.max()], 'r--', lw=2)
plt.xlabel('Actual N (kg/ha)')
plt.ylabel('Predicted N (kg/ha)')
plt.title('N Model: Actual vs Predicted (Test Set)')
plt.savefig('n_accuracy_plot.png')  # Saves image to folder
plt.show()  # Or run in Jupyter for interactive
print("Plot saved as 'n_accuracy_plot.png' — check your folder!")

# After metrics, add crop labels back
test_df = df.iloc[X_test.index].copy()  # Align with test indices
test_df['pred_N'] = y_N_pred
crop_accuracy = test_df.groupby('label').apply(lambda g: r2_score(g['N'], g['pred_N']))
print("\nR² by Crop (Top 5):")
print(crop_accuracy.sort_values(ascending=False).head())

print("\nEvaluation complete! Run 'python train.py' to see these details anytime.")
