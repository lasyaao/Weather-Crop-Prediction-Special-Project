"""
Simple Test Script for Weather Crop Prediction System
----------------------------------------------------
This script tests the basic functionality of the system including PyTorch models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Import our custom models
try:
    from advanced_models import PyTorchHybridCNNRNN, PyTorchBiLSTMAttention
    PYTORCH_AVAILABLE = True
    print("PyTorch is available. Deep learning models will be tested.")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch is not available. Deep learning models will be skipped.")

# Create output directories
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("=" * 50)
print("Weather Crop Prediction System - Simple Test")
print("=" * 50)

# Generate synthetic data
print("\nGenerating synthetic data...")
np.random.seed(42)
n_samples = 500

# Weather features
temperature = np.random.normal(25, 5, n_samples)
rainfall = np.random.gamma(2, 10, n_samples)
humidity = np.random.normal(60, 15, n_samples)
sunshine = np.random.normal(8, 2, n_samples)
soil_moisture = np.random.normal(40, 10, n_samples)

# Create a DataFrame with the features
X = pd.DataFrame({
    'temperature': temperature,
    'rainfall': rainfall,
    'humidity': humidity,
    'sunshine': sunshine,
    'soil_moisture': soil_moisture
})

# Generate target variable (crop yield) with some relationship to the features
y = (0.2 * temperature + 0.3 * rainfall + 0.15 * humidity + 
     0.25 * sunshine + 0.1 * soil_moisture + np.random.normal(0, 5, n_samples))

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train and evaluate models
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf', C=10)
}

# Add PyTorch models if available
if PYTORCH_AVAILABLE:
    # Reshape data for deep learning models
    X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
    X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)
    
    # Create PyTorch models
    input_shape = (X_train_scaled.shape[1], 1)  # (features, channels)
    
    # Add Hybrid CNN-RNN model
    hybrid_model = PyTorchHybridCNNRNN(input_shape=input_shape)
    models['Hybrid CNN-RNN'] = hybrid_model
    
    # Add BiLSTM with Attention model
    bilstm_model = PyTorchBiLSTMAttention(input_shape=input_shape)
    models['BiLSTM-Attention'] = bilstm_model

results = {}

for name, model in models.items():
    print(f"\nTraining {name} model...")
    
    # Handle different model types
    if name in ['Hybrid CNN-RNN', 'BiLSTM-Attention'] and PYTORCH_AVAILABLE:
        # Train PyTorch models
        model.fit(X_train_reshaped, y_train, validation_data=(X_test_reshaped, y_test), epochs=20, batch_size=32)
        
        # Make predictions
        y_pred = model.predict(X_test_reshaped)
    else:
        # Train traditional models
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'predictions': y_pred
    }
    
    print(f"{name} model trained successfully")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²: {r2:.4f}")
    
    # Plot actual vs predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title(f'Actual vs Predicted Crop Yield ({name})')
    plt.xlabel('Actual Yield')
    plt.ylabel('Predicted Yield')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'plots/{name.lower().replace(" ", "_")}_results.png')
    plt.close()

# Compare models
print("\nModel Comparison:")
print("-" * 40)
for name, metrics in results.items():
    print(f"{name}: RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

# Find best model
best_model_name = max(results.items(), key=lambda x: x[1]['r2'])[0]
print(f"\nBest model: {best_model_name}")

# Make predictions with new data
print("\nMaking predictions with new data...")
new_data = pd.DataFrame({
    'temperature': [28.5, 22.1, 30.2],
    'rainfall': [45.2, 120.5, 10.1],
    'humidity': [65.0, 80.2, 40.5],
    'sunshine': [7.5, 4.2, 9.8],
    'soil_moisture': [38.0, 60.5, 25.3]
})

new_data_scaled = scaler.transform(new_data)
best_model = models[best_model_name]

# Handle different model types for prediction
if best_model_name in ['Hybrid CNN-RNN', 'BiLSTM-Attention'] and PYTORCH_AVAILABLE:
    # Reshape for deep learning models
    new_data_reshaped = new_data_scaled.reshape(new_data_scaled.shape[0], new_data_scaled.shape[1], 1)
    predictions = best_model.predict(new_data_reshaped)
else:
    predictions = best_model.predict(new_data_scaled)

print("\nPredictions:")
for i, pred in enumerate(predictions):
    print(f"Sample {i+1}: Predicted Yield = {pred:.2f}")

print("\nTest completed successfully!")