

"""
Web Application for Weather Crop Prediction System
-------------------------------------------------
This module provides a web interface for the Weather Crop Prediction System.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Create Flask application
app = Flask(__name__)
app.secret_key = 'weather-crop-prediction-secret-key'

# Global variables
models = {}
scaler = None
best_model_name = None
training_results = {}

# Create necessary directories
os.makedirs('static', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)
os.makedirs('static/models', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Function to generate synthetic data
def generate_synthetic_data(n_samples=500, random_state=42):
    np.random.seed(random_state)
    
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
    
    return X, y

# Function to train models
def train_models(X_train, y_train, X_test, y_test):
    global models, scaler, best_model_name, training_results
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR': SVR(kernel='rbf', C=10)
    }
    
    training_results = {}
    best_r2 = -float('inf')
    
    for name, model in models.items():
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        training_results[name] = {
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred
        }
        
        # Create plot
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.title(f'Actual vs Predicted Crop Yield ({name})')
        plt.xlabel('Actual Yield')
        plt.ylabel('Predicted Yield')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'static/plots/{name.lower().replace(" ", "_")}_results.png')
        plt.close()
        
        # Save model
        joblib.dump(model, f'static/models/{name.lower().replace(" ", "_")}_model.pkl')
        
        # Check if this is the best model
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
    
    # Save scaler
    joblib.dump(scaler, 'static/models/scaler.pkl')
    
    return training_results, best_model_name

# Function to make predictions
def predict_yield(input_data):
    global models, scaler, best_model_name
    
    if not models or not scaler or not best_model_name:
        # Load models and scaler if not already loaded
        try:
            models = {
                'Random Forest': joblib.load('static/models/random_forest_model.pkl'),
                'Gradient Boosting': joblib.load('static/models/gradient_boosting_model.pkl'),
                'SVR': joblib.load('static/models/svr_model.pkl')
            }
            scaler = joblib.load('static/models/scaler.pkl')
            
            # Determine best model based on file existence
            if os.path.exists('static/models/best_model_name.txt'):
                with open('static/models/best_model_name.txt', 'r') as f:
                    best_model_name = f.read().strip()
            else:
                best_model_name = 'Random Forest'  # Default
        except:
            return None, "Models not trained yet. Please train models first."
    
    try:
        # Convert input to DataFrame
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
        
        # Scale input data
        input_scaled = scaler.transform(input_df)
        
        # Make predictions with best model
        model = models[best_model_name]
        predictions = model.predict(input_scaled)
        
        return predictions, None
    except Exception as e:
        return None, str(e)

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['GET', 'POST'])
def train():
    global training_results, best_model_name
    
    if request.method == 'POST':
        try:
            # Get number of samples from form
            n_samples = int(request.form.get('n_samples', 500))
            
            # Generate synthetic data
            X, y = generate_synthetic_data(n_samples=n_samples)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train models
            training_results, best_model_name = train_models(X_train, y_train, X_test, y_test)
            
            # Save best model name
            with open('static/models/best_model_name.txt', 'w') as f:
                f.write(best_model_name)
            
            flash(f'Models trained successfully! Best model: {best_model_name}', 'success')
            return redirect(url_for('results'))
        
        except Exception as e:
            flash(f'Error training models: {str(e)}', 'danger')
            return redirect(url_for('train'))
    
    return render_template('train.html')

@app.route('/results')
def results():
    return render_template('results.html', 
                          results=training_results, 
                          best_model=best_model_name)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get input values from form
            input_data = {
                'temperature': float(request.form.get('temperature')),
                'rainfall': float(request.form.get('rainfall')),
                'humidity': float(request.form.get('humidity')),
                'sunshine': float(request.form.get('sunshine')),
                'soil_moisture': float(request.form.get('soil_moisture'))
            }
            
            # Make prediction
            predictions, error = predict_yield(input_data)
            
            if error:
                flash(error, 'danger')
                return redirect(url_for('predict'))
            
            # Return prediction result
            return render_template('predict.html', 
                                  prediction=predictions[0], 
                                  input_data=input_data,
                                  best_model=best_model_name)
        
        except Exception as e:
            flash(f'Error making prediction: {str(e)}', 'danger')
            return redirect(url_for('predict'))
    
    return render_template('predict.html', prediction=None)

@app.route('/batch_predict', methods=['GET', 'POST'])
def batch_predict():
    if request.method == 'POST':
        try:
            # Check if file was uploaded
            if 'file' not in request.files:
                flash('No file part', 'danger')
                return redirect(request.url)
            
            file = request.files['file']
            
            # Check if file is empty
            if file.filename == '':
                flash('No selected file', 'danger')
                return redirect(request.url)
            
            # Check file extension
            if not file.filename.endswith('.csv'):
                flash('Only CSV files are supported', 'danger')
                return redirect(request.url)
            
            # Read CSV file
            input_df = pd.read_csv(file)
            
            # Check required columns
            required_columns = ['temperature', 'rainfall', 'humidity', 'sunshine', 'soil_moisture']
            missing_columns = [col for col in required_columns if col not in input_df.columns]
            
            if missing_columns:
                flash(f'Missing required columns: {", ".join(missing_columns)}', 'danger')
                return redirect(request.url)
            
            # Make predictions
            predictions, error = predict_yield(input_df[required_columns])
            
            if error:
                flash(error, 'danger')
                return redirect(url_for('batch_predict'))
            
            # Add predictions to DataFrame
            input_df['predicted_yield'] = predictions
            
            # Save results to CSV
            result_filename = 'batch_predictions.csv'
            result_path = os.path.join('static', result_filename)
            input_df.to_csv(result_path, index=False)
            
            return render_template('batch_predict.html', 
                                  predictions=predictions, 
                                  filename=result_filename,
                                  count=len(predictions))
        
        except Exception as e:
            flash(f'Error processing file: {str(e)}', 'danger')
            return redirect(url_for('batch_predict'))
    
    return render_template('batch_predict.html')

@app.route('/about')
def about():
    return render_template('about.html')

# Run the application
if __name__ == '__main__':
    app.run(debug=True)