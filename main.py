"""
Weather Crop Prediction System
------------------------------
This system predicts crop yields based on weather data using machine learning techniques.
Inspired by research papers in the field of agricultural prediction systems.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
import joblib

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

class WeatherCropPredictionSystem:
    """Main class for the Weather Crop Prediction System"""
    
    def __init__(self, model_type='ensemble'):
        """
        Initialize the prediction system
        
        Parameters:
        -----------
        model_type : str
            Type of model to use ('rf' for Random Forest, 'gb' for Gradient Boosting,
            'svm' for Support Vector Machine, 'ensemble' for ensemble of models)
        """
        self.model_type = model_type
        self.models = {}
        self.scaler = StandardScaler()
        self.setup_models()
        
    def setup_models(self):
        """Setup the machine learning models"""
        if self.model_type == 'rf' or self.model_type == 'ensemble':
            self.models['rf'] = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                random_state=RANDOM_STATE
            )
            
        if self.model_type == 'gb' or self.model_type == 'ensemble':
            self.models['gb'] = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=RANDOM_STATE
            )
            
        if self.model_type == 'svm' or self.model_type == 'ensemble':
            self.models['svm'] = SVR(
                kernel='rbf',
                C=100,
                gamma=0.1,
                epsilon=0.1
            )
    
    def preprocess_data(self, X):
        """
        Preprocess the input features
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features
            
        Returns:
        --------
        numpy.ndarray
            Preprocessed features
        """
        return self.scaler.transform(X)
    
    def train(self, X, y):
        """
        Train the model(s)
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features
        y : pandas.Series
            Target values
        """
        # Fit the scaler
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        
        # Train each model
        for name, model in self.models.items():
            print(f"Training {name} model...")
            model.fit(X_scaled, y)
            
        print("Training complete!")
    
    def predict(self, X):
        """
        Make predictions using the trained model(s)
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features
            
        Returns:
        --------
        numpy.ndarray
            Predicted values
        """
        X_scaled = self.preprocess_data(X)
        
        if self.model_type == 'ensemble':
            # Average predictions from all models
            predictions = np.zeros(len(X))
            for name, model in self.models.items():
                predictions += model.predict(X_scaled)
            return predictions / len(self.models)
        else:
            # Use the single selected model
            model = list(self.models.values())[0]
            return model.predict(X_scaled)
    
    def evaluate(self, X, y_true):
        """
        Evaluate the model performance
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features
        y_true : pandas.Series
            True target values
            
        Returns:
        --------
        dict
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X)
        
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred)
        }
        
        return metrics
    
    def save_model(self, path='model'):
        """
        Save the trained model(s) to disk
        
        Parameters:
        -----------
        path : str
            Directory path to save the model(s)
        """
        os.makedirs(path, exist_ok=True)
        
        # Save the scaler
        joblib.dump(self.scaler, os.path.join(path, 'scaler.pkl'))
        
        # Save each model
        for name, model in self.models.items():
            joblib.dump(model, os.path.join(path, f'{name}_model.pkl'))
            
        print(f"Models saved to {path}")
    
    def load_model(self, path='model'):
        """
        Load trained model(s) from disk
        
        Parameters:
        -----------
        path : str
            Directory path to load the model(s) from
        """
        # Load the scaler
        self.scaler = joblib.load(os.path.join(path, 'scaler.pkl'))
        
        # Load each model
        for name in self.models.keys():
            model_path = os.path.join(path, f'{name}_model.pkl')
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
                
        print(f"Models loaded from {path}")


def load_sample_data():
    """
    Load sample weather and crop data for demonstration
    
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    # Generate synthetic data for demonstration
    # In a real scenario, you would load your actual weather and crop data
    
    np.random.seed(RANDOM_STATE)
    n_samples = 1000
    
    # Weather features: temperature, rainfall, humidity, sunshine hours, soil moisture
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
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    return X_train, X_test, y_train, y_test


def visualize_results(y_true, y_pred, model_name):
    """
    Visualize the prediction results
    
    Parameters:
    -----------
    y_true : numpy.ndarray
        True target values
    y_pred : numpy.ndarray
        Predicted target values
    model_name : str
        Name of the model used for prediction
    """
    plt.figure(figsize=(10, 6))
    
    # Scatter plot of true vs predicted values
    plt.scatter(y_true, y_pred, alpha=0.5)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.title(f'True vs Predicted Crop Yield ({model_name})')
    plt.xlabel('True Yield')
    plt.ylabel('Predicted Yield')
    plt.grid(True, alpha=0.3)
    
    # Add metrics to the plot
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    plt.text(
        0.05, 0.95, 
        f'MSE: {mse:.2f}\nR²: {r2:.2f}', 
        transform=plt.gca().transAxes,
        bbox=dict(facecolor='white', alpha=0.8)
    )
    
    plt.tight_layout()
    plt.savefig(f'crop_prediction_{model_name}.png')
    plt.close()


def main():
    """Main function to run the Weather Crop Prediction System"""
    print("Weather Crop Prediction System")
    print("------------------------------")
    
    # Load sample data
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_sample_data()
    print(f"Data loaded: {len(X_train)} training samples, {len(X_test)} testing samples")
    
    # Train and evaluate different models
    model_types = ['rf', 'gb', 'svm', 'ensemble']
    results = {}
    
    for model_type in model_types:
        print(f"\nTraining {model_type} model...")
        model = WeatherCropPredictionSystem(model_type=model_type)
        model.train(X_train, y_train)
        
        # Evaluate on test data
        metrics = model.evaluate(X_test, y_test)
        results[model_type] = metrics
        
        print(f"Model: {model_type}")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  R²: {metrics['r2']:.2f}")
        print(f"  MAPE: {metrics['mape']:.2f}")
        
        # Visualize results
        y_pred = model.predict(X_test)
        visualize_results(y_test, y_pred, model_type)
        
        # Save the model
        model.save_model(f'model_{model_type}')
    
    # Compare models
    print("\nModel Comparison:")
    print("-----------------")
    for model_type, metrics in results.items():
        print(f"{model_type.upper()}: RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.2f}, MAPE={metrics['mape']:.2f}")
    
    # Select the best model based on R²
    best_model = max(results.items(), key=lambda x: x[1]['r2'])[0]
    print(f"\nBest model: {best_model.upper()}")
    
    # Example of making predictions with new data
    print("\nExample prediction with new data:")
    new_data = pd.DataFrame({
        'temperature': [28.5],
        'rainfall': [45.2],
        'humidity': [65.0],
        'sunshine': [7.5],
        'soil_moisture': [38.0]
    })
    
    model = WeatherCropPredictionSystem(model_type=best_model)
    model.load_model(f'model_{best_model}')
    prediction = model.predict(new_data)
    print(f"Predicted crop yield: {prediction[0]:.2f}")


if __name__ == "__main__":
    main()