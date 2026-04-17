"""
Weather Crop Prediction System - Interactive Application
-------------------------------------------------------
This module provides a user-friendly interface for the weather crop prediction system.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split

# Import custom modules
from data_loader import WeatherCropDataLoader
from evaluation import (
    calculate_metrics, print_metrics, plot_actual_vs_predicted, 
    plot_residuals, plot_feature_importance, compare_models
)
from advanced_models import create_model_factory

# Check if PyTorch is available
try:
    import torch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

# For backward compatibility
TENSORFLOW_AVAILABLE = PYTORCH_AVAILABLE


class WeatherCropPredictionApp:
    """Main application class for the Weather Crop Prediction System"""
    
    def __init__(self):
        """Initialize the application"""
        self.data_loader = WeatherCropDataLoader()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
        # Create output directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
    
    def load_data(self, data_source='synthetic', **kwargs):
        """
        Load data from the specified source
        
        Parameters:
        -----------
        data_source : str
            Source of data ('synthetic', 'csv', 'excel')
        **kwargs : dict
            Additional parameters for data loading
        """
        print(f"Loading data from {data_source} source...")
        
        if data_source == 'synthetic':
            n_samples = kwargs.get('n_samples', 1000)
            self.X, self.y = self.data_loader.create_synthetic_data(n_samples=n_samples)
        
        elif data_source == 'csv':
            filepath = kwargs.get('filepath')
            target_column = kwargs.get('target_column')
            
            if not filepath:
                raise ValueError("Filepath must be provided for CSV data source")
            
            self.data_loader.load_csv(filepath, target_column=target_column)
            self.X = self.data_loader.X
            self.y = self.data_loader.y
        
        elif data_source == 'excel':
            filepath = kwargs.get('filepath')
            sheet_name = kwargs.get('sheet_name', 0)
            target_column = kwargs.get('target_column')
            
            if not filepath:
                raise ValueError("Filepath must be provided for Excel data source")
            
            self.data_loader.load_excel(filepath, sheet_name=sheet_name, target_column=target_column)
            self.X = self.data_loader.X
            self.y = self.data_loader.y
        
        else:
            raise ValueError(f"Unknown data source: {data_source}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = self.data_loader.split_data()
        
        print("Data loaded successfully!")
        return self.X, self.y
    
    def add_model(self, model_name, **kwargs):
        """
        Add a model to the application
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        **kwargs : dict
            Additional parameters for the model
        """
        try:
            model = create_model_factory(model_name, **kwargs)
            self.models[model_name] = model
            print(f"Model '{model_name}' added successfully")
        except Exception as e:
            print(f"Error adding model '{model_name}': {e}")
    
    def train_models(self):
        """Train all added models"""
        if not self.models:
            print("No models to train. Add models first.")
            return
        
        if self.X_train is None or self.y_train is None:
            print("No training data available. Load data first.")
            return
        
        print("\nTraining models...")
        
        for name, model in self.models.items():
            print(f"\nTraining {name} model...")
            
            try:
                # Handle different model types
                if name.startswith('hybrid_cnn_rnn') or name.startswith('bilstm_attention'):
                    if not TENSORFLOW_AVAILABLE:
                        print(f"Skipping {name} model: TensorFlow not available")
                        continue
                    
                    # Reshape data for RNN models if needed
                    X_train_reshaped = self.X_train.values.reshape(
                        self.X_train.shape[0], self.X_train.shape[1], 1
                    )
                    X_test_reshaped = self.X_test.values.reshape(
                        self.X_test.shape[0], self.X_test.shape[1], 1
                    )
                    
                    model.fit(
                        X_train_reshaped, self.y_train,
                        validation_data=(X_test_reshaped, self.y_test),
                        epochs=50,
                        batch_size=32,
                        verbose=1
                    )
                else:
                    model.fit(self.X_train, self.y_train)
                
                print(f"{name} model trained successfully")
            except Exception as e:
                print(f"Error training {name} model: {e}")
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        if not self.models:
            print("No models to evaluate. Add and train models first.")
            return
        
        if self.X_test is None or self.y_test is None:
            print("No testing data available. Load data first.")
            return
        
        print("\nEvaluating models...")
        best_r2 = -float('inf')
        
        for name, model in self.models.items():
            print(f"\nEvaluating {name} model...")
            
            try:
                # Handle different model types
                if name.startswith('hybrid_cnn_rnn') or name.startswith('bilstm_attention'):
                    if not TENSORFLOW_AVAILABLE:
                        continue
                    
                    # Reshape data for RNN models
                    X_test_reshaped = self.X_test.values.reshape(
                        self.X_test.shape[0], self.X_test.shape[1], 1
                    )
                    y_pred = model.predict(X_test_reshaped)
                else:
                    y_pred = model.predict(self.X_test)
                
                # Calculate metrics
                metrics = calculate_metrics(self.y_test, y_pred)
                self.results[name] = {
                    'metrics': metrics,
                    'predictions': y_pred
                }
                
                # Print metrics
                print_metrics(metrics, model_name=name)
                
                # Create plots
                plot_actual_vs_predicted(
                    self.y_test, y_pred, model_name=name,
                    save_path=f"plots/{name}_actual_vs_predicted.png"
                )
                
                plot_residuals(
                    self.y_test, y_pred, model_name=name,
                    save_path=f"plots/{name}_residuals.png"
                )
                
                # Check if this is the best model so far
                if metrics['r2'] > best_r2:
                    best_r2 = metrics['r2']
                    self.best_model = model
                    self.best_model_name = name
                
                # Save model
                if hasattr(model, 'save'):
                    model.save(f"models/{name}_model")
                else:
                    joblib.dump(model, f"models/{name}_model.pkl")
                
            except Exception as e:
                print(f"Error evaluating {name} model: {e}")
        
        # Compare models
        if self.results:
            models_metrics = {name: result['metrics'] for name, result in self.results.items()}
            compare_models(models_metrics, save_path="plots/model_comparison.png")
            
            print(f"\nBest model: {self.best_model_name} (R² = {best_r2:.4f})")
    
    def predict(self, data, model_name=None):
        """
        Make predictions using a trained model
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Input features
        model_name : str, optional
            Name of the model to use. If None, uses the best model.
            
        Returns:
        --------
        array-like
            Predictions
        """
        if model_name is None:
            if self.best_model is None:
                raise ValueError("No best model available. Train and evaluate models first.")
            model = self.best_model
            model_name = self.best_model_name
        else:
            if model_name not in self.models:
                raise ValueError(f"Model '{model_name}' not found")
            model = self.models[model_name]
        
        print(f"Making predictions using {model_name} model...")
        
        try:
            # Handle different model types
            if model_name.startswith('hybrid_cnn_rnn') or model_name.startswith('bilstm_attention'):
                if not TENSORFLOW_AVAILABLE:
                    raise ValueError(f"TensorFlow not available for {model_name} model")
                
                # Reshape data for RNN models
                data_reshaped = data.values.reshape(data.shape[0], data.shape[1], 1)
                predictions = model.predict(data_reshaped)
            else:
                predictions = model.predict(data)
            
            return predictions
        except Exception as e:
            print(f"Error making predictions: {e}")
            return None
    
    def run_demo(self):
        """Run a demonstration of the Weather Crop Prediction System"""
        print("=" * 50)
        print("Weather Crop Prediction System - Demo")
        print("=" * 50)
        
        # Load synthetic data
        self.load_data(data_source='synthetic', n_samples=1000)
        
        # Add models
        self.add_model('random_forest', n_estimators=100, max_depth=10)
        self.add_model('gradient_boosting', n_estimators=100, learning_rate=0.1)
        self.add_model('svr', kernel='rbf', C=10)
        self.add_model('ensemble')
        
        if TENSORFLOW_AVAILABLE:
            # Add deep learning models if TensorFlow is available
            input_shape = (self.X_train.shape[1], 1)
            self.add_model('bilstm_attention', input_shape=input_shape)
        
        # Train models
        self.train_models()
        
        # Evaluate models
        self.evaluate_models()
        
        # Make predictions with new data
        print("\nMaking predictions with new data...")
        
        # Create sample new data
        new_data = pd.DataFrame({
            'temperature': [28.5, 22.1, 30.2],
            'rainfall': [45.2, 120.5, 10.1],
            'humidity': [65.0, 80.2, 40.5],
            'sunshine': [7.5, 4.2, 9.8],
            'soil_moisture': [38.0, 60.5, 25.3],
            'soil_ph': [6.8, 6.2, 7.1],
            'nitrogen': [55.0, 40.2, 35.8],
            'phosphorus': [42.5, 38.9, 30.2],
            'potassium': [48.2, 45.6, 40.1],
            'soil_type': ['Loam', 'Clay', 'Sandy'],
            'crop_type': ['Wheat', 'Rice', 'Corn']
        })
        
        # Preprocess new data
        preprocessor = self.data_loader.setup_preprocessor()
        preprocessor.fit(self.X_train)
        
        # For simplicity in the demo, we'll use only numeric columns
        numeric_cols = new_data.select_dtypes(include=['int64', 'float64']).columns
        new_data_numeric = new_data[numeric_cols]
        
        # Make predictions
        predictions = self.predict(new_data_numeric)
        
        # Display predictions
        print("\nPredictions:")
        for i, pred in enumerate(predictions):
            print(f"Sample {i+1}: Predicted Yield = {pred:.2f}")
        
        print("\nDemo completed successfully!")


# Main function
def main():
    """Main function to run the application"""
    app = WeatherCropPredictionApp()
    app.run_demo()


if __name__ == "__main__":
    main()