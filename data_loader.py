"""
Data Loader Module for Weather Crop Prediction System
----------------------------------------------------
This module handles loading and preprocessing of weather and crop data from various sources.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class WeatherCropDataLoader:
    """Class for loading and preprocessing weather and crop data"""
    
    def __init__(self):
        """Initialize the data loader"""
        self.data = None
        self.X = None
        self.y = None
        self.preprocessor = None
        
    def load_csv(self, filepath, target_column=None):
        """
        Load data from a CSV file
        
        Parameters:
        -----------
        filepath : str
            Path to the CSV file
        target_column : str, optional
            Name of the target column (crop yield)
            
        Returns:
        --------
        pandas.DataFrame
            Loaded data
        """
        try:
            self.data = pd.read_csv(filepath)
            print(f"Data loaded successfully from {filepath}")
            print(f"Shape: {self.data.shape}")
            
            if target_column and target_column in self.data.columns:
                self.X = self.data.drop(columns=[target_column])
                self.y = self.data[target_column]
                print(f"Features: {self.X.shape}, Target: {self.y.shape}")
            
            return self.data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def load_excel(self, filepath, sheet_name=0, target_column=None):
        """
        Load data from an Excel file
        
        Parameters:
        -----------
        filepath : str
            Path to the Excel file
        sheet_name : str or int, optional
            Name or index of the sheet to load
        target_column : str, optional
            Name of the target column (crop yield)
            
        Returns:
        --------
        pandas.DataFrame
            Loaded data
        """
        try:
            self.data = pd.read_excel(filepath, sheet_name=sheet_name)
            print(f"Data loaded successfully from {filepath}, sheet: {sheet_name}")
            print(f"Shape: {self.data.shape}")
            
            if target_column and target_column in self.data.columns:
                self.X = self.data.drop(columns=[target_column])
                self.y = self.data[target_column]
                print(f"Features: {self.X.shape}, Target: {self.y.shape}")
            
            return self.data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def create_synthetic_data(self, n_samples=1000, random_state=42):
        """
        Create synthetic weather and crop data for testing
        
        Parameters:
        -----------
        n_samples : int
            Number of samples to generate
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        tuple
            X (features) and y (target) DataFrames
        """
        np.random.seed(random_state)
        
        # Weather features
        temperature = np.random.normal(25, 5, n_samples)
        rainfall = np.random.gamma(2, 10, n_samples)
        humidity = np.random.normal(60, 15, n_samples)
        sunshine = np.random.normal(8, 2, n_samples)
        soil_moisture = np.random.normal(40, 10, n_samples)
        
        # Soil features
        soil_ph = np.random.normal(6.5, 0.5, n_samples)
        nitrogen = np.random.normal(50, 15, n_samples)
        phosphorus = np.random.normal(40, 10, n_samples)
        potassium = np.random.normal(45, 12, n_samples)
        
        # Categorical features
        soil_types = np.random.choice(['Clay', 'Loam', 'Sandy', 'Silt'], n_samples)
        crop_types = np.random.choice(['Rice', 'Wheat', 'Corn', 'Soybean', 'Cotton'], n_samples)
        
        # Create DataFrame with features
        self.X = pd.DataFrame({
            'temperature': temperature,
            'rainfall': rainfall,
            'humidity': humidity,
            'sunshine': sunshine,
            'soil_moisture': soil_moisture,
            'soil_ph': soil_ph,
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'soil_type': soil_types,
            'crop_type': crop_types
        })
        
        # Generate target variable (crop yield) with relationships to features
        base_yield = (
            0.2 * temperature + 
            0.3 * rainfall + 
            0.15 * humidity + 
            0.25 * sunshine + 
            0.1 * soil_moisture +
            0.05 * soil_ph +
            0.1 * nitrogen +
            0.08 * phosphorus +
            0.07 * potassium
        )
        
        # Add crop-specific effects
        crop_effects = {
            'Rice': 10,
            'Wheat': 8,
            'Corn': 12,
            'Soybean': 7,
            'Cotton': 9
        }
        
        # Add soil-specific effects
        soil_effects = {
            'Clay': 0.9,
            'Loam': 1.2,
            'Sandy': 0.8,
            'Silt': 1.0
        }
        
        # Calculate final yield
        yield_values = np.zeros(n_samples)
        for i in range(n_samples):
            crop_effect = crop_effects[crop_types[i]]
            soil_effect = soil_effects[soil_types[i]]
            yield_values[i] = base_yield[i] * soil_effect + crop_effect + np.random.normal(0, 5)
        
        self.y = pd.Series(yield_values, name='crop_yield')
        
        print(f"Synthetic data created: {n_samples} samples")
        print(f"Features: {self.X.shape}, Target: {self.y.shape}")
        
        return self.X, self.y
    
    def setup_preprocessor(self):
        """
        Set up the data preprocessing pipeline
        
        Returns:
        --------
        sklearn.compose.ColumnTransformer
            Preprocessing pipeline
        """
        if self.X is None:
            print("No data loaded. Load data first or create synthetic data.")
            return None
        
        # Identify column types
        numeric_features = self.X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = self.X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Create preprocessing pipelines
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Combine preprocessing steps
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return self.preprocessor
    
    def preprocess_data(self, X=None):
        """
        Preprocess the data using the preprocessing pipeline
        
        Parameters:
        -----------
        X : pandas.DataFrame, optional
            Data to preprocess. If None, uses self.X
            
        Returns:
        --------
        numpy.ndarray
            Preprocessed data
        """
        if X is None:
            X = self.X
        
        if X is None:
            print("No data to preprocess.")
            return None
        
        if self.preprocessor is None:
            self.setup_preprocessor()
        
        return self.preprocessor.fit_transform(X)
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split the data into training and testing sets
        
        Parameters:
        -----------
        test_size : float
            Proportion of data to use for testing
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        from sklearn.model_selection import train_test_split
        
        if self.X is None or self.y is None:
            print("No data loaded. Load data first or create synthetic data.")
            return None, None, None, None
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        print(f"Data split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples")
        
        return X_train, X_test, y_train, y_test


# Example usage
if __name__ == "__main__":
    # Create an instance of the data loader
    loader = WeatherCropDataLoader()
    
    # Create synthetic data
    X, y = loader.create_synthetic_data(n_samples=500)
    
    # Display sample data
    print("\nSample features:")
    print(X.head())
    
    print("\nSample target:")
    print(y.head())
    
    # Split the data
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Preprocess the data
    X_train_processed = loader.preprocess_data(X_train)
    print(f"\nPreprocessed data shape: {X_train_processed.shape}")