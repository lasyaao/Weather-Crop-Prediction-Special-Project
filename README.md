# Weather Crop Prediction System

A machine learning system for predicting crop yields based on weather data, inspired by research papers in agricultural prediction.

## Overview

This project implements various machine learning and deep learning techniques to predict crop yields based on weather data, soil conditions, and other environmental factors. The system is designed to be flexible, allowing for different models and data sources to be used.

## Features

- **Multiple ML/DL Models**: Implements various models mentioned in research papers, including:
  - Random Forest and Gradient Boosting (traditional ML)
  - Support Vector Regression
  - Ensemble methods
  - Hybrid CNN-RNN architectures
  - Bidirectional LSTM with attention mechanisms
  - Explainable AI with SHAP values

- **Data Processing**:
  - Handles various data sources (CSV, Excel)
  - Creates synthetic data for testing
  - Preprocessing pipelines for numerical and categorical features

- **Evaluation**:
  - Comprehensive metrics (RMSE, MAE, R², MAPE)
  - Visualization tools for model performance
  - Residual analysis
  - Feature importance analysis

- **User-Friendly Interface**:
  - Simple API for training and prediction
  - Demo mode for quick testing

## Project Structure

- `main.py`: Main script for running the weather crop prediction system
- `data_loader.py`: Module for loading and preprocessing data
- `evaluation.py`: Module for evaluating and visualizing model performance
- `advanced_models.py`: Implementation of advanced ML/DL models
- `app.py`: User-friendly application interface

## Getting Started

### Prerequisites

- Python 3.7+
- Required packages:
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - joblib
  - tensorflow (optional, for deep learning models)
  - shap (optional, for explainable AI)

### Installation

1. Clone the repository
2. Install the required packages:
   ```
   pip install numpy pandas scikit-learn matplotlib seaborn joblib
   ```

3. For deep learning models (optional):
   ```
   pip install tensorflow
   ```

4. For explainable AI (optional):
   ```
   pip install shap
   ```

### Usage

#### Basic Usage

```python
# Import the main module
from main import WeatherCropPredictionSystem

# Create an instance
model = WeatherCropPredictionSystem(model_type='ensemble')

# Load your data (X_train, y_train)
model.train(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
metrics = model.evaluate(X_test, y_test)
print(f"R² score: {metrics['r2']:.4f}")
```

#### Using the Application Interface

```python
# Import the application
from app import WeatherCropPredictionApp

# Create an instance
app = WeatherCropPredictionApp()

# Load data
app.load_data(data_source='csv', filepath='your_data.csv', target_column='yield')

# Add models
app.add_model('random_forest', n_estimators=100)
app.add_model('gradient_boosting', n_estimators=100)
app.add_model('ensemble')

# Train and evaluate
app.train_models()
app.evaluate_models()

# Make predictions with new data
new_data = pd.DataFrame({...})  # Your new data
predictions = app.predict(new_data)
```

#### Running the Demo

```
python app.py
```

## Research Papers

This project is inspired by various research papers on weather-based crop prediction, including:

1. "Deep Learning-Based Crop Price Prediction" (2023)
2. "Agricultural Recommendation System" (2024)
3. "AI-Powered Rain Prediction" (2024)
4. "IoT & ML for Crop Yield Prediction" (2025)
5. "Weather-Based ANN Crop Prediction" (2023)
6. "Deep Learning for Climate-Based Crop Yield" (2023)
7. "Satellite Imagery for Crop Yield Prediction" (2024)
8. "Machine Learning in Agricultural Productivity" (2025)
9. "Spatio-Temporal Crop Yield Prediction" (2023)
10. "Ensemble Learning for Crop Prediction" (2024)
11. "Transfer Learning for Crop Prediction" (2023)
12. "Attention-Based Neural Networks" (2024)
13. "Explainable AI for Crop Prediction" (2025)
14. "Hybrid AI for Climate-Based Farming" (2023)
15. "Weather-Based Crop Suitability Models" (2024)
16. "Multi-Model AI for Crop Yield Prediction" (2025)
17. "AI-Driven Precision Agriculture" (2023)
18. "Deep Learning for Sustainable Farming" (2024)
19. "Predictive Analytics in Agriculture" (2025)
20. "AI for Global Food Security" (2025)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- The research papers that inspired this project
- Contributors to the open-source libraries used in this project