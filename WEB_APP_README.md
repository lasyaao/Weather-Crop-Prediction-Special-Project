# Weather Crop Prediction System - Web Application

A web-based interface for the Weather Crop Prediction System that allows users to train models and make predictions through a browser.

## Features

- **Interactive Web Interface**: User-friendly web application built with Flask and Bootstrap
- **Model Training**: Train machine learning models on synthetic weather and crop data
- **Individual Predictions**: Predict crop yields based on specific weather parameters
- **Batch Predictions**: Upload CSV files with multiple data points for batch processing
- **Results Visualization**: View model performance metrics and visualizations
- **Responsive Design**: Works on desktop and mobile devices

## Getting Started

### Prerequisites

- Python 3.7+
- Required packages (install using `pip install -r requirements_web.txt`):
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - joblib
  - flask
  - flask-wtf
  - wtforms

### Installation

1. Clone the repository
2. Install the required packages:
   ```
   pip install -r requirements_web.txt
   ```

### Running the Web Application

1. Start the Flask server:
   ```
   python web_app.py
   ```

2. Open a web browser and navigate to:
   ```
   http://127.0.0.1:5000/
   ```

## Usage Guide

### Home Page

The home page provides an overview of the system and quick links to the main features.

### Training Models

1. Navigate to the "Train Models" page
2. Specify the number of synthetic data samples to generate
3. Click "Train Models" to start the training process
4. After training, you'll be redirected to the Results page

### Making Predictions

1. Navigate to the "Predict" page
2. Enter values for temperature, rainfall, humidity, sunshine, and soil moisture
3. Click "Predict Yield" to get the prediction result

### Batch Predictions

1. Navigate to the "Batch Predict" page
2. Prepare a CSV file with the required columns (see example format on the page)
3. Upload the CSV file and click "Upload and Predict"
4. Download the results file containing the predictions

### Viewing Results

The Results page shows:
- The best performing model
- Comparison of model metrics (RMSE, R², MSE)
- Visualizations of actual vs. predicted values for each model

## File Structure

- `web_app.py`: Main Flask application
- `templates/`: HTML templates for the web pages
  - `base.html`: Base template with common elements
  - `index.html`: Home page
  - `train.html`: Model training page
  - `predict.html`: Individual prediction page
  - `batch_predict.html`: Batch prediction page
  - `results.html`: Results visualization page
  - `about.html`: Information about the system
- `static/`: Static files (CSS, JavaScript, images)
  - `plots/`: Generated plots from model training
  - `models/`: Saved trained models

## Sample Data

A sample CSV file (`sample_data.csv`) is provided for testing the batch prediction functionality.

## Troubleshooting

- **Models not trained error**: If you see this error when trying to make predictions, go to the Train Models page first to train the models.
- **Missing columns in CSV**: Ensure your CSV file contains all required columns: temperature, rainfall, humidity, sunshine, soil_moisture.
- **File upload issues**: Make sure your CSV file is properly formatted and not too large (< 10MB).

## License

This project is licensed under the MIT License - see the LICENSE file for details.