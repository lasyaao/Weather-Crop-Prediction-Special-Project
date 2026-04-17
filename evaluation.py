"""
Evaluation Module for Weather Crop Prediction System
---------------------------------------------------
This module provides functions for evaluating and visualizing model performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score, 
    mean_absolute_percentage_error,
    explained_variance_score
)


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression evaluation metrics
    
    Parameters:
    -----------
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted target values
        
    Returns:
    --------
    dict
        Dictionary of evaluation metrics
    """
    metrics = {
        'mse': mean_squared_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'mape': mean_absolute_percentage_error(y_true, y_pred),
        'explained_variance': explained_variance_score(y_true, y_pred)
    }
    
    return metrics


def print_metrics(metrics, model_name=None):
    """
    Print evaluation metrics in a formatted way
    
    Parameters:
    -----------
    metrics : dict
        Dictionary of evaluation metrics
    model_name : str, optional
        Name of the model
    """
    header = f"Metrics for {model_name}" if model_name else "Metrics"
    print(f"\n{header}")
    print("-" * len(header))
    
    print(f"MSE:                 {metrics['mse']:.4f}")
    print(f"RMSE:                {metrics['rmse']:.4f}")
    print(f"MAE:                 {metrics['mae']:.4f}")
    print(f"R²:                  {metrics['r2']:.4f}")
    print(f"MAPE:                {metrics['mape']:.4f}")
    print(f"Explained Variance:  {metrics['explained_variance']:.4f}")


def plot_actual_vs_predicted(y_true, y_pred, model_name=None, save_path=None):
    """
    Create a scatter plot of actual vs predicted values
    
    Parameters:
    -----------
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted target values
    model_name : str, optional
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolor='k', s=50)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    # Labels and title
    title = f"Actual vs Predicted Crop Yield" + (f" ({model_name})" if model_name else "")
    plt.title(title, fontsize=14)
    plt.xlabel("Actual Yield", fontsize=12)
    plt.ylabel("Predicted Yield", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add metrics to the plot
    metrics = calculate_metrics(y_true, y_pred)
    plt.text(
        0.05, 0.95, 
        f"RMSE: {metrics['rmse']:.2f}\nR²: {metrics['r2']:.2f}\nMAPE: {metrics['mape']:.2f}", 
        transform=plt.gca().transAxes,
        bbox=dict(facecolor='white', alpha=0.8),
        fontsize=10
    )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_residuals(y_true, y_pred, model_name=None, save_path=None):
    """
    Create residual plots for model evaluation
    
    Parameters:
    -----------
    y_true : array-like
        True target values
    y_pred : array-like
        Predicted target values
    model_name : str, optional
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=(12, 10))
    
    # Residuals vs Predicted Values
    plt.subplot(2, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.6, edgecolor='k')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.title("Residuals vs Predicted Values", fontsize=12)
    plt.xlabel("Predicted Values", fontsize=10)
    plt.ylabel("Residuals", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Residual Distribution
    plt.subplot(2, 2, 2)
    sns.histplot(residuals, kde=True)
    plt.axvline(x=0, color='r', linestyle='--')
    plt.title("Residual Distribution", fontsize=12)
    plt.xlabel("Residuals", fontsize=10)
    plt.ylabel("Frequency", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # QQ Plot
    plt.subplot(2, 2, 3)
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title("Q-Q Plot", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Actual vs Predicted
    plt.subplot(2, 2, 4)
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolor='k')
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.title("Actual vs Predicted", fontsize=12)
    plt.xlabel("Actual Values", fontsize=10)
    plt.ylabel("Predicted Values", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Add title to the figure
    title = f"Residual Analysis" + (f" - {model_name}" if model_name else "")
    plt.suptitle(title, fontsize=14)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10, model_name=None, save_path=None):
    """
    Plot feature importance for tree-based models
    
    Parameters:
    -----------
    model : object
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int, optional
        Number of top features to display
    model_name : str, optional
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not have feature_importances_ attribute.")
        return
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Create DataFrame for plotting
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    # Select top N features
    if top_n and len(feature_importance) > top_n:
        feature_importance = feature_importance.head(top_n)
    
    plt.figure(figsize=(10, 6))
    
    # Create horizontal bar plot
    sns.barplot(x='Importance', y='Feature', data=feature_importance)
    
    # Add labels and title
    title = f"Feature Importance" + (f" ({model_name})" if model_name else "")
    plt.title(title, fontsize=14)
    plt.xlabel("Importance", fontsize=12)
    plt.ylabel("Feature", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def compare_models(models_metrics, save_path=None):
    """
    Compare multiple models based on their metrics
    
    Parameters:
    -----------
    models_metrics : dict
        Dictionary with model names as keys and metrics dictionaries as values
    save_path : str, optional
        Path to save the plot
    """
    # Extract metrics for comparison
    model_names = list(models_metrics.keys())
    rmse_values = [metrics['rmse'] for metrics in models_metrics.values()]
    r2_values = [metrics['r2'] for metrics in models_metrics.values()]
    mape_values = [metrics['mape'] for metrics in models_metrics.values()]
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # RMSE comparison (lower is better)
    axes[0].bar(model_names, rmse_values, color='skyblue', edgecolor='navy')
    axes[0].set_title('RMSE Comparison (Lower is Better)', fontsize=12)
    axes[0].set_ylabel('RMSE', fontsize=10)
    axes[0].grid(axis='y', alpha=0.3)
    
    # R² comparison (higher is better)
    axes[1].bar(model_names, r2_values, color='lightgreen', edgecolor='darkgreen')
    axes[1].set_title('R² Comparison (Higher is Better)', fontsize=12)
    axes[1].set_ylabel('R²', fontsize=10)
    axes[1].grid(axis='y', alpha=0.3)
    
    # MAPE comparison (lower is better)
    axes[2].bar(model_names, mape_values, color='salmon', edgecolor='darkred')
    axes[2].set_title('MAPE Comparison (Lower is Better)', fontsize=12)
    axes[2].set_ylabel('MAPE', fontsize=10)
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Model Performance Comparison', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5), 
                        model_name=None, save_path=None):
    """
    Plot learning curve to evaluate model performance with varying training set sizes
    
    Parameters:
    -----------
    model : object
        Trained model
    X : array-like
        Features
    y : array-like
        Target values
    cv : int, optional
        Number of cross-validation folds
    train_sizes : array-like, optional
        Training set sizes to evaluate
    model_name : str, optional
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    from sklearn.model_selection import learning_curve
    
    # Calculate learning curve
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes, scoring='r2', n_jobs=-1
    )
    
    # Calculate mean and standard deviation
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    # Plot learning curve
    plt.figure(figsize=(10, 6))
    
    # Plot mean training and test scores
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
    plt.plot(train_sizes, test_mean, 'o-', color='red', label='Cross-validation score')
    
    # Plot standard deviation bands
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='blue')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, 
                     alpha=0.1, color='red')
    
    # Add labels and title
    title = f"Learning Curve" + (f" ({model_name})" if model_name else "")
    plt.title(title, fontsize=14)
    plt.xlabel("Training Set Size", fontsize=12)
    plt.ylabel("R² Score", fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


# Example usage
if __name__ == "__main__":
    # Generate sample data for demonstration
    from sklearn.datasets import make_regression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    
    # Generate synthetic data
    X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
    feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate and print metrics
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics(metrics, model_name="Random Forest")
    
    # Plot actual vs predicted
    plot_actual_vs_predicted(y_test, y_pred, model_name="Random Forest")
    
    # Plot residuals
    plot_residuals(y_test, y_pred, model_name="Random Forest")
    
    # Plot feature importance
    plot_feature_importance(model, feature_names, model_name="Random Forest")