"""
Advanced Models Module for Weather Crop Prediction System
--------------------------------------------------------
This module implements advanced machine learning models for crop prediction
based on techniques from research papers.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib
import os

# Try importing PyTorch for deep learning models
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available. Deep learning models will not be available.")

# For backward compatibility, define TENSORFLOW_AVAILABLE
TENSORFLOW_AVAILABLE = False


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """
    Ensemble regressor that combines multiple base models
    
    This model implements the ensemble approach mentioned in paper #10
    "Ensemble Learning for Crop Prediction"
    """
    
    def __init__(self, models=None, weights=None):
        """
        Initialize the ensemble regressor
        
        Parameters:
        -----------
        models : list, optional
            List of initialized model objects
        weights : list, optional
            List of weights for each model
        """
        self.models = models if models is not None else []
        self.weights = weights
        self.fitted_models = []
        
        # If weights are not provided, use equal weights
        if self.weights is None and self.models:
            self.weights = [1/len(self.models)] * len(self.models)
    
    def add_model(self, model, weight=None):
        """
        Add a model to the ensemble
        
        Parameters:
        -----------
        model : object
            Model object with fit and predict methods
        weight : float, optional
            Weight for the model
        """
        self.models.append(model)
        
        # Update weights
        if weight is not None:
            if self.weights is None:
                self.weights = [weight]
            else:
                self.weights.append(weight)
                # Normalize weights
                self.weights = [w/sum(self.weights) for w in self.weights]
        else:
            # Equal weights
            self.weights = [1/len(self.models)] * len(self.models)
    
    def fit(self, X, y):
        """
        Fit all models in the ensemble
        
        Parameters:
        -----------
        X : array-like
            Training features
        y : array-like
            Target values
            
        Returns:
        --------
        self
            Fitted estimator
        """
        self.fitted_models = []
        
        for model in self.models:
            model.fit(X, y)
            self.fitted_models.append(model)
        
        return self
    
    def predict(self, X):
        """
        Make predictions using the ensemble
        
        Parameters:
        -----------
        X : array-like
            Features
            
        Returns:
        --------
        array-like
            Weighted average predictions
        """
        if not self.fitted_models:
            raise ValueError("Models have not been fitted yet.")
        
        predictions = np.zeros((X.shape[0], len(self.fitted_models)))
        
        for i, model in enumerate(self.fitted_models):
            predictions[:, i] = model.predict(X)
        
        # Weighted average
        return np.sum(predictions * np.array(self.weights), axis=1)
    
    def save(self, path='ensemble_model'):
        """
        Save the ensemble model
        
        Parameters:
        -----------
        path : str
            Directory path to save the model
        """
        os.makedirs(path, exist_ok=True)
        
        # Save each model
        for i, model in enumerate(self.fitted_models):
            model_path = os.path.join(path, f'model_{i}.pkl')
            joblib.dump(model, model_path)
        
        # Save weights
        weights_path = os.path.join(path, 'weights.npy')
        np.save(weights_path, np.array(self.weights))
        
        print(f"Ensemble model saved to {path}")
    
    def load(self, path='ensemble_model'):
        """
        Load the ensemble model
        
        Parameters:
        -----------
        path : str
            Directory path to load the model from
        """
        # Load weights
        weights_path = os.path.join(path, 'weights.npy')
        self.weights = np.load(weights_path).tolist()
        
        # Load models
        self.fitted_models = []
        i = 0
        while True:
            model_path = os.path.join(path, f'model_{i}.pkl')
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                self.fitted_models.append(model)
                i += 1
            else:
                break
        
        self.models = self.fitted_models.copy()
        
        print(f"Ensemble model loaded from {path} with {len(self.fitted_models)} models")


class PyTorchHybridCNNRNN(nn.Module):
    """
    PyTorch implementation of Hybrid CNN-RNN model for crop yield prediction
    
    This model implements the approach mentioned in paper #6
    "Deep Learning for Climate-Based Crop Yield"
    """
    
    def __init__(self, input_shape, learning_rate=0.001):
        """
        Initialize the hybrid CNN-RNN model
        
        Parameters:
        -----------
        input_shape : tuple
            Shape of input data (time_steps, features)
        learning_rate : float
            Learning rate for the optimizer
        """
        super(PyTorchHybridCNNRNN, self).__init__()
        
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for this model.")
        
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # CNN layers
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Calculate the size after CNN layers
        cnn_output_size = input_shape[0] // 4  # After two pooling layers with kernel_size=2
        
        # RNN layers
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
        # Activation
        self.relu = nn.ReLU()
        
        # Loss function and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        # Move model to device
        self.to(self.device)
        
        # For storing best model
        self.best_loss = float('inf')
        self.best_model_state = None
    
    def forward(self, x):
        """Forward pass through the network"""
        # Reshape input for CNN (batch_size, channels, sequence_length)
        x = x.permute(0, 2, 1)
        
        # CNN layers
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        
        # Reshape for LSTM (batch_size, sequence_length, features)
        x = x.permute(0, 2, 1)
        
        # Bidirectional LSTM
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        
        # Second LSTM (returns only the last output)
        _, (h_n, _) = self.lstm2(x)
        x = h_n.squeeze(0)
        
        # Fully connected layers
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    
    def fit(self, X, y, validation_data=None, epochs=100, batch_size=32, verbose=1):
        """
        Train the model
        
        Parameters:
        -----------
        X : array-like
            Training features
        y : array-like
            Target values
        validation_data : tuple, optional
            Validation data (X_val, y_val)
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        verbose : int
            Verbosity level
            
        Returns:
        --------
        dict
            Training history
        """
        # Convert numpy arrays to PyTorch tensors
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        y = torch.tensor(y, dtype=torch.float32).to(self.device)
        
        # Create DataLoader
        dataset = TensorDataset(X, y.unsqueeze(1))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Validation data
        if validation_data is not None:
            X_val, y_val = validation_data
            X_val = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val = torch.tensor(y_val, dtype=torch.float32).to(self.device)
        
        # Training history
        history = {
            'loss': [],
            'val_loss': [] if validation_data is not None else None
        }
        
        # Training loop
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            
            for inputs, targets in dataloader:
                # Zero the parameter gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self(inputs)
                loss = self.criterion(outputs, targets)
                
                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
            
            # Calculate epoch loss
            epoch_loss = running_loss / len(dataset)
            history['loss'].append(epoch_loss)
            
            # Validation
            if validation_data is not None:
                self.eval()
                with torch.no_grad():
                    val_outputs = self(X_val)
                    val_loss = self.criterion(val_outputs, y_val.unsqueeze(1)).item()
                    history['val_loss'].append(val_loss)
                
                # Save best model
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.best_model_state = self.state_dict().copy()
            
            # Print progress
            if verbose and (epoch + 1) % (epochs // 10 or 1) == 0:
                if validation_data is not None:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")
        
        # Load best model if validation was used
        if validation_data is not None and self.best_model_state is not None:
            self.load_state_dict(self.best_model_state)
        
        return history
    
    def predict(self, X):
        """
        Make predictions
        
        Parameters:
        -----------
        X : array-like
            Features
            
        Returns:
        --------
        array-like
            Predictions
        """
        self.eval()
        
        # Convert to PyTorch tensor
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        
        # Make predictions
        with torch.no_grad():
            predictions = self(X)
        
        # Convert to numpy array
        return predictions.cpu().numpy().flatten()
    
    def save(self, path='hybrid_model.pt'):
        """
        Save the model
        
        Parameters:
        -----------
        path : str
            Path to save the model
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_shape': self.input_shape,
            'learning_rate': self.learning_rate
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path='hybrid_model.pt'):
        """
        Load the model
        
        Parameters:
        -----------
        path : str
            Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {path}")


# For backward compatibility, create an alias
HybridCNNRNN = PyTorchHybridCNNRNN


class PyTorchBiLSTMAttention(nn.Module):
    """
    PyTorch implementation of Bidirectional LSTM with Attention mechanism
    
    This model implements the approach mentioned in paper #3
    "AI-Powered Rain Prediction" and paper #12 "Attention-Based Neural Networks"
    """
    
    def __init__(self, input_shape, learning_rate=0.001):
        """
        Initialize the BiLSTM with Attention model
        
        Parameters:
        -----------
        input_shape : tuple
            Shape of input data (time_steps, features)
        learning_rate : float
            Learning rate for the optimizer
        """
        super(PyTorchBiLSTMAttention, self).__init__()
        
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for this model.")
        
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=input_shape[1], 
            hidden_size=64, 
            batch_first=True, 
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.Linear(128, 1)  # 128 = 64*2 (bidirectional)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        # Dropout
        self.dropout = nn.Dropout(0.3)
        
        # Activation
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        
        # Loss function and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        # Move model to device
        self.to(self.device)
        
        # For storing best model
        self.best_loss = float('inf')
        self.best_model_state = None
    
    def attention_net(self, lstm_output):
        """
        Attention Network
        
        Parameters:
        -----------
        lstm_output : torch.Tensor
            Output from LSTM layer (batch_size, seq_len, hidden_size*2)
            
        Returns:
        --------
        torch.Tensor
            Context vector (batch_size, hidden_size*2)
        """
        # Calculate attention weights
        attn_weights = self.tanh(self.attention(lstm_output))  # (batch_size, seq_len, 1)
        
        # Softmax to get attention distribution
        attn_weights = torch.softmax(attn_weights.squeeze(-1), dim=1)  # (batch_size, seq_len)
        
        # Expand dimensions for broadcasting
        attn_weights = attn_weights.unsqueeze(-1)  # (batch_size, seq_len, 1)
        
        # Apply attention weights to LSTM output
        context = torch.sum(lstm_output * attn_weights, dim=1)  # (batch_size, hidden_size*2)
        
        return context
    
    def forward(self, x):
        """Forward pass through the network"""
        # LSTM layer
        lstm_output, _ = self.bilstm(x)  # (batch_size, seq_len, hidden_size*2)
        
        # Attention mechanism
        context = self.attention_net(lstm_output)  # (batch_size, hidden_size*2)
        
        # Fully connected layers
        x = self.relu(self.fc1(context))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    
    def fit(self, X, y, validation_data=None, epochs=100, batch_size=32, verbose=1):
        """
        Train the model
        
        Parameters:
        -----------
        X : array-like
            Training features
        y : array-like
            Target values
        validation_data : tuple, optional
            Validation data (X_val, y_val)
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        verbose : int
            Verbosity level
            
        Returns:
        --------
        dict
            Training history
        """
        # Convert numpy arrays to PyTorch tensors
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        y = torch.tensor(y, dtype=torch.float32).to(self.device)
        
        # Create DataLoader
        dataset = TensorDataset(X, y.unsqueeze(1))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Validation data
        if validation_data is not None:
            X_val, y_val = validation_data
            X_val = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val = torch.tensor(y_val, dtype=torch.float32).to(self.device)
        
        # Training history
        history = {
            'loss': [],
            'val_loss': [] if validation_data is not None else None
        }
        
        # Training loop
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0
            
            for inputs, targets in dataloader:
                # Zero the parameter gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self(inputs)
                loss = self.criterion(outputs, targets)
                
                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
            
            # Calculate epoch loss
            epoch_loss = running_loss / len(dataset)
            history['loss'].append(epoch_loss)
            
            # Validation
            if validation_data is not None:
                self.eval()
                with torch.no_grad():
                    val_outputs = self(X_val)
                    val_loss = self.criterion(val_outputs, y_val.unsqueeze(1)).item()
                    history['val_loss'].append(val_loss)
                
                # Save best model
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.best_model_state = self.state_dict().copy()
            
            # Print progress
            if verbose and (epoch + 1) % (epochs // 10 or 1) == 0:
                if validation_data is not None:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")
        
        # Load best model if validation was used
        if validation_data is not None and self.best_model_state is not None:
            self.load_state_dict(self.best_model_state)
        
        return history
    
    def predict(self, X):
        """
        Make predictions
        
        Parameters:
        -----------
        X : array-like
            Features
            
        Returns:
        --------
        array-like
            Predictions
        """
        self.eval()
        
        # Convert to PyTorch tensor
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        
        # Make predictions
        with torch.no_grad():
            predictions = self(X)
        
        # Convert to numpy array
        return predictions.cpu().numpy().flatten()
    
    def save(self, path='bilstm_attention_model.pt'):
        """
        Save the model
        
        Parameters:
        -----------
        path : str
            Path to save the model
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_shape': self.input_shape,
            'learning_rate': self.learning_rate
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path='bilstm_attention_model.pt'):
        """
        Load the model
        
        Parameters:
        -----------
        path : str
            Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {path}")


# For backward compatibility, create an alias
BiLSTMAttention = PyTorchBiLSTMAttention


class ExplainableGradientBoosting:
    """
    Explainable Gradient Boosting model with SHAP values
    
    This model implements the approach mentioned in paper #13
    "Explainable AI for Crop Prediction"
    """
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42):
        """
        Initialize the Explainable Gradient Boosting model
        
        Parameters:
        -----------
        n_estimators : int
            Number of boosting stages
        learning_rate : float
            Learning rate
        max_depth : int
            Maximum depth of individual regression estimators
        random_state : int
            Random seed
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state
        )
        
        self.feature_names = None
        self.explainer = None
    
    def fit(self, X, y):
        """
        Train the model
        
        Parameters:
        -----------
        X : array-like
            Training features
        y : array-like
            Target values
            
        Returns:
        --------
        self
            Fitted estimator
        """
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        """
        Make predictions
        
        Parameters:
        -----------
        X : array-like
            Features
            
        Returns:
        --------
        array-like
            Predictions
        """
        return self.model.predict(X)
    
    def setup_explainer(self, X, feature_names=None):
        """
        Set up the SHAP explainer
        
        Parameters:
        -----------
        X : array-like
            Background data for the explainer
        feature_names : list, optional
            List of feature names
        """
        try:
            import shap
            self.explainer = shap.TreeExplainer(self.model)
            self.feature_names = feature_names
            print("SHAP explainer set up successfully")
        except ImportError:
            print("SHAP library not installed. Run 'pip install shap' to enable explainability.")
    
    def explain_prediction(self, X):
        """
        Explain predictions using SHAP values
        
        Parameters:
        -----------
        X : array-like
            Features to explain
            
        Returns:
        --------
        shap.Explanation
            SHAP explanation object
        """
        if self.explainer is None:
            raise ValueError("Explainer not set up. Call setup_explainer first.")
        
        return self.explainer(X)
    
    def plot_feature_importance(self, X, max_display=10):
        """
        Plot feature importance using SHAP values
        
        Parameters:
        -----------
        X : array-like
            Features to explain
        max_display : int
            Maximum number of features to display
        """
        if self.explainer is None:
            raise ValueError("Explainer not set up. Call setup_explainer first.")
        
        try:
            import shap
            shap_values = self.explainer(X)
            
            plt.figure(figsize=(10, 6))
            shap.summary_plot(
                shap_values, 
                X, 
                feature_names=self.feature_names,
                max_display=max_display,
                show=False
            )
            plt.tight_layout()
            plt.show()
        except ImportError:
            print("SHAP library not installed. Run 'pip install shap' to enable explainability.")
    
    def save(self, path='explainable_gb_model.pkl'):
        """
        Save the model
        
        Parameters:
        -----------
        path : str
            Path to save the model
        """
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")
    
    def load(self, path='explainable_gb_model.pkl'):
        """
        Load the model
        
        Parameters:
        -----------
        path : str
            Path to load the model from
        """
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")


def create_model_factory(model_name, **kwargs):
    """
    Factory function to create different types of models
    
    Parameters:
    -----------
    model_name : str
        Name of the model to create
    **kwargs : dict
        Additional parameters for the model
        
    Returns:
    --------
    object
        Initialized model
    """
    model_name = model_name.lower()
    
    if model_name == 'rf' or model_name == 'random_forest':
        return RandomForestRegressor(
            n_estimators=kwargs.get('n_estimators', 100),
            max_depth=kwargs.get('max_depth', None),
            min_samples_split=kwargs.get('min_samples_split', 2),
            random_state=kwargs.get('random_state', 42)
        )
    
    elif model_name == 'gb' or model_name == 'gradient_boosting':
        return GradientBoostingRegressor(
            n_estimators=kwargs.get('n_estimators', 100),
            learning_rate=kwargs.get('learning_rate', 0.1),
            max_depth=kwargs.get('max_depth', 3),
            random_state=kwargs.get('random_state', 42)
        )
    
    elif model_name == 'svm' or model_name == 'svr':
        return SVR(
            kernel=kwargs.get('kernel', 'rbf'),
            C=kwargs.get('C', 1.0),
            gamma=kwargs.get('gamma', 'scale'),
            epsilon=kwargs.get('epsilon', 0.1)
        )
    
    elif model_name == 'mlp' or model_name == 'neural_network':
        return MLPRegressor(
            hidden_layer_sizes=kwargs.get('hidden_layer_sizes', (100, 50)),
            activation=kwargs.get('activation', 'relu'),
            solver=kwargs.get('solver', 'adam'),
            alpha=kwargs.get('alpha', 0.0001),
            learning_rate=kwargs.get('learning_rate', 'adaptive'),
            max_iter=kwargs.get('max_iter', 200),
            random_state=kwargs.get('random_state', 42)
        )
    
    elif model_name == 'ensemble':
        # Create an ensemble of models
        ensemble = EnsembleRegressor()
        
        # Add default models if none specified
        if 'models' not in kwargs:
            ensemble.add_model(RandomForestRegressor(n_estimators=100, random_state=42))
            ensemble.add_model(GradientBoostingRegressor(n_estimators=100, random_state=42))
            ensemble.add_model(SVR(kernel='rbf', C=10))
        else:
            for model in kwargs['models']:
                ensemble.add_model(model)
        
        return ensemble
    
    elif model_name == 'hybrid_cnn_rnn':
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for this model.")
        
        return HybridCNNRNN(
            input_shape=kwargs.get('input_shape', (10, 5)),
            learning_rate=kwargs.get('learning_rate', 0.001)
        )
    
    elif model_name == 'bilstm_attention':
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for this model.")
        
        return BiLSTMAttention(
            input_shape=kwargs.get('input_shape', (10, 5)),
            learning_rate=kwargs.get('learning_rate', 0.001)
        )
    
    elif model_name == 'explainable_gb':
        return ExplainableGradientBoosting(
            n_estimators=kwargs.get('n_estimators', 100),
            learning_rate=kwargs.get('learning_rate', 0.1),
            max_depth=kwargs.get('max_depth', 5),
            random_state=kwargs.get('random_state', 42)
        )
    
    else:
        raise ValueError(f"Unknown model name: {model_name}")


# Example usage
if __name__ == "__main__":
    # Generate sample data for demonstration
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    
    # Generate synthetic data
    X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train an ensemble model
    ensemble = create_model_factory('ensemble')
    ensemble.fit(X_train, y_train)
    
    # Make predictions
    y_pred = ensemble.predict(X_test)
    
    # Evaluate
    from sklearn.metrics import mean_squared_error, r2_score
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Ensemble Model Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"R²: {r2:.4f}")
    
    # Try creating an explainable model
    try:
        explainable_model = create_model_factory('explainable_gb')
        explainable_model.fit(X_train, y_train)
        explainable_model.setup_explainer(X_train)
        print("Explainable model created successfully")
    except ImportError:
        print("SHAP not available, skipping explainable model")