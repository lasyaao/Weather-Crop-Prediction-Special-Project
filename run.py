"""
Run script for Weather Crop Prediction System
---------------------------------------------
This script provides a command-line interface to run the Weather Crop Prediction System.
"""

import argparse
import pandas as pd
from app import WeatherCropPredictionApp


def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description='Weather Crop Prediction System')
    
    # Data source arguments
    data_group = parser.add_argument_group('Data Source')
    data_group.add_argument('--data-source', type=str, default='synthetic',
                          choices=['synthetic', 'csv', 'excel'],
                          help='Source of data (default: synthetic)')
    data_group.add_argument('--filepath', type=str,
                          help='Path to data file (for CSV or Excel)')
    data_group.add_argument('--sheet-name', type=str, default='0',
                          help='Sheet name (for Excel, default: 0)')
    data_group.add_argument('--target-column', type=str,
                          help='Name of target column')
    data_group.add_argument('--n-samples', type=int, default=1000,
                          help='Number of samples for synthetic data (default: 1000)')
    
    # Model arguments
    model_group = parser.add_argument_group('Models')
    model_group.add_argument('--models', type=str, nargs='+',
                           default=['random_forest', 'gradient_boosting', 'ensemble'],
                           help='Models to train (default: random_forest gradient_boosting ensemble)')
    
    # Run mode arguments
    mode_group = parser.add_argument_group('Run Mode')
    mode_group.add_argument('--demo', action='store_true',
                          help='Run in demo mode')
    mode_group.add_argument('--predict', action='store_true',
                          help='Make predictions with trained models')
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_arguments()
    
    # Create application
    app = WeatherCropPredictionApp()
    
    if args.demo:
        # Run in demo mode
        app.run_demo()
    else:
        # Load data
        data_kwargs = {}
        
        if args.data_source in ['csv', 'excel']:
            if not args.filepath:
                print("Error: --filepath is required for CSV or Excel data source")
                return
            
            data_kwargs['filepath'] = args.filepath
            
            if args.target_column:
                data_kwargs['target_column'] = args.target_column
            
            if args.data_source == 'excel' and args.sheet_name:
                try:
                    # Try to convert to integer
                    sheet_name = int(args.sheet_name)
                except ValueError:
                    # Use as string
                    sheet_name = args.sheet_name
                
                data_kwargs['sheet_name'] = sheet_name
        
        elif args.data_source == 'synthetic':
            data_kwargs['n_samples'] = args.n_samples
        
        app.load_data(data_source=args.data_source, **data_kwargs)
        
        # Add models
        for model_name in args.models:
            app.add_model(model_name)
        
        # Train and evaluate models
        app.train_models()
        app.evaluate_models()
        
        if args.predict:
            # Make predictions with new data
            # In a real application, you would load new data here
            # For demonstration, we'll create some sample data
            print("\nMaking predictions with sample data...")
            
            sample_data = pd.DataFrame({
                'temperature': [28.5, 22.1, 30.2],
                'rainfall': [45.2, 120.5, 10.1],
                'humidity': [65.0, 80.2, 40.5],
                'sunshine': [7.5, 4.2, 9.8],
                'soil_moisture': [38.0, 60.5, 25.3]
            })
            
            predictions = app.predict(sample_data)
            
            print("\nPredictions:")
            for i, pred in enumerate(predictions):
                print(f"Sample {i+1}: Predicted Yield = {pred:.2f}")


if __name__ == "__main__":
    main()