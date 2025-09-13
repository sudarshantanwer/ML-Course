#!/usr/bin/env python3
"""
Data Generator
Generate various types of sample datasets for machine learning experiments.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import (
    make_classification, make_regression, make_blobs, make_circles, 
    make_moons, make_s_curve, make_swiss_roll
)
from sklearn.preprocessing import StandardScaler
import os

class DataGenerator:
    """Generate various types of datasets for ML experiments."""
    
    def __init__(self, random_state=42):
        """
        Initialize the data generator.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_classification_data(self, n_samples=1000, n_features=10, 
                                   n_informative=5, n_redundant=2, 
                                   n_classes=2, class_sep=1.0):
        """
        Generate classification dataset.
        
        Args:
            n_samples (int): Number of samples
            n_features (int): Total number of features
            n_informative (int): Number of informative features
            n_redundant (int): Number of redundant features
            n_classes (int): Number of classes
            class_sep (float): Class separation factor
            
        Returns:
            pd.DataFrame: Generated dataset
        """
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_classes=n_classes,
            class_sep=class_sep,
            random_state=self.random_state
        )
        
        # Create feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        return df
    
    def generate_regression_data(self, n_samples=1000, n_features=10, 
                               n_informative=5, noise=0.1, bias=0.0):
        """
        Generate regression dataset.
        
        Args:
            n_samples (int): Number of samples
            n_features (int): Number of features
            n_informative (int): Number of informative features
            noise (float): Standard deviation of noise
            bias (float): Bias term
            
        Returns:
            pd.DataFrame: Generated dataset
        """
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            noise=noise,
            bias=bias,
            random_state=self.random_state
        )
        
        # Create feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        return df
    
    def generate_clustering_data(self, n_samples=300, centers=4, 
                               n_features=2, cluster_std=1.0):
        """
        Generate clustering dataset.
        
        Args:
            n_samples (int): Number of samples
            centers (int): Number of cluster centers
            n_features (int): Number of features
            cluster_std (float): Standard deviation of clusters
            
        Returns:
            pd.DataFrame: Generated dataset
        """
        X, y = make_blobs(
            n_samples=n_samples,
            centers=centers,
            n_features=n_features,
            cluster_std=cluster_std,
            random_state=self.random_state
        )
        
        # Create feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['cluster'] = y
        
        return df
    
    def generate_nonlinear_data(self, dataset_type='circles', n_samples=300, noise=0.1):
        """
        Generate non-linear datasets.
        
        Args:
            dataset_type (str): 'circles', 'moons', 's_curve', or 'swiss_roll'
            n_samples (int): Number of samples
            noise (float): Noise level
            
        Returns:
            pd.DataFrame: Generated dataset
        """
        if dataset_type == 'circles':
            X, y = make_circles(n_samples=n_samples, noise=noise, 
                              random_state=self.random_state)
            feature_names = ['x', 'y']
            
        elif dataset_type == 'moons':
            X, y = make_moons(n_samples=n_samples, noise=noise, 
                            random_state=self.random_state)
            feature_names = ['x', 'y']
            
        elif dataset_type == 's_curve':
            X, y = make_s_curve(n_samples=n_samples, noise=noise, 
                              random_state=self.random_state)
            feature_names = ['x', 'y', 'z']
            
        elif dataset_type == 'swiss_roll':
            X, y = make_swiss_roll(n_samples=n_samples, noise=noise, 
                                 random_state=self.random_state)
            feature_names = ['x', 'y', 'z']
            
        else:
            raise ValueError("dataset_type must be 'circles', 'moons', 's_curve', or 'swiss_roll'")
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        if dataset_type in ['circles', 'moons']:
            df['target'] = y
        else:
            df['color'] = y  # For manifold learning datasets
        
        return df
    
    def generate_time_series_data(self, n_samples=1000, trend=0.01, 
                                seasonality=True, noise=0.1):
        """
        Generate time series data.
        
        Args:
            n_samples (int): Number of time points
            trend (float): Linear trend coefficient
            seasonality (bool): Include seasonal component
            noise (float): Noise level
            
        Returns:
            pd.DataFrame: Generated time series
        """
        # Create time index
        dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
        
        # Generate base signal
        t = np.arange(n_samples)
        
        # Trend component
        trend_component = trend * t
        
        # Seasonal component
        if seasonality:
            seasonal_component = 2 * np.sin(2 * np.pi * t / 365.25)  # Yearly seasonality
            seasonal_component += np.sin(2 * np.pi * t / 30.44)      # Monthly seasonality
        else:
            seasonal_component = 0
        
        # Noise component
        noise_component = np.random.normal(0, noise, n_samples)
        
        # Combine components
        values = 10 + trend_component + seasonal_component + noise_component
        
        # Create DataFrame
        df = pd.DataFrame({
            'date': dates,
            'value': values,
            'trend': trend_component,
            'seasonal': seasonal_component if seasonality else 0,
            'noise': noise_component
        })
        
        return df
    
    def generate_imbalanced_data(self, n_samples=1000, imbalance_ratio=0.1, 
                               n_features=10):
        """
        Generate imbalanced classification dataset.
        
        Args:
            n_samples (int): Total number of samples
            imbalance_ratio (float): Ratio of minority class (0.1 = 10% minority)
            n_features (int): Number of features
            
        Returns:
            pd.DataFrame: Generated imbalanced dataset
        """
        # Calculate samples per class
        n_minority = int(n_samples * imbalance_ratio)
        n_majority = n_samples - n_minority
        
        # Generate majority class
        X_majority = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features),
            size=n_majority
        )
        y_majority = np.zeros(n_majority)
        
        # Generate minority class (shifted distribution)
        X_minority = np.random.multivariate_normal(
            mean=np.ones(n_features) * 2,
            cov=np.eye(n_features) * 0.5,
            size=n_minority
        )
        y_minority = np.ones(n_minority)
        
        # Combine data
        X = np.vstack([X_majority, X_minority])
        y = np.hstack([y_majority, y_minority])
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Create DataFrame
        feature_names = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y.astype(int)
        
        return df
    
    def add_missing_values(self, df, missing_rate=0.1, columns=None):
        """
        Add missing values to a dataset.
        
        Args:
            df (pd.DataFrame): Input dataset
            missing_rate (float): Proportion of missing values
            columns (list): Columns to add missing values to (None for all)
            
        Returns:
            pd.DataFrame: Dataset with missing values
        """
        df_missing = df.copy()
        
        if columns is None:
            columns = df.columns[:-1]  # Exclude target column
        
        for col in columns:
            n_missing = int(len(df) * missing_rate)
            missing_indices = np.random.choice(df.index, n_missing, replace=False)
            df_missing.loc[missing_indices, col] = np.nan
        
        return df_missing
    
    def save_dataset(self, df, filename, directory='data'):
        """
        Save dataset to CSV file.
        
        Args:
            df (pd.DataFrame): Dataset to save
            filename (str): Name of the file (without extension)
            directory (str): Directory to save the file
        """
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        filepath = os.path.join(directory, f"{filename}.csv")
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
        print(f"Shape: {df.shape}")
        
    def visualize_2d_data(self, df, x_col=None, y_col=None, color_col=None, 
                         title="2D Data Visualization"):
        """
        Visualize 2D dataset.
        
        Args:
            df (pd.DataFrame): Dataset to visualize
            x_col (str): X-axis column name
            y_col (str): Y-axis column name
            color_col (str): Column for color coding
            title (str): Plot title
        """
        # Auto-detect columns if not specified
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if x_col is None:
            x_col = numeric_cols[0]
        if y_col is None:
            y_col = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]
        if color_col is None and len(df.columns) > 2:
            color_col = df.columns[-1]  # Usually the target column
        
        plt.figure(figsize=(10, 8))
        
        if color_col and color_col in df.columns:
            scatter = plt.scatter(df[x_col], df[y_col], c=df[color_col], 
                                cmap='viridis', alpha=0.7)
            plt.colorbar(scatter, label=color_col)
        else:
            plt.scatter(df[x_col], df[y_col], alpha=0.7)
        
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

def main():
    """Demonstrate data generation capabilities."""
    print("Data Generator - Sample Datasets")
    print("="*50)
    
    generator = DataGenerator(random_state=42)
    
    # 1. Classification dataset
    print("\n1. Generating Classification Dataset...")
    clf_data = generator.generate_classification_data(n_samples=500, n_classes=3)
    print(f"Shape: {clf_data.shape}")
    print(f"Classes: {clf_data['target'].value_counts().to_dict()}")
    generator.save_dataset(clf_data, "classification_sample")
    
    # 2. Regression dataset
    print("\n2. Generating Regression Dataset...")
    reg_data = generator.generate_regression_data(n_samples=500, noise=0.2)
    print(f"Shape: {reg_data.shape}")
    print(f"Target range: [{reg_data['target'].min():.2f}, {reg_data['target'].max():.2f}]")
    generator.save_dataset(reg_data, "regression_sample")
    
    # 3. Clustering dataset
    print("\n3. Generating Clustering Dataset...")
    cluster_data = generator.generate_clustering_data(n_samples=300, centers=4)
    print(f"Shape: {cluster_data.shape}")
    generator.save_dataset(cluster_data, "clustering_sample")
    generator.visualize_2d_data(cluster_data, color_col='cluster', 
                               title="Clustering Dataset")
    
    # 4. Non-linear datasets
    print("\n4. Generating Non-linear Datasets...")
    for dataset_type in ['circles', 'moons']:
        nonlinear_data = generator.generate_nonlinear_data(dataset_type, n_samples=300)
        print(f"{dataset_type.title()} dataset shape: {nonlinear_data.shape}")
        generator.save_dataset(nonlinear_data, f"{dataset_type}_sample")
        generator.visualize_2d_data(nonlinear_data, color_col='target',
                                   title=f"{dataset_type.title()} Dataset")
    
    # 5. Time series dataset
    print("\n5. Generating Time Series Dataset...")
    ts_data = generator.generate_time_series_data(n_samples=365*2)  # 2 years
    print(f"Shape: {ts_data.shape}")
    generator.save_dataset(ts_data, "timeseries_sample")
    
    # Plot time series
    plt.figure(figsize=(12, 6))
    plt.plot(ts_data['date'], ts_data['value'], alpha=0.8, label='Observed')
    plt.plot(ts_data['date'], ts_data['trend'] + 10, '--', label='Trend')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.title('Generated Time Series Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 6. Imbalanced dataset
    print("\n6. Generating Imbalanced Dataset...")
    imbalanced_data = generator.generate_imbalanced_data(
        n_samples=1000, imbalance_ratio=0.05  # 5% minority class
    )
    print(f"Shape: {imbalanced_data.shape}")
    print(f"Class distribution: {imbalanced_data['target'].value_counts().to_dict()}")
    generator.save_dataset(imbalanced_data, "imbalanced_sample")
    
    # 7. Dataset with missing values
    print("\n7. Adding Missing Values to Classification Dataset...")
    missing_data = generator.add_missing_values(clf_data, missing_rate=0.15)
    print(f"Missing values per column:")
    print(missing_data.isnull().sum())
    generator.save_dataset(missing_data, "classification_with_missing")
    
    print("\n" + "="*50)
    print("All sample datasets generated successfully!")
    print("Check the 'data' directory for CSV files.")

if __name__ == "__main__":
    main()
