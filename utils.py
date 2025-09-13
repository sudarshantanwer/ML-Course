#!/usr/bin/env python3
"""
ML Utilities
Common utility functions for machine learning projects.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve, validation_curve
import joblib
import os

def save_model(model, filename, directory='models'):
    """
    Save a trained model to disk.
    
    Args:
        model: Trained scikit-learn model
        filename (str): Name of the file (without extension)
        directory (str): Directory to save the model
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    filepath = os.path.join(directory, f"{filename}.joblib")
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")

def load_model(filename, directory='models'):
    """
    Load a saved model from disk.
    
    Args:
        filename (str): Name of the file (without extension)
        directory (str): Directory containing the model
        
    Returns:
        Loaded model
    """
    filepath = os.path.join(directory, f"{filename}.joblib")
    if os.path.exists(filepath):
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model
    else:
        raise FileNotFoundError(f"Model file not found: {filepath}")

def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve"):
    """
    Plot ROC curve for binary classification.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        title (str): Plot title
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_precision_recall_curve(y_true, y_pred_proba, title="Precision-Recall Curve"):
    """
    Plot Precision-Recall curve for binary classification.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        title (str): Plot title
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'PR curve (AUC = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_learning_curve(estimator, X, y, title="Learning Curve", cv=5, 
                       train_sizes=np.linspace(0.1, 1.0, 10)):
    """
    Plot learning curve to diagnose bias/variance.
    
    Args:
        estimator: ML model
        X: Features
        y: Target
        title (str): Plot title
        cv (int): Cross-validation folds
        train_sizes: Training set sizes to evaluate
    """
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, train_sizes=train_sizes, 
        scoring='accuracy', n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='blue')
    
    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Cross-validation score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                     alpha=0.1, color='red')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('Accuracy Score')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_validation_curve(estimator, X, y, param_name, param_range, 
                         title="Validation Curve", cv=5, scoring='accuracy'):
    """
    Plot validation curve for hyperparameter tuning.
    
    Args:
        estimator: ML model
        X: Features
        y: Target
        param_name (str): Parameter name to vary
        param_range: Range of parameter values
        title (str): Plot title
        cv (int): Cross-validation folds
        scoring (str): Scoring metric
    """
    train_scores, val_scores = validation_curve(
        estimator, X, y, param_name=param_name, param_range=param_range,
        cv=cv, scoring=scoring, n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.semilogx(param_range, train_mean, 'o-', color='blue', label='Training score')
    plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='blue')
    
    plt.semilogx(param_range, val_mean, 'o-', color='red', label='Cross-validation score')
    plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, 
                     alpha=0.1, color='red')
    
    plt.xlabel(param_name)
    plt.ylabel(f'{scoring.title()} Score')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def detect_outliers(df, columns=None, method='iqr', threshold=1.5):
    """
    Detect outliers in the dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): Columns to check for outliers (None for all numeric)
        method (str): 'iqr' or 'zscore'
        threshold (float): Threshold for outlier detection
        
    Returns:
        pd.DataFrame: Boolean dataframe indicating outliers
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    outliers = pd.DataFrame(index=df.index)
    
    for col in columns:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers[col] = (df[col] < lower_bound) | (df[col] > upper_bound)
        
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers[col] = z_scores > threshold
    
    return outliers

def plot_feature_distributions(df, columns=None, figsize=(15, 10)):
    """
    Plot distributions of features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): Columns to plot (None for all numeric)
        figsize (tuple): Figure size
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    n_cols = min(4, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for i, col in enumerate(columns):
        if i < len(axes):
            df[col].hist(bins=30, ax=axes[i], alpha=0.7)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
    
    # Hide unused subplots
    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def create_polynomial_features(X, degree=2):
    """
    Create polynomial features.
    
    Args:
        X (np.array or pd.DataFrame): Input features
        degree (int): Polynomial degree
        
    Returns:
        np.array: Polynomial features
    """
    from sklearn.preprocessing import PolynomialFeatures
    
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X)
    
    print(f"Original features: {X.shape[1]}")
    print(f"Polynomial features (degree {degree}): {X_poly.shape[1]}")
    
    return X_poly, poly

def calculate_metrics_summary(y_true, y_pred, task_type='classification'):
    """
    Calculate and return a summary of metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        task_type (str): 'classification' or 'regression'
        
    Returns:
        dict: Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        mean_squared_error, mean_absolute_error, r2_score
    )
    
    metrics = {}
    
    if task_type == 'classification':
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')
    
    elif task_type == 'regression':
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2'] = r2_score(y_true, y_pred)
    
    return metrics

def print_metrics_summary(metrics):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics (dict): Dictionary of metrics
    """
    print("\n" + "="*40)
    print("METRICS SUMMARY")
    print("="*40)
    
    for metric, value in metrics.items():
        print(f"{metric.upper():<15}: {value:.4f}")

# Example usage functions
def example_outlier_detection():
    """Example of outlier detection."""
    # Generate sample data with outliers
    np.random.seed(42)
    data = np.random.normal(0, 1, 1000)
    data = np.append(data, [5, -5, 6, -6])  # Add outliers
    
    df = pd.DataFrame({'feature': data})
    outliers = detect_outliers(df, method='iqr')
    
    print(f"Number of outliers detected: {outliers['feature'].sum()}")
    print(f"Outlier indices: {df[outliers['feature']].index.tolist()}")

def example_feature_engineering():
    """Example of feature engineering."""
    from sklearn.datasets import make_regression
    
    # Generate sample data
    X, y = make_regression(n_samples=100, n_features=3, random_state=42)
    
    # Create polynomial features
    X_poly, poly_transformer = create_polynomial_features(X, degree=2)
    
    print("Original feature shape:", X.shape)
    print("Polynomial feature shape:", X_poly.shape)

if __name__ == "__main__":
    print("ML Utilities - Example Usage")
    print("="*40)
    
    print("\n1. Outlier Detection Example:")
    example_outlier_detection()
    
    print("\n2. Feature Engineering Example:")
    example_feature_engineering()
