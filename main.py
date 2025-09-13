#!/usr/bin/env python3
"""
Machine Learning Boilerplate
A comprehensive template for ML projects with data loading, preprocessing, 
model training, and evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)
from sklearn.datasets import make_classification, make_regression
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class MLPipeline:
    """A comprehensive ML pipeline for classification and regression tasks."""
    
    def __init__(self, task_type='classification'):
        """
        Initialize the ML pipeline.
        
        Args:
            task_type (str): Either 'classification' or 'regression'
        """
        self.task_type = task_type
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self, data_path=None, generate_sample=True):
        """
        Load data from file or generate sample data.
        
        Args:
            data_path (str): Path to CSV file
            generate_sample (bool): Generate sample data if no path provided
        """
        if data_path:
            print(f"Loading data from {data_path}...")
            self.data = pd.read_csv(data_path)
        elif generate_sample:
            print("Generating sample data...")
            if self.task_type == 'classification':
                X, y = make_classification(
                    n_samples=1000, n_features=10, n_informative=5,
                    n_redundant=2, n_clusters_per_class=1, random_state=42
                )
                feature_names = [f'feature_{i}' for i in range(X.shape[1])]
                self.data = pd.DataFrame(X, columns=feature_names)
                self.data['target'] = y
            else:  # regression
                X, y = make_regression(
                    n_samples=1000, n_features=10, noise=0.1, random_state=42
                )
                feature_names = [f'feature_{i}' for i in range(X.shape[1])]
                self.data = pd.DataFrame(X, columns=feature_names)
                self.data['target'] = y
        
        print(f"Data shape: {self.data.shape}")
        print("\nFirst few rows:")
        print(self.data.head())
        
    def explore_data(self):
        """Perform exploratory data analysis."""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic info
        print("\nDataset Info:")
        print(f"Shape: {self.data.shape}")
        print(f"Memory usage: {self.data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data types
        print("\nData Types:")
        print(self.data.dtypes)
        
        # Missing values
        print("\nMissing Values:")
        missing = self.data.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found!")
        
        # Statistical summary
        print("\nStatistical Summary:")
        print(self.data.describe())
        
        # Correlation matrix for numeric columns
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 8))
            correlation_matrix = self.data[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            plt.show()
        
        # Target distribution
        if 'target' in self.data.columns:
            plt.figure(figsize=(10, 6))
            if self.task_type == 'classification':
                self.data['target'].value_counts().plot(kind='bar')
                plt.title('Target Class Distribution')
                plt.xlabel('Class')
                plt.ylabel('Count')
            else:
                plt.hist(self.data['target'], bins=30, alpha=0.7)
                plt.title('Target Distribution')
                plt.xlabel('Target Value')
                plt.ylabel('Frequency')
            plt.tight_layout()
            plt.show()
    
    def preprocess_data(self, target_column='target', test_size=0.2):
        """
        Preprocess the data for ML.
        
        Args:
            target_column (str): Name of the target column
            test_size (float): Proportion of data for testing
        """
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Separate features and target
        X = self.data.drop(columns=[target_column])
        y = self.data[target_column]
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"Encoding categorical columns: {list(categorical_cols)}")
            for col in categorical_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if self.task_type == 'classification' else None
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set size: {self.X_train.shape[0]}")
        print(f"Test set size: {self.X_test.shape[0]}")
        print(f"Number of features: {self.X_train.shape[1]}")
        
    def train_models(self):
        """Train multiple models and compare their performance."""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        if self.task_type == 'classification':
            models = {
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
                'SVM': SVC(random_state=42)
            }
        else:
            models = {
                'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'Linear Regression': LinearRegression(),
                'SVR': SVR()
            }
        
        self.model_scores = {}
        self.trained_models = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(self.X_train_scaled, self.y_train)
            self.trained_models[name] = model
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train_scaled, self.y_train, 
                cv=5, scoring='accuracy' if self.task_type == 'classification' else 'r2'
            )
            
            self.model_scores[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"Cross-validation score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(self.model_scores.keys(), key=lambda k: self.model_scores[k]['cv_mean'])
        self.model = self.trained_models[best_model_name]
        print(f"\nBest model: {best_model_name}")
        
    def evaluate_model(self):
        """Evaluate the best model on test data."""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Make predictions
        y_pred = self.model.predict(self.X_test_scaled)
        
        if self.task_type == 'classification':
            # Classification metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            print(f"Test Accuracy: {accuracy:.4f}")
            
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.show()
            
        else:
            # Regression metrics
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            print(f"Test R² Score: {r2:.4f}")
            print(f"Mean Squared Error: {mse:.4f}")
            print(f"Root Mean Squared Error: {rmse:.4f}")
            print(f"Mean Absolute Error: {mae:.4f}")
            
            # Prediction vs Actual plot
            plt.figure(figsize=(10, 6))
            plt.scatter(self.y_test, y_pred, alpha=0.6)
            plt.plot([self.y_test.min(), self.y_test.max()], 
                    [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
            plt.xlabel('Actual Values')
            plt.ylabel('Predicted Values')
            plt.title('Actual vs Predicted Values')
            plt.tight_layout()
            plt.show()
    
    def feature_importance(self):
        """Display feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            print("\n" + "="*50)
            print("FEATURE IMPORTANCE")
            print("="*50)
            
            feature_names = [f'feature_{i}' for i in range(len(self.model.feature_importances_))]
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(importance_df.head(10))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            sns.barplot(data=importance_df.head(10), x='importance', y='feature')
            plt.title('Top 10 Feature Importances')
            plt.tight_layout()
            plt.show()

def main():
    """Main function to run the ML pipeline."""
    print("Machine Learning Boilerplate")
    print("="*50)
    
    # Example usage for classification
    print("\n🔍 CLASSIFICATION EXAMPLE")
    print("-" * 30)
    
    # Initialize pipeline
    clf_pipeline = MLPipeline(task_type='classification')
    
    # Load or generate data
    clf_pipeline.load_data(generate_sample=True)
    
    # Explore data
    clf_pipeline.explore_data()
    
    # Preprocess data
    clf_pipeline.preprocess_data()
    
    # Train models
    clf_pipeline.train_models()
    
    # Evaluate model
    clf_pipeline.evaluate_model()
    
    # Feature importance
    clf_pipeline.feature_importance()
    
    print("\n" + "="*70)
    
    # Example usage for regression
    print("\n📈 REGRESSION EXAMPLE")
    print("-" * 30)
    
    # Initialize pipeline
    reg_pipeline = MLPipeline(task_type='regression')
    
    # Load or generate data
    reg_pipeline.load_data(generate_sample=True)
    
    # Explore data
    reg_pipeline.explore_data()
    
    # Preprocess data
    reg_pipeline.preprocess_data()
    
    # Train models
    reg_pipeline.train_models()
    
    # Evaluate model
    reg_pipeline.evaluate_model()
    
    # Feature importance
    reg_pipeline.feature_importance()

if __name__ == "__main__":
    main()
