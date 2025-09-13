# Machine Learning Course Boilerplate

A comprehensive Python boilerplate for machine learning projects, designed to help you quickly start experimenting with ML algorithms and techniques.

## 🚀 Features

- **Complete ML Pipeline**: Data loading, preprocessing, model training, and evaluation
- **Multiple Algorithms**: Support for classification and regression tasks
- **Data Generation**: Built-in tools to generate various types of sample datasets
- **Visualization**: Comprehensive plotting and analysis tools
- **Utility Functions**: Common ML utilities like model saving/loading, outlier detection, etc.
- **Best Practices**: Clean, modular code following ML best practices

## 📁 Project Structure

```
ML Course/
├── main.py              # Main ML pipeline script
├── utils.py             # Utility functions for ML tasks
├── data_generator.py    # Generate sample datasets
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── data/               # Generated datasets (created automatically)
└── models/             # Saved models (created automatically)
```

## 🛠️ Setup

### 1. Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

### 2. Run the Main Script

```bash
# Run the complete ML pipeline with sample data
python main.py
```

### 3. Generate Custom Datasets

```bash
# Generate various types of sample datasets
python data_generator.py
```

## 📊 What's Included

### Main Pipeline (`main.py`)

The main script provides a complete ML pipeline with:

- **Data Loading**: Load from CSV files or generate sample data
- **Exploratory Data Analysis**: Statistical summaries, correlations, visualizations
- **Data Preprocessing**: Scaling, encoding, train/test splitting
- **Model Training**: Multiple algorithms with cross-validation
- **Model Evaluation**: Comprehensive metrics and visualizations
- **Feature Importance**: Analysis of feature contributions

**Supported Algorithms:**
- **Classification**: Random Forest, Logistic Regression, SVM
- **Regression**: Random Forest, Linear Regression, SVR

### Utility Functions (`utils.py`)

Essential ML utilities including:

- **Model Management**: Save/load trained models
- **Visualization**: ROC curves, precision-recall curves, learning curves
- **Data Analysis**: Outlier detection, feature distributions
- **Feature Engineering**: Polynomial features, scaling
- **Metrics**: Comprehensive evaluation metrics

### Data Generator (`data_generator.py`)

Generate various types of datasets for experimentation:

- **Classification Data**: Multi-class problems with configurable complexity
- **Regression Data**: Continuous target variables with noise
- **Clustering Data**: Blob-like clusters for unsupervised learning
- **Non-linear Data**: Circles, moons, S-curves, Swiss rolls
- **Time Series Data**: Trend + seasonality + noise
- **Imbalanced Data**: Datasets with class imbalance
- **Missing Data**: Datasets with missing values

## 🎯 Quick Start Examples

### Example 1: Basic Classification

```python
from main import MLPipeline

# Initialize pipeline for classification
pipeline = MLPipeline(task_type='classification')

# Load or generate data
pipeline.load_data(generate_sample=True)

# Run complete pipeline
pipeline.explore_data()
pipeline.preprocess_data()
pipeline.train_models()
pipeline.evaluate_model()
pipeline.feature_importance()
```

### Example 2: Custom Dataset

```python
from data_generator import DataGenerator

# Create data generator
generator = DataGenerator(random_state=42)

# Generate imbalanced classification data
data = generator.generate_imbalanced_data(
    n_samples=1000, 
    imbalance_ratio=0.1
)

# Save to file
generator.save_dataset(data, "my_custom_dataset")

# Use with pipeline
pipeline = MLPipeline(task_type='classification')
pipeline.load_data(data_path="data/my_custom_dataset.csv")
```

### Example 3: Model Utilities

```python
from utils import save_model, load_model, plot_roc_curve

# After training a model
save_model(trained_model, "my_best_model")

# Later, load the model
loaded_model = load_model("my_best_model")

# Plot ROC curve for binary classification
y_pred_proba = model.predict_proba(X_test)[:, 1]
plot_roc_curve(y_test, y_pred_proba)
```

## 📈 Sample Outputs

When you run the main script, you'll get:

1. **Data Exploration**:
   - Dataset statistics and info
   - Correlation heatmaps
   - Target distribution plots

2. **Model Training**:
   - Cross-validation scores for multiple algorithms
   - Best model selection

3. **Model Evaluation**:
   - **Classification**: Accuracy, precision, recall, F1-score, confusion matrix
   - **Regression**: R², MSE, RMSE, MAE, prediction plots

4. **Feature Analysis**:
   - Feature importance rankings
   - Feature importance plots

## 🔧 Customization

### Adding New Algorithms

To add new algorithms, modify the `train_models()` method in `main.py`:

```python
# For classification
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(random_state=42),
    'Your New Model': YourNewClassifier()  # Add here
}
```

### Custom Data Loading

To load your own data, ensure it's in CSV format with:
- Features in columns
- Target variable in a column named 'target'
- No missing values (or handle them in preprocessing)

```python
pipeline = MLPipeline(task_type='classification')
pipeline.load_data(data_path="path/to/your/data.csv")
```

### Hyperparameter Tuning

Use the utility functions for hyperparameter optimization:

```python
from utils import plot_validation_curve
from sklearn.ensemble import RandomForestClassifier

# Example: Tune n_estimators for Random Forest
model = RandomForestClassifier(random_state=42)
param_range = [10, 50, 100, 200, 500]

plot_validation_curve(
    model, X_train, y_train,
    param_name='n_estimators',
    param_range=param_range
)
```

## 📚 Learning Resources

This boilerplate is designed to help you learn ML concepts:

1. **Start with `main.py`** to understand the complete ML workflow
2. **Explore `data_generator.py`** to understand different types of ML problems
3. **Use `utils.py`** to dive deeper into model evaluation and analysis
4. **Experiment** with different datasets and algorithms

## 🤝 Contributing

Feel free to extend this boilerplate with:
- Additional algorithms (XGBoost, LightGBM, Neural Networks)
- More data preprocessing techniques
- Advanced visualization functions
- Deep learning pipelines
- Time series analysis tools

## 📝 Notes

- All random operations use `random_state=42` for reproducibility
- Models and datasets are automatically saved in respective directories
- The code includes extensive comments and docstrings for learning
- Visualizations use seaborn style for better aesthetics

## 🐛 Troubleshooting

**Common Issues:**

1. **Import Errors**: Make sure all dependencies are installed via `pip install -r requirements.txt`
2. **Memory Issues**: Reduce dataset size in data generation functions
3. **Plotting Issues**: Ensure you have a display available for matplotlib

**Performance Tips:**
- Use `n_jobs=-1` in sklearn functions for parallel processing
- Consider using `joblib` for model persistence with large models
- Use `StandardScaler` for algorithms sensitive to feature scales

---

Happy Machine Learning! 🤖✨
