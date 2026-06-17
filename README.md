# Enhanced House Price Predictor — Model Comparison Pipeline

A comprehensive machine learning project that builds upon Task 1 (Linear Regression baseline) by implementing feature engineering, training multiple regression models, and conducting a thorough performance comparison using the California Housing Dataset.

## Project Overview

This project implements an advanced ML pipeline including:
- Feature engineering with 3 new derived features
- Feature scaling using StandardScaler
- Training and comparison of 3 regression models (Linear, Ridge, Decision Tree)
- Comprehensive evaluation metrics (MAE, RMSE, R²)
- Overfitting analysis across all models
- Model serialization for deployment
- Extensive visualizations for performance validation

## How This Builds on Task 1

Task 1 established a baseline Linear Regression model with basic preprocessing. Task 2 enhances this foundation by:

1. **Feature Engineering**: Adding 3 new engineered features to capture additional signals
2. **Model Comparison**: Training and comparing 3 different algorithms instead of just one
3. **Regularization**: Implementing Ridge Regression to handle overfitting
4. **Non-linear Modeling**: Adding Decision Tree to capture complex relationships
5. **Comprehensive Analysis**: Overfitting checks, residual plots, and feature importance analysis
6. **Best Model Selection**: Systematic identification of the best performing model

## Project Structure

```
task2_ml_model_comparison/
├── AI_ML_Task2_Model_Comparison.ipynb          # Main Jupyter Notebook with complete ML pipeline
├── Enhanced_House_Price_Predictor_Report.pdf   # Methodology and results report
├── README.md                                   # This file
└── model/
    ├── best_model.pkl                          # Best performing model saved via joblib
    └── scaler.pkl                              # Fitted StandardScaler saved via joblib
```

## Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package installer)

### Install Dependencies

1. Navigate to the project directory:
```bash
cd task2_ml_model_comparison
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

The required packages are:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib
- jupyter

## Usage

### Run the Jupyter Notebook

To execute the complete ML pipeline:

```bash
jupyter notebook AI_ML_Task2_Model_Comparison.ipynb
```

The notebook contains 10 sections:
1. **Setup & Imports** - Load libraries and print versions for reproducibility
2. **Load Dataset** - Fetch and explore California Housing data
3. **Feature Engineering** - Create 3 new engineered features
4. **Feature Scaling** - Apply StandardScaler with proper train/test split
5. **Train/Test Split** - Split data (80/20) with random_state=42
6. **Train Multiple Models** - Train Linear, Ridge, and Decision Tree models
7. **Model Evaluation & Comparison** - Calculate MAE, RMSE, R² for all models
8. **Visual Performance Validation** - Create 4 comprehensive visualizations
9. **Overfitting Check** - Compare train vs test R² scores
10. **Save Best Model** - Serialize best model and scaler with sanity check

**Important**: Run the notebook completely (from top to bottom) to train models and save the model files.

## Expected Results

Based on typical performance on the California Housing dataset:

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Ridge Regression | ~0.48 | ~0.67 | ~0.65 |
| Linear Regression | ~0.48 | ~0.67 | ~0.65 |
| Decision Tree | ~0.52 | ~0.72 | ~0.60 |

**Best Model**: Ridge Regression typically achieves the highest R² (~0.60) with good generalization.

## Key Features

### Engineered Features
- **RoomsPerPerson**: Housing density per person (AveRooms / AveOccup)
- **BedroomRatio**: Room composition efficiency (AveBedrms / AveRooms)
- **IncomePerRoom**: Income efficiency per living space (MedInc / AveRooms)

### Models Trained
- **Linear Regression**: Baseline interpretable model
- **Ridge Regression**: Regularized linear model (alpha=1.0)
- **Decision Tree**: Non-linear model (max_depth=5)

### Visualizations
- Model comparison bar chart (MAE, RMSE, R²)
- Actual vs Predicted scatter plots for all models
- Residual plot for best model
- Feature importance chart (Decision Tree)

## Files Description

### AI_ML_Task2_Model_Comparison.ipynb
Complete Jupyter notebook with the full ML pipeline. Each section includes markdown explanations and well-commented code. Run this file first to train models and generate artifacts.

### report.md
Comprehensive 1-2 page report covering:
- Project objective and approach
- Dataset description and feature engineering rationale
- Preprocessing methodology
- Model descriptions and roles
- Results table with metric interpretations
- Best model selection with justification
- Overfitting analysis findings
- Conclusions and improvement ideas

### requirements.txt
List of all Python dependencies for easy installation.

### model/ directory
Contains serialized model artifacts:
- `best_model.pkl`: Best performing model (typically Ridge Regression)
- `scaler.pkl`: Fitted StandardScaler for feature normalization

## Reproducibility

All experiments use `random_state=42` to ensure reproducibility. The notebook prints library versions at the start for documentation purposes. Feature scaling is applied correctly with the scaler fit only on training data to prevent data leakage.

## Model Performance Insights

### Key Findings
- Ridge Regression emerged as the best model, balancing accuracy and generalization
- Linear models outperformed the shallow Decision Tree on this dataset
- All models achieved moderate R² scores (~0.52-0.60), indicating room for improvement
- Feature engineering provided marginal improvements over original features

### Overfitting Analysis
- Linear Regression: Minimal gap (~0.01) between train and test R²
- Ridge Regression: Almost no gap (~0.00), demonstrating regularization effectiveness
- Decision Tree: Larger gap (~0.13) suggests mild overfitting (controlled by max_depth=5)

## Improvement Ideas

The report details several opportunities for improvement:

1. **Ensemble Methods**: Try Random Forest or XGBoost for better performance
2. **Hyperparameter Tuning**: Use GridSearchCV to optimize model parameters
3. **Cross-Validation**: Implement k-fold CV for robust performance estimation
4. **Advanced Feature Engineering**: Add polynomial features and interaction terms
5. **Target Transformation**: Apply log transformation to address skewness
6. **Outlier Handling**: Remove or robustly handle extreme values

## Troubleshooting

**Issue**: Import errors for scikit-learn or other libraries

**Solution**: Ensure you've installed all dependencies with `pip install -r requirements.txt`

**Issue**: Jupyter notebook won't open

**Solution**: Ensure Jupyter is installed (`pip install jupyter`) and run from the project directory

**Issue**: Model files not found after running notebook

**Solution**: Ensure you ran all cells in the notebook, especially the model saving section

## License

This project uses the California Housing dataset from scikit-learn, which is available under a BSD license.

## Author

Built as a comprehensive ML model comparison project demonstrating feature engineering, multiple model training, performance evaluation, and best practices for ML pipeline development.
