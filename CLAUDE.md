# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a clinical prediction model project that implements machine learning for diabetes prediction using Python 3.13.5. The project analyzes patient clinical data (glucose, blood pressure, BMI, etc.) to predict diabetes outcomes using various ML models. The main script provides a complete end-to-end ML pipeline with automated reporting and visualization.

## Key Commands

### Running the Analysis
```bash
python clinical_prediction_demo.py
```
This executes the complete ML pipeline including data loading, model training, evaluation, and report generation.

### Dependencies
Install dependencies with:
```bash
pip install -r requirements.txt
```

Required packages:
- pandas, numpy for data manipulation
- scikit-learn for ML models and metrics
- matplotlib, seaborn for visualization
- joblib for model persistence

## Architecture

The project follows a single-file pipeline architecture in `clinical_prediction_demo.py`:

1. **Data Processing**: Loads and preprocesses patient data from `data.csv`
2. **Model Training**: Trains multiple ML models (Logistic Regression, Random Forest) with performance comparison
3. **Visualization**: Generates ROC curves, feature importance plots, and confusion matrices in the `results/` directory
4. **Report Generation**: Creates comprehensive analysis reports with model metrics and clinical recommendations
5. **Model Persistence**: Saves the best performing model as `results/best_model.pkl`

## Data Structure

- **Input**: `data.csv` - Patient clinical data with features like glucose, blood pressure, BMI, age, etc.
- **Features**: 8 clinical predictors (PatientID is excluded from modeling)
- **Target**: Binary outcome variable (1=diabetes, 0=healthy)
- **Output**: Model performance metrics, visualizations, and saved model file

## Output Artifacts

All outputs are automatically saved in the `results/` directory (created if it doesn't exist):
- `roc_curve.png` - ROC curves comparing model performance with AUC scores
- `feature_importance.png` - Feature importance ranking from Random Forest model
- `confusion_matrix.png` - Confusion matrix visualization for best performing model
- `analysis_report.txt` - Comprehensive analysis summary with clinical recommendations and model metrics
- `best_model.pkl` - Serialized best performing model for deployment and reuse

## Model Evaluation

The project uses AUC-ROC as the primary metric for model selection, with accuracy as a secondary metric. Random Forest typically performs best due to its ability to capture non-linear relationships in clinical data. The pipeline automatically identifies the best model based on AUC score and uses it for all visualizations and recommendations.

## Development Notes

- The code uses Chinese language for output messages and visualizations
- Error handling includes data file validation and graceful failure messages
- All plots are saved with high DPI (300) for publication quality
- The script creates the results directory automatically if it doesn't exist
- Random state is set to 42 for reproducible results