# Diabetes Prediction Using Machine Learning

A Machine Learning project focused on predicting diabetes using the Pima Indians Diabetes Dataset. This project explores data analysis, preprocessing, model training, evaluation, and feature importance analysis using Python and Scikit-learn.

## Project Overview

The objective of this project is to build and compare machine learning classification models to predict diabetes outcomes based on medical diagnostic measurements.

Two classification algorithms were implemented:

- Logistic Regression
- Random Forest Classifier

The models were evaluated using different classification metrics, and the best-performing model was selected based on its F1 Score.

## Dataset

**Dataset:** Pima Indians Diabetes Dataset

**Source:** [Kaggle – Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

The dataset contains eight input features and one target variable.

| Feature | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skinfold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Target variable (0 = No Diabetes, 1 = Diabetes) |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## Project Workflow

1. Importing required libraries
2. Loading and exploring the dataset
3. Data cleaning and preprocessing
4. Exploratory Data Analysis (EDA)
5. Data visualization
6. Splitting data into training and testing sets
7. Building Logistic Regression and Random Forest models
8. Evaluating model performance
9. Comparing classification results
10. Selecting the best-performing model
11. Saving and loading the trained model using Joblib
12. Analyzing Random Forest feature importance

## Machine Learning Models

### 1. Logistic Regression

Logistic Regression was implemented as a classification model using a pipeline with StandardScaler for feature scaling.

### 2. Random Forest Classifier

Random Forest was implemented using 100 decision trees. It combines predictions from multiple decision trees to produce the final classification.

### Best Model Selection

The best-performing model was selected based on the highest F1 Score.

**Selected Model: Random Forest Classifier**

- Algorithm: Random Forest
- Number of Trees: 100
- Model Saving: Joblib
- Saved Model: `diabetes_model.pkl`

## Random Forest Feature Importance

Feature importance analysis was performed to understand which input features contributed most to the Random Forest model's predictions.

### Feature Importance Results

| Feature | Importance |
|---|---:|
| Insulin | 35.84% |
| Glucose | 17.40% |
| SkinThickness | 13.86% |
| BMI | 9.02% |
| Age | 7.29% |
| DiabetesPedigreeFunction | 7.16% |
| BloodPressure | 4.81% |
| Pregnancies | 4.63% |

### Visualization

![Random Forest Feature Importance](images/random_forest_feature_importance.png)

The analysis shows that Insulin has the highest feature importance, followed by Glucose and SkinThickness.

*Note: Feature importance represents the model's relative use of input features. It does not establish medical causation.*

## Model Evaluation

Both models were evaluated using the following classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- ROC Curve

The F1 Score was used as the selection criterion for identifying the best-performing model.

## Saved Model

The selected Random Forest model was saved using Joblib.

```python
import joblib

joblib.dump(best_model, "diabetes_model.pkl")
```

To load the saved model:

```python
model = joblib.load("diabetes_model.pkl")
```

The saved model contains the trained Random Forest classifier with 100 decision trees.

## Repository Structure

```text
diabetes-prediction-model/
│
├── images/
│   └── random_forest_feature_importance.png
│   ├── diabetes_outcome_distribution.png
│   ├── feature_distributions.png
│   ├── roc_curve_comparison.png
│   └── model_performance_comparison.png
│
├── models/
│   └── diabetes_model.pkl
│
├── diabetes_prediction_model.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

*Note: The `models/` directory and saved model file should be included after uploading the generated model artifact to GitHub.*

## Future Improvements

- Experiment with additional classification algorithms.
- Perform cross-validation and hyperparameter tuning.
- Improve model performance through feature engineering.
- Apply SHAP for more detailed model interpretation.
- Develop a simple web application for model predictions.

## Disclaimer

This project is developed for educational and learning purposes only. It is not a medical diagnosis system and should not be used as a substitute for professional medical advice or clinical evaluation.
