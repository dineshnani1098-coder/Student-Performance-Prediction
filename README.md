# Student Performance Prediction Using Machine Learning

## Project Overview

Student Performance Prediction is a Machine Learning project that predicts students' final mathematics grades based on personal, family, educational, and lifestyle information.

The project uses a Random Forest Regression algorithm and a Streamlit web application to generate predictions interactively.

## Problem Statement

Academic performance can be influenced by several factors, including study time, family support, previous failures, absences, and lifestyle.

This project aims to estimate students' final mathematics grades using these factors without using their previous examination grades.

## Dataset

- Dataset: UCI Student Performance Dataset
- Subject: Mathematics
- Total Records: 395
- Original Columns: 33
- Input Features: 30
- Target Variable: G3 (Final Grade)

The G1 and G2 examination grades are excluded from model inputs.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Selection
5. Categorical Encoding
6. Train-Test Split
7. Model Training
8. Cross-Validation
9. Model Evaluation
10. Model Deployment

## Machine Learning Algorithm

**Random Forest Regressor**

A Scikit-learn Pipeline combines categorical preprocessing and Random Forest regression.

Five-fold cross-validation is used to evaluate model stability on the training data.

## Model Performance

| Metric | Result |
|---|---:|
| Cross-Validation MAE | 2.9676 |
| Test MAE | 3.1050 |
| Test RMSE | 3.8731 |
| Test R² Score | 0.2684 |
| Baseline MAE | 3.6459 |

The final Random Forest model performs better than the baseline model on the held-out test set.

## Application Features

- Interactive student information form
- Final grade prediction
- Performance classification
- Grade visualization
- Prediction history
- Model performance dashboard

## Project Structure

```text
Student-Performance-Prediction/
│
├── app.py
├── student_performance_pipeline.pkl
├── student_performance_model.pkl
├── model_columns.pkl
│
├── data/
│   └── student-mat.csv
│
├── src/
│   ├── explore_data.py
│   ├── train_model.py
│   └── predict_student.py
│
├── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project

```bash
cd Student-Performance-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Limitations

- The dataset contains only 395 student records.
- Predictions are estimates and may differ from actual examination results.
- The model has modest predictive performance.
- The model should not be used as the sole basis for important academic decisions.

## Future Improvements

- Increase dataset size.
- Experiment with additional regression algorithms.
- Improve prediction accuracy.
- Add interactive data visualizations.
- Deploy the application online.

## Author

**Dinesh**

B.Tech Computer Science and Engineering

Machine Learning Project — 2026