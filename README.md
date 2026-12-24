# 🎓 Student Performance Prediction Using Machine Learning

A Machine Learning project that predicts students' final mathematics grades using personal, family, educational, and lifestyle information.

**Built with Python, Scikit-learn, Random Forest Regression and Streamlit.**

## 🚀 Project Overview

This project predicts students' final mathematics grades (G3) using 30 input features.

Previous examination grades (G1 and G2) are excluded from model inputs to predict student performance without relying on earlier exam results.

## 🖥️ Application Screenshots

### Home Page
![Home Page](screenshots/home.png)

### Student Grade Prediction
![Prediction](screenshots/prediction.png)

### Model Performance Dashboard
![Dashboard](screenshots/dashboard.png)

### Prediction History
![History](screenshots/history.png)

## 📊 Dataset Information

- Dataset: UCI Student Performance Dataset
- Subject: Mathematics
- Total Records: 395
- Original Columns: 33
- Input Features: 30
- Target Variable: G3 (Final Grade)

G1 and G2 are excluded from model inputs.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## ⚙️ Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Categorical Encoding
6. Train-Test Split
7. Model Training
8. Five-Fold Cross-Validation
9. Model Evaluation
10. Model Saving
11. Streamlit Application

## 🤖 Model Performance

**Algorithm:** Random Forest Regressor

| Evaluation Metric | Result |
|---|---:|
| Cross-Validation MAE | 2.9676 |
| Test MAE | 3.1050 |
| Test MSE | 15.0008 |
| Test RMSE | 3.8731 |
| Test R² Score | 0.2684 |
| Baseline MAE | 3.6459 |

The final model performs better than the baseline model.

## ✨ Application Features

- Interactive student information form
- Final grade prediction
- Performance level classification
- Grade visualization
- Prediction history
- Model performance dashboard
- Input validation

## 📁 Project Structure

```text
Student-Performance-Prediction/
│
├── app.py
├── student_performance_model.pkl
├── student_performance_pipeline.pkl
├── model_columns.pkl
│
├── src/
│   ├── explore_data.py
│   ├── train_model.py
│   ├── predict_student.py
│   └── input_practice.py
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   ├── dashboard.png
│   └── history.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dineshnani1098-coder/Student-Performance-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Student-Performance-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📌 Dataset Setup

The original dataset CSV is not included in this repository.

To run the training scripts, obtain the UCI Student Performance dataset and place the mathematics CSV file at:

```text
data/student-mat.csv
```

The saved model files are included, so you can run the application without retraining the model.

## ⚠️ Limitations

- The dataset contains only 395 student records.
- The model has modest predictive performance.
- Predictions are estimates and may differ from actual examination results.
- Predictions should not be used as the sole basis for important academic decisions.

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Improve model performance.
- Increase dataset size.
- Add interactive visualizations.
- Deploy the application online.

## 👨‍💻 Author

**Dinesh**

B.Tech – Computer Science and Engineering

Machine Learning Project | 2026

---

⭐ If you find this project interesting, consider giving the repository a star!

