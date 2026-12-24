# 🎓 Student Performance Prediction Using Machine Learning

A Machine Learning project that predicts students' final mathematics grades using personal, family, educational, and lifestyle information.

Built using **Python, Scikit-learn, Random Forest Regression, and Streamlit**.

## 🚀 Project Overview

This project predicts a student's final mathematics grade (G3) based on 30 input features.

The model deliberately excludes the previous examination grades (G1 and G2), allowing predictions without relying on earlier exam results.

## ✨ Application Screenshots

### Home Page
![Home Page](screenshots/home.png)

### Student Prediction
![Prediction Page](screenshots/prediction.png)

### Model Performance Dashboard
![Dashboard](screenshots/dashboard.png)

### Prediction History
![Prediction History](screenshots/history.png)

## 📊 Dataset Information

- Dataset: UCI Student Performance Dataset
- Subject: Mathematics
- Total Records: 395
- Original Columns: 33
- Input Features: 30
- Target Variable: G3 (Final Grade)

**Note:** G1 and G2 are excluded from model training to avoid using previous examination grades as input features.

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

The final model uses a Scikit-learn preprocessing pipeline.

| Evaluation Metric | Result |
|---|---:|
| Cross-Validation MAE | 2.9676 |
| Test MAE | 3.1050 |
| Test MSE | 15.0008 |
| Test RMSE | 3.8731 |
| Test R² Score | 0.2684 |
| Baseline MAE | 3.6459 |

The Random Forest model performs better than the mean-prediction baseline.

## 🌟 Application Features

- Interactive student information form
- Final mathematics grade prediction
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

Windows:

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

The dataset CSV is excluded from this repository.

To run the training scripts:

1. Obtain the UCI Student Performance dataset.
2. Place the mathematics dataset inside a folder named `data`.
3. Name the file `student-mat.csv`.

Expected path:

```text
data/student-mat.csv
```

The saved model files are already included, so you can run the Streamlit application without retraining the model.

## ⚠️ Limitations

- The dataset contains only 395 student records.
- The model has modest predictive performance.
- Predictions are estimates and may differ from actual examination results.
- The application should not be used as the sole basis for important academic decisions.

## 🔮 Future Improvements

- Experiment with additional machine learning algorithms.
- Improve model performance.
- Increase dataset size.
- Add more interactive visualizations.
- Deploy the application online.

## 👨‍💻 Author

**Dinesh**

B.Tech – Computer Science and Engineering

Machine Learning Project | 2026

---

⭐ If you find this project interesting, consider giving the repository a star!