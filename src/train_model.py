# ============================================
# STUDENT PERFORMANCE PREDICTION
# FINAL MODEL TRAINING
# ============================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================
# 1. LOAD DATASET
# ============================================

df = pd.read_csv("data/student-mat.csv", sep=";")

print("Dataset Shape:", df.shape)


# ============================================
# 2. SELECT FEATURES AND TARGET
# ============================================

# Exclude G1 and G2 to predict final grade
# using student information only.

X = df.drop(columns=["G1", "G2", "G3"])
y = df["G3"]


# ============================================
# 3. DEFINE COLUMN TYPES
# ============================================

categorical_features = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic"
]

numerical_features = [
    "age", "Medu", "Fedu", "traveltime", "studytime",
    "failures", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences"
]


# ============================================
# 4. TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ============================================
# 5. PREPROCESSING
# ============================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore"
            ),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# ============================================
# 6. CREATE RANDOM FOREST PIPELINE
# ============================================

final_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        )
    ]
)


# ============================================
# 7. 5-FOLD CROSS VALIDATION
# ============================================

print("\n5-FOLD CROSS VALIDATION")
print("=======================")

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    final_model,
    X_train,
    y_train,
    cv=kfold,
    scoring="neg_mean_absolute_error"
)

cv_mae = -cv_scores

print("Fold MAE Scores:", np.round(cv_mae, 4))
print("Average CV MAE:", round(cv_mae.mean(), 4))
print("Standard Deviation:", round(cv_mae.std(), 4))


# ============================================
# 8. TRAIN FINAL MODEL
# ============================================

print("\nTRAINING FINAL MODEL")
print("====================")

final_model.fit(X_train, y_train)

print("Model Training Completed!")


# ============================================
# 9. TEST SET EVALUATION
# ============================================

y_pred = final_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nFINAL MODEL PERFORMANCE")
print("=======================")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


# ============================================
# 10. BASELINE COMPARISON
# ============================================

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

print("\nBASELINE COMPARISON")
print("===================")

print("Baseline MAE:", round(baseline_mae, 4))
print("Random Forest MAE:", round(mae, 4))

if mae < baseline_mae:
    print("Random Forest performs better than baseline.")
else:
    print("Baseline performs better than Random Forest.")


# ============================================
# 11. SAVE FINAL MODEL
# ============================================

joblib.dump(
    final_model,
    "student_performance_pipeline.pkl"
)

print("\nFINAL MODEL SAVED SUCCESSFULLY!")
print("File: student_performance_pipeline.pkl")


# ============================================
# 12. FINAL SUMMARY
# ============================================

print("\nPROJECT MODEL TRAINING COMPLETED")
print("================================")

print("Dataset Records:", len(df))
print("Original Features:", X.shape[1])
print("Target Variable: G3")
print("Cross Validation MAE:", round(cv_mae.mean(), 4))
print("Test MAE:", round(mae, 4))
print("Test RMSE:", round(rmse, 4))
print("Test R2 Score:", round(r2, 4))
