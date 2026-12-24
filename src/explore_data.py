# =====================================================
# STUDENT PERFORMANCE PREDICTION
# COMPLETE MODEL ANALYSIS AND IMPROVEMENT
# =====================================================


# =====================================================
# 1. IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 2. LOAD DATASET
# =====================================================

df = pd.read_csv("data/student-mat.csv", sep=";")

print("\nDATASET LOADED SUCCESSFULLY")
print("===========================")

print("Dataset Shape:", df.shape)

print("\nFirst Five Rows:")

print(df.head())


# =====================================================
# 3. DATASET INSPECTION
# =====================================================

print("\nDATASET INFORMATION")
print("===================")

print("\nColumns:")

print(df.columns)

print("\nDataset Information:")

df.info()

print("\nStatistical Description:")

print(df.describe())


# =====================================================
# 4. DATA CLEANING
# =====================================================

print("\nMISSING VALUES")
print("==============")

print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print("==============")

print(df.duplicated().sum())


# =====================================================
# 5. EXPLORATORY DATA ANALYSIS
# =====================================================

# Final Grade Distribution

plt.figure(figsize=(8, 5))

plt.hist(df["G3"], bins=15, edgecolor="black")

plt.title("Final Grade Distribution")

plt.xlabel("Final Grade")

plt.ylabel("Number of Students")

plt.show()


# Study Time vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("studytime")["G3"].mean().plot(kind="bar")

plt.title("Study Time vs Average Final Grade")

plt.xlabel("Study Time")

plt.ylabel("Average Final Grade")

plt.show()


# Failures vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("failures")["G3"].mean().plot(kind="bar")

plt.title("Past Failures vs Final Grade")

plt.xlabel("Past Failures")

plt.ylabel("Average Final Grade")

plt.show()


# Absences vs Final Grade

plt.figure(figsize=(8, 5))

plt.scatter(df["absences"], df["G3"])

plt.title("Absences vs Final Grade")

plt.xlabel("Absences")

plt.ylabel("Final Grade")

plt.show()


# Family Support vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("famsup")["G3"].mean().plot(kind="bar")

plt.title("Family Support vs Final Grade")

plt.xlabel("Family Support")

plt.ylabel("Average Final Grade")

plt.show()


# Internet Access vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("internet")["G3"].mean().plot(kind="bar")

plt.title("Internet Access vs Final Grade")

plt.xlabel("Internet Access")

plt.ylabel("Average Final Grade")

plt.show()


# Mother's Education vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("Medu")["G3"].mean().plot(kind="bar")

plt.title("Mother's Education vs Final Grade")

plt.xlabel("Mother's Education")

plt.ylabel("Average Final Grade")

plt.show()


# Father's Education vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("Fedu")["G3"].mean().plot(kind="bar")

plt.title("Father's Education vs Final Grade")

plt.xlabel("Father's Education")

plt.ylabel("Average Final Grade")

plt.show()


# Gender vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("sex")["G3"].mean().plot(kind="bar")

plt.title("Gender vs Final Grade")

plt.xlabel("Gender")

plt.ylabel("Average Final Grade")

plt.show()


# Age vs Final Grade

plt.figure(figsize=(8, 5))

df.groupby("age")["G3"].mean().plot(kind="bar")

plt.title("Age vs Final Grade")

plt.xlabel("Age")

plt.ylabel("Average Final Grade")

plt.show()


# =====================================================
# 6. CORRELATION ANALYSIS
# =====================================================

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print("\nCORRELATION WITH FINAL GRADE")
print("============================")

print(
    correlation["G3"].sort_values(ascending=False)
)


plt.figure(figsize=(12, 8))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.show()


# =====================================================
# 7. TARGET VARIABLE ANALYSIS
# =====================================================

print("\nTARGET VARIABLE ANALYSIS")
print("=========================")

print("\nFinal Grade Distribution:")

print(df["G3"].value_counts().sort_index())


# Students scoring zero

zero_students = df[df["G3"] == 0]

print("\nSTUDENTS SCORING ZERO")

print("Total:", len(zero_students))

print(
    "Percentage:",
    round(len(zero_students) / len(df) * 100, 2),
    "%"
)


# Compare zero and non-zero students

print("\nAVERAGE GRADE COMPARISON")

print(
    df.groupby(df["G3"] == 0)[
        ["age", "studytime", "failures", "absences"]
    ].mean()
)


# =====================================================
# 8. ZERO-GRADE STUDENT INVESTIGATION
# =====================================================

print("\nZERO-GRADE STUDENT INVESTIGATION")
print("================================")

print("\nEarlier Exam Grades:")

print(
    zero_students[["G1", "G2", "G3"]].head(15)
)


print("\nAVERAGE EXAM GRADES")

print(
    df.groupby(df["G3"] == 0)[
        ["G1", "G2", "G3"]
    ].mean()
)


print("\nG2 DISTRIBUTION")

print(
    zero_students["G2"].value_counts().sort_index()
)


print("\nG1 DISTRIBUTION")

print(
    zero_students["G1"].value_counts().sort_index()
)


print("\nABSENCE VALUES")

print(
    zero_students["absences"].value_counts().sort_index()
)


print("\nStudents With G2 Equal to Zero:")

print((zero_students["G2"] == 0).sum())


print("\nStudents With G2 Greater Than Zero:")

print((zero_students["G2"] > 0).sum())


# =====================================================
# 9. FEATURE SELECTION
# =====================================================

# G3 is our target.
# G1 and G2 are excluded to avoid target leakage.

y = df["G3"]

X = df.drop(columns=["G1", "G2", "G3"])


print("\nFEATURE SELECTION")
print("=================")

print("X Shape:", X.shape)

print("y Shape:", y.shape)

print("Input Features:", X.shape[1])


# =====================================================
# 10. CATEGORICAL ENCODING
# =====================================================

X_encoded = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)


print("\nENCODED DATASET")
print("===============")

print(X_encoded.head())

print("Encoded Shape:", X_encoded.shape)


# =====================================================
# 11. TRAIN-TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_encoded,

    y,

    test_size=0.2,

    random_state=42

)


print("\nTRAIN-TEST SPLIT")
print("================")

print("X_train:", X_train.shape)

print("X_test:", X_test.shape)

print("y_train:", y_train.shape)

print("y_test:", y_test.shape)


# =====================================================
# 12. FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


print("\nFEATURE SCALING COMPLETED")


# =====================================================
# 13. LINEAR REGRESSION
# =====================================================

lr_model = LinearRegression()

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)


lr_mae = mean_absolute_error(y_test, lr_pred)

lr_mse = mean_squared_error(y_test, lr_pred)

lr_rmse = np.sqrt(lr_mse)

lr_r2 = r2_score(y_test, lr_pred)


print("\nLINEAR REGRESSION RESULTS")
print("=========================")

print("MAE:", round(lr_mae, 4))

print("MSE:", round(lr_mse, 4))

print("RMSE:", round(lr_rmse, 4))

print("R2 Score:", round(lr_r2, 4))


# =====================================================
# 14. RANDOM FOREST REGRESSION
# =====================================================

rf_model = RandomForestRegressor(

    n_estimators=200,

    random_state=42

)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)


rf_mae = mean_absolute_error(y_test, rf_pred)

rf_mse = mean_squared_error(y_test, rf_pred)

rf_rmse = np.sqrt(rf_mse)

rf_r2 = r2_score(y_test, rf_pred)


print("\nRANDOM FOREST RESULTS")
print("=====================")

print("MAE:", round(rf_mae, 4))

print("MSE:", round(rf_mse, 4))

print("RMSE:", round(rf_rmse, 4))

print("R2 Score:", round(rf_r2, 4))


# =====================================================
# 15. GRADIENT BOOSTING REGRESSION
# =====================================================

gb_model = GradientBoostingRegressor(

    n_estimators=100,

    learning_rate=0.1,

    max_depth=3,

    random_state=42

)

# Train model

gb_model.fit(X_train, y_train)


# Predictions

gb_pred = gb_model.predict(X_test)


# Evaluation

gb_mae = mean_absolute_error(y_test, gb_pred)

gb_mse = mean_squared_error(y_test, gb_pred)

gb_rmse = np.sqrt(gb_mse)

gb_r2 = r2_score(y_test, gb_pred)


print("\nGRADIENT BOOSTING RESULTS")
print("=========================")

print("MAE:", round(gb_mae, 4))

print("MSE:", round(gb_mse, 4))

print("RMSE:", round(gb_rmse, 4))

print("R2 Score:", round(gb_r2, 4))


# =====================================================
# 16. MODEL PERFORMANCE COMPARISON
# =====================================================

model_comparison = pd.DataFrame({

    "Model": [

        "Linear Regression",

        "Random Forest",

        "Gradient Boosting"

    ],

    "MAE": [

        lr_mae,

        rf_mae,

        gb_mae

    ],

    "MSE": [

        lr_mse,

        rf_mse,

        gb_mse

    ],

    "RMSE": [

        lr_rmse,

        rf_rmse,

        gb_rmse

    ],

    "R2 Score": [

        lr_r2,

        rf_r2,

        gb_r2

    ]

})


print("\nMODEL PERFORMANCE COMPARISON")
print("============================")

print(
    model_comparison.round(4)
)


# =====================================================
# 17. FEATURE IMPORTANCE
# =====================================================

feature_importance = pd.DataFrame({

    "Feature": X_train.columns,

    "Importance": rf_model.feature_importances_

})


feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False

)


print("\nRANDOM FOREST FEATURE IMPORTANCE")
print("================================")

print(feature_importance.head(10))


plt.figure(figsize=(10, 6))

plt.barh(

    feature_importance["Feature"].head(10),

    feature_importance["Importance"].head(10)

)

plt.gca().invert_yaxis()

plt.title("Top 10 Important Features")

plt.xlabel("Importance")

plt.tight_layout()

plt.show()


# =====================================================
# 18. HYPERPARAMETER TUNING
# =====================================================

param_grid = {

    "n_estimators": [100, 200, 300, 400],

    "max_depth": [None, 10, 20, 30],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4],

    "max_features": [1.0, "sqrt", "log2"]

}


random_search = RandomizedSearchCV(

    estimator=RandomForestRegressor(random_state=42),

    param_distributions=param_grid,

    n_iter=30,

    cv=5,

    scoring="neg_mean_absolute_error",

    random_state=42,

    n_jobs=-1

)


random_search.fit(X_train, y_train)


print("\nHYPERPARAMETER TUNING RESULTS")
print("=============================")

print("Best Parameters:")

print(random_search.best_params_)


print("\nBest Cross-Validation MAE:")

print(round(-random_search.best_score_, 4))


# Evaluate tuned model

tuned_model = random_search.best_estimator_

tuned_pred = tuned_model.predict(X_test)


tuned_mae = mean_absolute_error(y_test, tuned_pred)

tuned_mse = mean_squared_error(y_test, tuned_pred)

tuned_rmse = np.sqrt(tuned_mse)

tuned_r2 = r2_score(y_test, tuned_pred)


print("\nTUNED RANDOM FOREST TEST RESULTS")
print("================================")

print("MAE:", round(tuned_mae, 4))

print("MSE:", round(tuned_mse, 4))

print("RMSE:", round(tuned_rmse, 4))

print("R2 Score:", round(tuned_r2, 4))


# =====================================================
# 19. BASELINE MODEL COMPARISON
# =====================================================

baseline_model = DummyRegressor(strategy="mean")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)


baseline_mae = mean_absolute_error(

    y_test,

    baseline_predictions

)


print("\nBASELINE VS RANDOM FOREST")
print("=========================")

print("Baseline MAE:", round(baseline_mae, 4))

print("Random Forest MAE:", round(rf_mae, 4))


if rf_mae < baseline_mae:

    print("\nRandom Forest performs better than the baseline.")

else:

    print("\nRandom Forest does not outperform the baseline.")


# =====================================================
# 20. PREDICTION ERROR ANALYSIS
# =====================================================

results = pd.DataFrame({

    "Dataset Row": X_test.index,

    "Actual Grade": y_test.values,

    "Predicted Grade": rf_pred,

    "Error": y_test.values - rf_pred

})


results["Absolute Error"] = results["Error"].abs()


print("\nPREDICTION RESULTS")
print("==================")

print(results.head(10))


# Largest prediction errors

largest_errors = results.sort_values(

    by="Absolute Error",

    ascending=False

).head(10)


print("\nLARGEST PREDICTION ERRORS")
print("=========================")

print(largest_errors)


# Investigate original student records

worst_indices = largest_errors["Dataset Row"]


print("\nSTUDENT DETAILS WITH LARGE ERRORS")
print("=================================")


print(

    df.loc[

        worst_indices,

        [

            "age",

            "studytime",

            "failures",

            "absences",

            "Medu",

            "Fedu",

            "G3"

        ]

    ]

)


# =====================================================
# 21. SAVE TRAINED MODEL
# =====================================================

# Continue using the original Random Forest model.
# We will not replace it until we evaluate all models.

joblib.dump(

    rf_model,

    "student_performance_model.pkl"

)


joblib.dump(

    X_train.columns.tolist(),

    "model_columns.pkl"

)


print("\nMODEL SAVED SUCCESSFULLY")
print("=========================")

print("Model: student_performance_model.pkl")

print("Columns: model_columns.pkl")


# =====================================================
# 22. FINAL PROJECT SUMMARY
# =====================================================

print("\nPROJECT EXECUTION COMPLETED")
print("============================")

print("Dataset Shape:", df.shape)

print("Original Features:", X.shape[1])

print("Encoded Features:", X_encoded.shape[1])

print("Baseline MAE:", round(baseline_mae, 4))

print("Linear Regression MAE:", round(lr_mae, 4))

print("Random Forest MAE:", round(rf_mae, 4))

print("Gradient Boosting MAE:", round(gb_mae, 4))

print("\nCURRENT SAVED MODEL: RANDOM FOREST")

print("\nAll analysis completed successfully!")