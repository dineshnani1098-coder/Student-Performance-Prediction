import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #101827;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

h1 {
    color: #60A5FA;
    font-weight: 800;
}

h2, h3 {
    color: #E2E8F0;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.6rem 1.5rem;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD FINAL PIPELINE
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("student_performance_pipeline.pkl")


model = load_model()


# ==========================================
# 4. INITIALIZE SESSION STATE
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.title("🎓 Student Performance Prediction")

st.markdown(
    "##### AI-powered academic performance analysis"
)

st.caption(
    "Machine Learning Project | Random Forest Regression"
)

st.divider()


# ==========================================
# 6. STUDENT INFORMATION FORM
# ==========================================

st.header("📝 Enter Student Details")

with st.form("student_form"):

    name = st.text_input("Student Name")

    # PERSONAL INFORMATION

    st.subheader("👤 Personal Information")

    col1, col2 = st.columns(2)

    with col1:

        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["M", "F"])

        age = st.number_input(
            "Age", min_value=15, max_value=22, value=17
        )

        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent Status", ["T", "A"])

    with col2:

        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])

        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        reason = st.selectbox(
            "Reason for Choosing School",
            ["course", "home", "reputation", "other"]
        )

        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    st.divider()

    # EDUCATION INFORMATION

    st.subheader("📚 Education Information")

    col3, col4 = st.columns(2)

    with col3:

        traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
        studytime = st.selectbox("Study Time", [1, 2, 3, 4])
        failures = st.selectbox("Past Failures", [0, 1, 2, 3])

        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Classes", ["yes", "no"])
        activities = st.selectbox("Extra Activities", ["yes", "no"])

    with col4:

        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("In a Relationship", ["yes", "no"])

    st.divider()

    # LIFESTYLE INFORMATION

    st.subheader("🏠 Lifestyle Information")

    col5, col6 = st.columns(2)

    with col5:

        famrel = st.selectbox("Family Relationship", [1, 2, 3, 4, 5])
        freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5])
        goout = st.selectbox("Going Out", [1, 2, 3, 4, 5])

        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            value=2
        )

    with col6:

        Dalc = st.selectbox(
            "Workday Alcohol Consumption", [1, 2, 3, 4, 5]
        )

        Walc = st.selectbox(
            "Weekend Alcohol Consumption", [1, 2, 3, 4, 5]
        )

        health = st.selectbox("Health", [1, 2, 3, 4, 5])

    st.divider()

    submitted = st.form_submit_button(
        "🚀 Predict Final Grade",
        use_container_width=True
    )


# ==========================================
# 7. MACHINE LEARNING PREDICTION
# ==========================================

if submitted:

    if not name.strip():

        st.warning("Please enter the student's name.")

    else:

        student_data = {

            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences

        }

        # Convert raw input into DataFrame.
        # Pipeline handles preprocessing automatically.

        student_df = pd.DataFrame([student_data])

        # PREDICTION

        prediction = float(model.predict(student_df)[0])

        # PERFORMANCE CLASSIFICATION

        if prediction < 10:
            performance = "Low"

        elif prediction < 14:
            performance = "Moderate"

        elif prediction < 17:
            performance = "Good"

        else:
            performance = "Excellent"

        # SAVE HISTORY

        st.session_state.prediction_history.append({

            "Student Name": name,
            "Predicted Grade": round(prediction, 2),
            "Performance": performance

        })

        # DISPLAY RESULTS

        st.divider()

        st.success("✅ Prediction Completed Successfully!")

        st.subheader(f"📊 Results for {name}")

        with st.expander("👤 View Student Information"):

            summary_col1, summary_col2 = st.columns(2)

            with summary_col1:

                st.write("**Name:**", name)
                st.write("**Age:**", age)
                st.write("**Gender:**", sex)
                st.write("**School:**", school)
                st.write("**Address:**", address)
                st.write("**Study Time:**", studytime)
                st.write("**Past Failures:**", failures)

            with summary_col2:

                st.write("**Mother's Education:**", Medu)
                st.write("**Father's Education:**", Fedu)
                st.write("**Family Support:**", famsup)
                st.write("**Internet Access:**", internet)
                st.write("**Absences:**", absences)
                st.write("**Family Relationship:**", famrel)

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Final Grade",
                f"{prediction:.2f} / 20"
            )

        with col2:

            st.metric(
                "Performance Level",
                performance
            )

        # GRADE VISUALIZATION

        st.write("### 📈 Grade Visualization")

        grade_percentage = max(
            0,
            min(100, prediction / 20 * 100)
        )

        st.progress(int(grade_percentage))

        st.caption(
            f"Predicted grade: {grade_percentage:.1f}% "
            "of the 20-point scale."
        )

        st.info(
            "This is an estimated grade. Actual results may vary. "
            "The final model's test MAE is approximately 3.11 points."
        )


# ==========================================
# 8. MODEL PERFORMANCE DASHBOARD
# ==========================================

st.divider()

st.header("📊 Model Performance Dashboard")

st.write(
    "Evaluation metrics from the final Random Forest "
    "pipeline on the held-out test dataset."
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric("Mean Absolute Error (MAE)", "3.105")

with col2:

    st.metric("Root Mean Squared Error (RMSE)", "3.873")

with col3:

    st.metric("R² Score", "0.268")

with st.expander("Understand Model Metrics"):

    st.write("""
    **MAE — 3.105**

    Predictions differ from actual grades by approximately
    3.11 points on average.

    **RMSE — 3.873**

    Measures prediction error while penalizing larger
    errors more heavily.

    **R² Score — 0.268**

    The model explains approximately 26.8% of the
    variation in grades in the test dataset.

    **5-Fold Cross-Validation MAE — 2.968**

    Average MAE across five validation folds on the
    training dataset.

    **Baseline MAE — 3.646**

    The final Random Forest model performs better than
    a model that always predicts the training-set average.
    """)


# ==========================================
# 9. PREDICTION HISTORY
# ==========================================

st.divider()

st.header("📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Prediction History"):

        st.session_state.prediction_history = []

        st.rerun()

else:

    st.info(
        "No predictions available yet. "
        "Submit student details to create prediction history."
    )


# ==========================================
# 10. ABOUT THE PROJECT
# ==========================================

st.divider()

st.header("🤖 About This Machine Learning Project")

st.write("""
This application uses a Random Forest Regression model
to predict students' final mathematics grades.

**Algorithm:** Random Forest Regressor

**Dataset:** UCI Student Performance Dataset

**Target Variable:** G3 (Final Grade)

**Input Features:** 30

**Evaluation:** MAE, RMSE, R² Score and 5-Fold Cross-Validation

The previous exam grades G1 and G2 were deliberately
excluded from the input features.

The application uses a Scikit-learn Pipeline to perform
categorical encoding and prediction automatically.
""")

st.warning(
    "This application is an educational ML project. "
    "Its predictions are estimates and should not be "
    "used as the sole basis for important academic decisions."
)


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Performance Prediction | "
    "Machine Learning Project | 2026"
)

st.caption(
    "Developed using Python, Pandas, "
    "Scikit-learn and Streamlit."
)