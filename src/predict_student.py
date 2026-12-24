import pandas as pd
import joblib


# ==========================================
# 1. NUMERICAL INPUT VALIDATION
# ==========================================

def get_valid_integer(prompt, minimum, maximum=None):

    while True:

        try:
            value = int(input(prompt))

            if value < minimum:
                print(f"Enter a value greater than or equal to {minimum}.")

            elif maximum is not None and value > maximum:
                print(f"Enter a value less than or equal to {maximum}.")

            else:
                return value

        except ValueError:
            print("Invalid input! Please enter a whole number.")


# ==========================================
# 2. CATEGORICAL INPUT VALIDATION
# ==========================================

def get_valid_category(prompt, valid_values):

    while True:

        value = input(prompt).strip().lower()

        if value in valid_values:
            return value

        print("Invalid input! Choose from:", valid_values)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("student_performance_model.pkl")

model_columns = joblib.load("model_columns.pkl")

print("Model Loaded Successfully!")


# ==========================================
# 4. COLLECT STUDENT DETAILS
# ==========================================

print("\nEnter Student Details")
print("======================")


student_data = {

    # Categorical Features

    "school": get_valid_category("School (GP/MS): ", ["gp", "ms"]),
    "sex": get_valid_category("Gender (M/F): ", ["m", "f"]),

    "age": get_valid_integer("Age: ", 15, 22),

    "address": get_valid_category("Address (U/R): ", ["u", "r"]),
    "famsize": get_valid_category("Family Size (LE3/GT3): ", ["le3", "gt3"]),
    "Pstatus": get_valid_category("Parent Status (T/A): ", ["t", "a"]),

    # Parents' Education

    "Medu": get_valid_integer("Mother's Education (0-4): ", 0, 4),
    "Fedu": get_valid_integer("Father's Education (0-4): ", 0, 4),

    # Parents' Jobs

    "Mjob": get_valid_category(
        "Mother's Job: ",
        ["teacher", "health", "services", "at_home", "other"]
    ),

    "Fjob": get_valid_category(
        "Father's Job: ",
        ["teacher", "health", "services", "at_home", "other"]
    ),

    # Other Categorical Features

    "reason": get_valid_category(
        "Reason for choosing school: ",
        ["course", "home", "reputation", "other"]
    ),

    "guardian": get_valid_category(
        "Guardian (mother/father/other): ",
        ["mother", "father", "other"]
    ),

    # Numerical Features

    "traveltime": get_valid_integer("Travel Time (1-4): ", 1, 4),
    "studytime": get_valid_integer("Study Time (1-4): ", 1, 4),
    "failures": get_valid_integer("Past Failures (0-3): ", 0, 3),

    # Categorical Features

    "schoolsup": get_valid_category("School Support (yes/no): ", ["yes", "no"]),
    "famsup": get_valid_category("Family Support (yes/no): ", ["yes", "no"]),
    "paid": get_valid_category("Extra Classes (yes/no): ", ["yes", "no"]),
    "activities": get_valid_category("Extra Activities (yes/no): ", ["yes", "no"]),
    "nursery": get_valid_category("Attended Nursery (yes/no): ", ["yes", "no"]),
    "higher": get_valid_category("Wants Higher Education (yes/no): ", ["yes", "no"]),
    "internet": get_valid_category("Internet Access (yes/no): ", ["yes", "no"]),
    "romantic": get_valid_category("In a Relationship (yes/no): ", ["yes", "no"]),

    # Numerical Features

    "famrel": get_valid_integer("Family Relationship (1-5): ", 1, 5),
    "freetime": get_valid_integer("Free Time (1-5): ", 1, 5),
    "goout": get_valid_integer("Going Out (1-5): ", 1, 5),
    "Dalc": get_valid_integer("Workday Alcohol Consumption (1-5): ", 1, 5),
    "Walc": get_valid_integer("Weekend Alcohol Consumption (1-5): ", 1, 5),
    "health": get_valid_integer("Health (1-5): ", 1, 5),
    "absences": get_valid_integer("Number of Absences: ", 0)

}

print("\nStudent Details Collected Successfully!")


# ==========================================
# 5. CONVERT INTO DATAFRAME
# ==========================================

student_df = pd.DataFrame([student_data])


# ==========================================
# 6. ONE-HOT ENCODING
# ==========================================

categorical_columns = [

    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian", "schoolsup",
    "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic"

]

student_encoded = student_df.drop(
    columns=categorical_columns
).copy()

for column in categorical_columns:

    if column in ["school", "sex", "address", "famsize", "Pstatus"]:
        encoded_column = f"{column}_{student_data[column].upper()}"

    else:
        encoded_column = f"{column}_{student_data[column].lower()}"

    if encoded_column in model_columns:

        student_encoded[encoded_column] = 1



# ==========================================
# 7. ALIGN FEATURES
# ==========================================

student_encoded = student_encoded.reindex(
    columns=model_columns,
    fill_value=0
)



# ==========================================
# 8. PREDICT FINAL GRADE
# ==========================================

prediction = model.predict(student_encoded)[0]

# Determine performance level
if prediction < 10:
    performance = "Low"
elif prediction < 14:
    performance = "Moderate"
elif prediction < 17:
    performance = "Good"
else:
    performance = "Excellent"

# Display prediction
print("\n================================")
print("STUDENT PERFORMANCE PREDICTION")
print("================================")
print(f"Predicted Final Grade: {prediction:.2f} / 20")
print(f"Performance Level: {performance}")
print("--------------------------------")
print("Note: This is an estimated grade.")
print("Actual results may vary.")
print("Model MAE: Approximately 3.08 points")
print("================================")


