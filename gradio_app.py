import gradio as gr
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# =========================================================
# LOAD DATA
# =========================================================
scholars = pd.read_excel("scholars_5000.xlsx")
colleges = pd.read_excel("colleges_5000.xlsx")

print("✅ Datasets Loaded:")
print("Scholars:", scholars.shape, ", Colleges:", colleges.shape)

# =========================================================
# CLEAN DATA
# =========================================================
colleges = colleges.fillna({
    "Major": "Unknown Major",
    "Location": "Unknown Location",
    "Scholarship_Available": "No",
    "LastYear_Cutoff": colleges["LastYear_Cutoff"].median(),
    "Tuition_Fee_USD": colleges["Tuition_Fee_USD"].median(),
    "Ranking_US": colleges["Ranking_US"].median(),
    "Acceptance_Rate": colleges["Acceptance_Rate"].median(),
})

# Label Encoding
le_major = LabelEncoder()
le_location = LabelEncoder()
le_college = LabelEncoder()

colleges["Major_Code"] = le_major.fit_transform(colleges["Major"])
colleges["Location_Code"] = le_location.fit_transform(colleges["Location"])
colleges["Scholarship_Code"] = colleges["Scholarship_Available"].map({"Yes": 1, "No": 0})
colleges["College_Name_Code"] = le_college.fit_transform(colleges["College_Name"])

# =========================================================
# MODEL DATASET
# =========================================================
FEATURES = [
    "Major_Code",
    "Location_Code",
    "LastYear_Cutoff",
    "Tuition_Fee_USD",
    "Ranking_US",
    "Acceptance_Rate",
    "Scholarship_Code",
]

X = colleges[FEATURES]
y = colleges["College_Name_Code"]

# =========================================================
# TRAIN MODEL
# =========================================================
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=25,
    min_samples_split=4,
    random_state=42
)
model.fit(X, y)

print("✅ Model Trained Successfully!")

# =========================================================
# RECOMMENDATION FUNCTION (FILTER BY MAJOR)
# =========================================================
def recommend_colleges(gpa, last_year_marks, major, city, scholarship_needed):

    # Convert user input → encoded values
    major_code = le_major.transform([major])[0]
    loc_code = le_location.transform([city])[0]
    scholarship_flag = 1 if scholarship_needed == "Yes" else 0

    # User input row
    user_input = pd.DataFrame([[
        major_code,
        loc_code,
        last_year_marks,
        colleges["Tuition_Fee_USD"].median(),
        colleges["Ranking_US"].median(),
        colleges["Acceptance_Rate"].median(),
        scholarship_flag,
    ]], columns=FEATURES)

    # Predict probabilities
    probs = model.predict_proba(user_input)[0]

    # Top 10 by probability
    top10_idx = np.argsort(probs)[-20:][::-1]  # pick 20, filter later
    top10_codes = model.classes_[top10_idx]
    top10_names = le_college.inverse_transform(top10_codes)

    # Build table
    df = colleges[colleges["College_Name"].isin(top10_names)][[
        "College_Name", "Location", "Major",
        "LastYear_Cutoff", "Tuition_Fee_USD",
        "Ranking_US", "Acceptance_Rate",
        "Scholarship_Available"
    ]].drop_duplicates()

    # 🔥 FILTER: Show only selected major
    df = df[df["Major"] == major]

    # Take top 10 after filtering
    df = df.head(10)

    # Fallback if no exact major match
    if df.empty:
        return pd.DataFrame([["No matching colleges found for this major."]], columns=["Message"])

    return df


# =========================================================
# UI (RESULTS BELOW INPUTS)
# =========================================================
major_list = sorted(colleges["Major"].unique())
location_list = sorted(colleges["Location"].unique())

with gr.Blocks(title="AI College Recommendation System (Top 10)") as app:

    gr.Markdown("## 🎓 AI College Recommendation System (Top 10)")
    gr.Markdown("Enter your details below to get the best matching colleges (filtered by major).")

    with gr.Column():
        gpa = gr.Slider(0, 10, value=8, label="GPA")
        last_marks = gr.Slider(0, 100, value=85, label="Last Year %")
        major_in = gr.Dropdown(major_list, label="Select Major")
        loc_in = gr.Dropdown(location_list, label="Preferred City")
        scholarship_in = gr.Radio(["Yes", "No"], label="Need Scholarship?")
        submit_btn = gr.Button("Submit", variant="primary")

    gr.Markdown("---")
    gr.Markdown("### 🏆 Top 10 Recommended Colleges")

    results_table = gr.Dataframe(type="pandas", label="Recommended Colleges")

    submit_btn.click(
        recommend_colleges,
        inputs=[gpa, last_marks, major_in, loc_in, scholarship_in],
        outputs=results_table
    )

app.launch(share=True)
