import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Depression Screening", page_icon="🧠", layout="wide")


# ---------- Load the saved model, its schema and the data ----------
@st.cache_resource
def load_model():
    return joblib.load("depression_model.pkl")


@st.cache_data
def load_schema():
    with open("depression_schema.json") as f:
        return json.load(f)


@st.cache_data
def load_data():
    return pd.read_csv("Student Depression Dataset.csv")


model = load_model()
schema = load_schema()
df = load_data()

LABELS = {
    "Age": "Age (years)",
    "Academic_Pressure": "Academic pressure (0 = none, 5 = very high)",
    "CGPA": "CGPA (out of 10)",
    "Study_Satisfaction": "Study satisfaction (0 = none, 5 = very high)",
    "Work_Study_Hours": "Work / study hours per day",
    "Financial_Stress": "Financial stress (1 = low, 5 = very high)",
    "Gender": "Gender",
    "Sleep_Duration": "Sleep per night",
    "Dietary_Habits": "Eating habits",
    "Suicidal_Thoughts": "Ever had suicidal thoughts?",
    "Family_History": "Family history of mental illness?",
}
SCALES = ["Academic_Pressure", "Study_Satisfaction", "Financial_Stress", "Work_Study_Hours"]

st.title("🧠 Student Depression Screening Dashboard")
st.caption(f"Model: {schema['model_name']} · trained on {len(df):,} student survey responses")
st.warning("This is a learning project and a screening aid only. It is not a diagnosis.")

tab_predict, tab_model, tab_data = st.tabs(["Predict", "Model performance", "Data insights"])

# ---------- Tab 1: predict for one student ----------
with tab_predict:
    st.subheader("Enter the student's details")
    inputs = {}
    left, right = st.columns(2)

    with left:
        for col, info in schema["numeric"].items():
            lo, hi, mid = info["min"], info["max"], info["median"]
            if col in SCALES:
                inputs[col] = st.slider(LABELS.get(col, col), int(lo), int(hi), int(round(mid)))
            else:
                inputs[col] = st.number_input(LABELS.get(col, col), min_value=lo, max_value=hi, value=mid)

    with right:
        for col, options in schema["categorical"].items():
            inputs[col] = st.selectbox(LABELS.get(col, col), options)

    if st.button("Predict risk", type="primary"):
        row = pd.DataFrame([inputs])
        prob = model.predict_proba(row)[0, 1]
        st.metric("Estimated probability of depression", f"{prob:.0%}")
        st.progress(float(prob))

        if inputs.get("Suicidal_Thoughts") == "Yes" or prob >= 0.7:
            st.error("High risk. Please talk to a counsellor or doctor. "
                     "In India, call Tele-MANAS on 14416 (free, 24×7).")
        elif prob >= 0.4:
            st.warning("Moderate risk. Consider speaking with a counsellor.")
        else:
            st.success("Low risk on these answers. Keep looking after sleep, diet and stress.")

# ---------- Tab 2: how good is the model ----------
with tab_model:
    st.subheader("All models on the test set")
    results = pd.DataFrame(schema["results"]).set_index("Model")
    st.dataframe(results.style.highlight_max(axis=0, color="#cdeccd"), use_container_width=True)
    st.caption("Recall matters most for screening: it is the share of depressed students the model catches.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Confusion matrix: {schema['model_name']}")
        cm = schema["confusion_matrix"]
        st.table(pd.DataFrame(cm, index=["Actual: No", "Actual: Yes"],
                              columns=["Predicted: No", "Predicted: Yes"]))
    with c2:
        st.subheader("Strongest factors (logistic regression)")
        imp = pd.DataFrame(schema["importance"]).set_index("Feature")["Coefficient"]
        st.bar_chart(imp)
        st.caption("Positive = raises the odds of depression; negative = lowers them.")

# ---------- Tab 3: explore the data ----------
with tab_data:
    st.subheader("Depression rate by group")
    choice = st.selectbox("Group students by", [
        "Have you ever had suicidal thoughts ?", "Sleep Duration", "Financial Stress",
        "Academic Pressure", "Dietary Habits", "Family History of Mental Illness", "Gender"])
    rate = df.groupby(choice)["Depression"].mean().sort_index()
    st.bar_chart(rate)

    k1, k2, k3 = st.columns(3)
    k1.metric("Students", f"{len(df):,}")
    k2.metric("Share depressed", f"{df['Depression'].mean():.0%}")
    k3.metric("Average CGPA", f"{df['CGPA'].replace(0, pd.NA).dropna().mean():.2f}")
