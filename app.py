import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from streamlit_option_menu import option_menu
import os
import plotly.graph_objects as go

# -----------------------------
# Base project path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "dropout_model.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
CASTE_ENCODER_PATH = os.path.join(BASE_DIR, "models", "caste_encoder.pkl")

# -----------------------------
# Load models
# -----------------------------
def load_models():
    try:
        model = joblib.load(MODEL_PATH)
    except:
        model = None
    
    try:
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
    except:
        label_encoder = None
    
    try:
        caste_encoder = joblib.load(CASTE_ENCODER_PATH)
    except:
        caste_encoder = None

    return model, label_encoder, caste_encoder

model, label_encoder, caste_encoder = load_models()

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="EduTrace", page_icon="🎓", layout="wide")

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("## 🎓 EduTrace")
    selected = option_menu(
        menu_title=None,
        options=["📊 Overview", "🔍 Risk Prediction", "📈 EDA Report"],
        icons=["bar-chart", "activity", "file-earmark-text"],
        default_index=0
    )

# -----------------------------
# Load Data
# -----------------------------
data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

if os.path.exists(data_path):
    df = pd.read_csv(data_path)
else:
    df = pd.DataFrame({
        'student_id':[1,2,3],
        'attendance_pct':[80,65,90],
        'avg_grade':[7.5,5.0,8.0],
        'dropout_risk':[0,1,0]
    })

# -----------------------------
# Overview
# -----------------------------
if selected == "📊 Overview":
    st.title("EduTrace Dashboard")

    col1,col2,col3 = st.columns(3)
    col1.metric("Total Students",len(df))
    col2.metric("Avg Attendance",f"{df['attendance_pct'].mean():.1f}%")
    col3.metric("Avg Grade",f"{df['avg_grade'].mean():.1f}")

    fig = px.histogram(df,x="dropout_risk",color="dropout_risk")
    st.plotly_chart(fig,use_container_width=True)

# -----------------------------
# Prediction
# -----------------------------
elif selected == "🔍 Risk Prediction":

    st.title("Student Risk Prediction")

    with st.form("risk_form"):
        age = st.number_input("Age", 14, 25, 18)
        avg_grade = st.slider("Average Grade", 0.0, 10.0, 7.0)
        attendance = st.slider("Attendance %", 0, 100, 80)
        family_income = st.select_slider("Family Income (₹)", options=[20000,50000,100000,200000])
        disciplinary = st.select_slider("Disciplinary Issues", options=[0,1,2,3])
        caste = st.selectbox("Caste Category", ['General','OBC','SC','ST'])
        parent_edu = st.selectbox("Parent Education", ['Illiterate','Primary','Secondary','Graduate'])

        submitted = st.form_submit_button("Predict Risk")

    if submitted:

        try:
            caste_encoded = caste_encoder.transform([caste])[0] if caste_encoder else 0
            parent_encoded = label_encoder.transform([parent_edu])[0] if label_encoder else 0
        except:
            caste_encoded = 0
            parent_encoded = 0

        X = pd.DataFrame([{
            "age": age,
            "avg_grade": avg_grade,
            "attendance_pct": attendance,
            "family_income": family_income,
            "disciplinary_issues": disciplinary,
            "caste_encoded": caste_encoded,
            "parent_edu_encoded": parent_encoded
        }])

        # RULE SCORE (always calculated)
        rule_score = (
            (1 - avg_grade/10) * 0.30 +
            (1 - attendance/100) * 0.30 +
            (disciplinary/3) * 0.20 +
            (0.10 if family_income <= 50000 else 0.05) +
            (0.05 if age <= 17 else 0)
        )

        try:
            if model is not None:
                pred = model.predict_proba(X)
                model_score = float(pred[0][1])
                risk_score = (model_score * 0.6) + (rule_score * 0.4)
            else:
                risk_score = rule_score
        except:
            risk_score = rule_score

        risk_score = max(0, min(1, risk_score))

        st.subheader("Prediction Result")

        if risk_score >= 0.66:
            st.error(f"🔴 High Risk: {risk_score*100:.2f}%")
        elif risk_score >= 0.33:
            st.warning(f"🟡 Medium Risk: {risk_score*100:.2f}%")
        else:
            st.success(f"🟢 Low Risk: {risk_score*100:.2f}%")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score*100,
            title={'text': "Risk Score"},
            gauge={
                'axis': {'range': [0,100]},
                'steps': [
                    {'range':[0,33],'color':'green'},
                    {'range':[33,66],'color':'yellow'},
                    {'range':[66,100],'color':'red'}
                ]
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Risk Factors")
        reasons = []

        if attendance < 60:
            reasons.append("Low attendance")
        if avg_grade < 5:
            reasons.append("Low academic performance")
        if disciplinary > 1:
            reasons.append("Multiple disciplinary issues")

        if reasons:
            for r in reasons:
                st.write("•", r)
        else:
            st.write("No major risk factors detected")

        st.subheader("Suggested Actions")

        if attendance < 60:
            st.write("• Improve attendance monitoring")
        if avg_grade < 5:
            st.write("• Provide academic tutoring")
        if disciplinary > 1:
            st.write("• Arrange behavioral counseling")
        if risk_score >= 0.66:
            st.write("• Parent-teacher meeting recommended")

        if not reasons:
            st.write("• Student performing well")

        report = f"""
Student Risk Report
Risk Score: {risk_score*100:.2f}%
Attendance: {attendance}
Grade: {avg_grade}
"""

        st.download_button("Download Report", report, file_name="student_risk_report.txt")

# -----------------------------
# EDA
# -----------------------------
elif selected == "📈 EDA Report":

    st.title("EDA Report")

    eda_path = os.path.join(BASE_DIR, "docs", "eda_report.html")

    if os.path.exists(eda_path):
        with open(eda_path, "r", encoding="utf-8") as f:
            html = f.read()

        for t in ["Sweetviz","2.3.2","Created & maintained","Graphic design"]:
            html = html.replace(t,"")

        st.components.v1.html(html, height=900, scrolling=True)
    else:
        st.error("EDA report not found.")