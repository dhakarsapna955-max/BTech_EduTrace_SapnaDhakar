EduTrace – Student Performance & Dropout Risk Analytics Tool
# Project Overview

EduTrace is a machine learning-based system that predicts student performance and identifies dropout risk using academic and demographic data. The system provides an interactive dashboard for visualization and helps teachers take early intervention.

# Objectives
Predict student performance
Identify dropout risk
Provide analytics dashboard
Help teachers make data-driven decisions
Reduce student dropout rate

# Technologies Used
Python
Streamlit
Pandas
Scikit-learn
Plotly
Joblib
Sweetviz (EDA)

# Features
Student performance prediction
Dropout risk detection
Interactive dashboard
Exploratory Data Analysis (EDA) report
Visualization charts
User-friendly interface

# Project Workflow
Load student dataset
Perform Exploratory Data Analysis (EDA)
Data preprocessing (cleaning & encoding)
Feature selection
Train Random Forest model
Save trained model (.pkl file)
User inputs new student data
Predict performance & dropout risk
Display results on dashboard

# Machine Learning Model
Random Forest Classifier

# Project Structure
EduTrace/
│
├── app.py
├── model.pkl
├── dataset.csv
├── eda_report.html
├── requirements.txt
└── README.md

# How to Run Project
Clone repository
Install dependencies
pip install -r requirements.txt
Run Streamlit app
streamlit run app.py

# Example Input
Attendance: 60%
Study Hours: 2
Marks: 45

# Output
Performance: Low
Dropout Risk: High

# Advantages
Early identification of weak students
Automated prediction
Interactive dashboard
Improves decision making
Reduces dropout rate

# Future Scope
Mobile application
Cloud deployment
Deep learning models
Real-time database integration
Alert system for weak students

# Authors
Sapna Dhakar
Akansha Sikarwar
Divya Tomar

# References
Scikit-learn Documentation
Streamlit Documentation
Kaggle Student Dataset