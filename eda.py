import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sweetviz as sv
from sklearn.preprocessing import LabelEncoder
import joblib

# load data
df = pd.read_csv('../data/edutrace_dataset.csv')

# Feature Engineering
df['grade_category'] = pd.cut(
    df['avg_grade'],
    bins=[0, 5, 7, 10],
    labels=['Poor', 'Average', 'Excellent']
)

df['attendance_risk'] = (df['attendance_pct'] < 75).astype(int)

df['income_category'] = pd.cut(
    df['family_income'],
    bins=[0, 30000, 70000, 200000],
    labels=['Low', 'Medium', 'High']
)

# EDA Report
report = sv.analyze(df)
report.show_html('../docs/eda_report.html')

# Encode
le = LabelEncoder()
df['caste_encoded'] = le.fit_transform(df['caste_category'])
df['parent_edu_encoded'] = le.fit_transform(df['parent_education'])

joblib.dump(le, '../models/label_encoder.pkl')

df.to_csv('../data/processed_data.csv', index=False)

print("EDA + preprocessing completed")