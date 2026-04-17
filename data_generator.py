import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()

def generate_student_data(n=5000):
    data = []

    for i in range(n):
        student_id = i + 1
        name = fake.name()
        age = random.randint(14, 18)
        gender = random.choice(['Male', 'Female'])
        caste_category = random.choice(['General', 'OBC', 'SC', 'ST'])
        avg_grade = round(random.uniform(3, 10), 2)
        attendance_pct = random.uniform(60, 100)
        family_income = random.randint(20000, 150000)
        parent_education = random.choice(['Primary', 'Secondary', 'Graduate'])
        disciplinary_issues = random.randint(0, 5)

        # NEW BALANCED RULE
        risk_score = 0

        if attendance_pct < 65:
            risk_score += 1
        if avg_grade < 5.5:
            risk_score += 1
        if disciplinary_issues >= 3:
            risk_score += 1
        if family_income < 25000:
            risk_score += 1

        dropout_risk = 1 if risk_score >= 2 else 0

        data.append({
            'student_id': student_id,
            'name': name,
            'age': age,
            'gender': gender,
            'caste_category': caste_category,
            'avg_grade': avg_grade,
            'attendance_pct': round(attendance_pct, 2),
            'family_income': family_income,
            'parent_education': parent_education,
            'disciplinary_issues': disciplinary_issues,
            'dropout_risk': dropout_risk
        })

    return pd.DataFrame(data)

df = generate_student_data(5000)
df.to_csv('../data/edutrace_dataset.csv', index=False)

print(df['dropout_risk'].value_counts())