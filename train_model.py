import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "dropout_model.pkl")
LABEL_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
CASTE_PATH = os.path.join(BASE_DIR, "models", "caste_encoder.pkl")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv(DATA_PATH)

# -----------------------------
# Encode categorical features
# -----------------------------
caste_encoder = LabelEncoder()
parent_encoder = LabelEncoder()

df['caste_encoded'] = caste_encoder.fit_transform(df['caste_category'])
df['parent_edu_encoded'] = parent_encoder.fit_transform(df['parent_education'])

# -----------------------------
# Features (must match app.py)
# -----------------------------
X = df[['age',
        'avg_grade',
        'attendance_pct',
        'family_income',
        'disciplinary_issues',
        'caste_encoded',
        'parent_edu_encoded']]

# Target
y = df['dropout_risk']

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model + Encoders
# -----------------------------
joblib.dump(model, MODEL_PATH)
joblib.dump(parent_encoder, LABEL_PATH)
joblib.dump(caste_encoder, CASTE_PATH)

print("Model and encoders saved successfully")