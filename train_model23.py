import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

BASE_DIR = os.path.dirname(__file__)

data_path = os.path.join(BASE_DIR,"data","processed_data.csv")
df = pd.read_csv(data_path)

# encoders
caste_encoder = LabelEncoder()
parent_encoder = LabelEncoder()

df["caste"] = caste_encoder.fit_transform(df["caste"])
df["parent_edu"] = parent_encoder.fit_transform(df["parent_edu"])

X = df[[
    "age",
    "avg_grade",
    "attendance_pct",
    "family_income",
    "disciplinary",
    "caste",
    "parent_edu"
]]

y = df["dropout_risk"]

model = RandomForestClassifier()
model.fit(X,y)

# save
os.makedirs("models",exist_ok=True)

joblib.dump(model,"models/dropout_model.pkl")
joblib.dump(parent_encoder,"models/label_encoder.pkl")
joblib.dump(caste_encoder,"models/caste_encoder.pkl")

print("Model trained and saved")