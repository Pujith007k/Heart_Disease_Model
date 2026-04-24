from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import pickle
import pandas as pd
import os

# -------------------------------
# Initialize app
# -------------------------------
app = FastAPI(title="Heart Disease Prediction API")

# -------------------------------
# Load trained model (calibrated_model)
# -------------------------------
MODEL_PATH = os.path.join("./heart_model.pkl")

try:
    model = pickle.load(open(MODEL_PATH, "rb"))
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# -------------------------------
# FULL INPUT SCHEMA
# -------------------------------
class PatientData(BaseModel):

    # Numerical
    Age: float = Field(..., gt=0, lt=120)
    Blood_Pressure: float = Field(..., gt=50, lt=250)
    Cholesterol_Level: float = Field(..., gt=100, lt=400)
    BMI: float = Field(..., gt=10, lt=60)
    Sleep_Hours: float = Field(..., gt=0, lt=24)
    Triglyceride_Level: float = Field(..., gt=50, lt=500)
    CRP_Level: float = Field(..., gt=0, lt=20)
    Homocysteine_Level: float = Field(..., gt=0, lt=50)
    Fasting_Blood_Sugar: float = Field(..., gt=50, lt=300)

    # Categorical
    Gender: Literal["Male", "Female"]
    Smoking: Literal["Yes", "No"]
    Diabetes: Literal["Yes", "No"]
    Family_Heart_Disease: Literal["Yes", "No"]
    Exercise_Habits: Literal["Low", "Moderate", "High"]
    High_Blood_Pressure: Literal["Yes", "No"]
    Low_HDL_Cholesterol: Literal["Yes", "No"]
    High_LDL_Cholesterol: Literal["Yes", "No"]

# -------------------------------
# Health check
# -------------------------------
@app.get("/")
def home():
    return {"message": "API running 🚀"}

# -------------------------------
# Prediction endpoint
# -------------------------------
@app.post("/predict")
def predict(data: PatientData):
    try:
        # Convert input to DataFrame
        df = pd.DataFrame([data.dict()])

        # -------------------------------
        # FIX COLUMN NAMES (match training)
        # -------------------------------
        df.columns = [
            "Age",
            "Blood Pressure",
            "Cholesterol Level",
            "BMI",
            "Sleep Hours",
            "Triglyceride Level",
            "CRP Level",
            "Homocysteine Level",
            "Fasting Blood Sugar",
            "Gender",
            "Smoking",
            "Diabetes",
            "Family Heart Disease",
            "Exercise Habits",
            "High Blood Pressure",
            "Low HDL Cholesterol",
            "High LDL Cholesterol"
        ]

        # -------------------------------
        # FEATURE ENGINEERING
        # -------------------------------
        df["Risk_Index"] = (
            df["Blood Pressure"]/120 +
            df["Cholesterol Level"]/200 +
            df["BMI"]/25
        )

        df["Inflammation_Index"] = (
            df["CRP Level"] + df["Homocysteine Level"]
        )

        df["BP_Chol"] = df["Blood Pressure"] * df["Cholesterol Level"]
        df["BMI_Age"] = df["BMI"] * df["Age"]
        df["Trigly_BMI"] = df["Triglyceride Level"] * df["BMI"]

        df["Health_Risk_Score"] = (
            df["Blood Pressure"]/120 +
            df["Cholesterol Level"]/200 +
            df["BMI"]/25 +
            df["Triglyceride Level"]/150
        )

        # -------------------------------
        # PREDICTION
        # -------------------------------
        prob = model.predict_proba(df)[0][1]

        threshold = 0.2
        prediction = 1 if prob > threshold else 0

        # -------------------------------
        # RISK LEVEL
        # -------------------------------
        if prob < 0.2:
            risk_level = "Low Risk"
        elif prob < 0.4:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"

        # -------------------------------
        # CONFIDENCE
        # -------------------------------
        if prob < 0.3:
            confidence = "Low Confidence"
        elif prob < 0.7:
            confidence = "Moderate Confidence"
        else:
            confidence = "High Confidence"

        # -------------------------------
        # SIMPLE EXPLANATION
        # -------------------------------
        risk_factors = []

        if df["Blood Pressure"].values[0] > 130:
            risk_factors.append("High Blood Pressure")

        if df["Cholesterol Level"].values[0] > 200:
            risk_factors.append("High Cholesterol")

        if df["BMI"].values[0] > 25:
            risk_factors.append("High BMI")

        if df["Triglyceride Level"].values[0] > 150:
            risk_factors.append("High Triglycerides")

        if df["CRP Level"].values[0] > 3:
            risk_factors.append("Inflammation (CRP)")

        if df["Smoking"].values[0] == "Yes":
            risk_factors.append("Smoking")

        if df["Diabetes"].values[0] == "Yes":
            risk_factors.append("Diabetes")

        # -------------------------------
        # RESPONSE
        # -------------------------------
        return {
            "prediction": int(prediction),
            "probability": round(float(prob), 4),
            "threshold": threshold,
            "risk_level": risk_level,
            "confidence": confidence,
            "top_risk_factors": risk_factors
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))