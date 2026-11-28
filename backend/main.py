import os
import json
import joblib
import pandas as pd
from typing import Optional, Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="Loan Approval Prediction API",
    description="REST API serving K-Nearest Neighbors (KNN) model for automated loan approval prediction.",
    version="1.0.0"
)

# Enable CORS for Next.js frontend (local development on standard ports)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TUNED_MODEL_PATH = os.path.join(MODELS_DIR, "loan_knn_pipeline.joblib")
DEFAULT_MODEL_PATH = os.path.join(MODELS_DIR, "loan_knn_default.joblib")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")

# Load models at startup
models = {}

@app.on_event("startup")
def load_artifacts():
    try:
        if "tuned" not in models and os.path.exists(TUNED_MODEL_PATH):
            models["tuned"] = joblib.load(TUNED_MODEL_PATH)
            print("Loaded tuned KNN pipeline.")
        if "default" not in models and os.path.exists(DEFAULT_MODEL_PATH):
            models["default"] = joblib.load(DEFAULT_MODEL_PATH)
            print("Loaded default KNN pipeline.")
    except Exception as e:
        print(f"Error loading models: {e}")

load_artifacts()

class LoanApplicationRequest(BaseModel):
    Gender: Literal["Male", "Female"] = Field(..., description="Gender of the applicant")
    Married: Literal["Yes", "No"] = Field(..., description="Marital status of the applicant")
    Dependents: Literal["0", "1", "2", "3+"] = Field(..., description="Number of dependents")
    Education: Literal["Graduate", "Not Graduate"] = Field(..., description="Educational qualification")
    Self_Employed: Literal["Yes", "No"] = Field(..., description="Self employment status")
    ApplicantIncome: float = Field(..., ge=0, description="Monthly income of applicant in USD")
    CoapplicantIncome: float = Field(0.0, ge=0, description="Monthly income of co-applicant in USD")
    LoanAmount: float = Field(..., gt=0, description="Loan amount in thousands (e.g., 150 for $150,000)")
    Loan_Amount_Term: float = Field(360.0, gt=0, description="Term of loan in months (standard: 360)")
    Credit_History: float = Field(..., description="1.0 if credit history meets guidelines, 0.0 otherwise")
    Property_Area: Literal["Urban", "Semiurban", "Rural"] = Field(..., description="Area of the property")
    Model_Type: Optional[Literal["tuned", "default"]] = Field("tuned", description="Which model to use for inference")

    class Config:
        json_schema_extra = {
            "example": {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 5500.0,
                "CoapplicantIncome": 1800.0,
                "LoanAmount": 140.0,
                "Loan_Amount_Term": 360.0,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban",
                "Model_Type": "tuned"
            }
        }

class LoanPredictionResponse(BaseModel):
    prediction: str
    status_code: int
    approval_probability: float
    rejection_probability: float
    confidence_score: float
    model_name: str
    risk_level: str
    key_factors: list[str]

@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "Loan Approval Prediction API",
        "models_available": list(models.keys()),
        "version": "1.0.0"
    }

@app.get("/metrics")
def get_model_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Metrics file not found.")

@app.get("/sample")
def get_sample_applicants():
    return {
        "strong_approval": {
            "Gender": "Female",
            "Married": "Yes",
            "Dependents": "0",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": 6000.0,
            "CoapplicantIncome": 2500.0,
            "LoanAmount": 120.0,
            "Loan_Amount_Term": 360.0,
            "Credit_History": 1.0,
            "Property_Area": "Semiurban"
        },
        "borderline_risk": {
            "Gender": "Male",
            "Married": "No",
            "Dependents": "2",
            "Education": "Not Graduate",
            "Self_Employed": "Yes",
            "ApplicantIncome": 2600.0,
            "CoapplicantIncome": 0.0,
            "LoanAmount": 150.0,
            "Loan_Amount_Term": 360.0,
            "Credit_History": 0.0,
            "Property_Area": "Rural"
        }
    }

@app.post("/predict", response_model=LoanPredictionResponse)
def predict_loan_approval(application: LoanApplicationRequest):
    model_key = application.Model_Type if application.Model_Type in models else "tuned"
    
    if model_key not in models:
        # Fallback reload if model was not in dict
        pipeline_file = TUNED_MODEL_PATH if model_key == "tuned" else DEFAULT_MODEL_PATH
        if os.path.exists(pipeline_file):
            models[model_key] = joblib.load(pipeline_file)
        else:
            raise HTTPException(status_code=500, detail=f"Model artifact {model_key} not found.")

    pipeline = models[model_key]

    # Convert request input into DataFrame matching original training features
    input_df = pd.DataFrame([{
        "Gender": application.Gender,
        "Married": application.Married,
        "Dependents": application.Dependents,
        "Education": application.Education,
        "Self_Employed": application.Self_Employed,
        "ApplicantIncome": application.ApplicantIncome,
        "CoapplicantIncome": application.CoapplicantIncome,
        "LoanAmount": application.LoanAmount,
        "Loan_Amount_Term": application.Loan_Amount_Term,
        "Credit_History": application.Credit_History,
        "Property_Area": application.Property_Area
    }])

    try:
        raw_pred = pipeline.predict(input_df)[0]
        status_code = int(raw_pred)
        
        # Check predict_proba
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(input_df)[0]
            prob_rejection = float(probs[0])
            prob_approval = float(probs[1])
        else:
            prob_approval = 1.0 if status_code == 1 else 0.0
            prob_rejection = 1.0 - prob_approval

        confidence = max(prob_approval, prob_rejection)
        prediction_str = "Approved" if status_code == 1 else "Rejected"

        # Determine risk level and key factors
        key_factors = []
        if application.Credit_History == 1.0:
            key_factors.append("Clean credit history meeting requirements (+)")
        else:
            key_factors.append("No/poor credit history recorded (-)")

        total_income = application.ApplicantIncome + application.CoapplicantIncome
        debt_to_income = (application.LoanAmount * 1000) / (total_income * (application.Loan_Amount_Term / 12)) if total_income > 0 else 999.0
        
        if total_income >= 5000:
            key_factors.append(f"Strong combined monthly income (${total_income:,.0f}) (+)")
        else:
            key_factors.append(f"Modest combined monthly income (${total_income:,.0f})")

        if application.Property_Area == "Semiurban":
            key_factors.append("Property located in favorable Semiurban zone (+)")

        if prob_approval >= 0.75:
            risk_level = "Low Risk"
        elif prob_approval >= 0.50:
            risk_level = "Moderate Risk"
        elif prob_approval >= 0.25:
            risk_level = "Elevated Risk"
        else:
            risk_level = "High Risk"

        model_label = "Tuned KNN (k=19, Stratified 5-Fold)" if model_key == "tuned" else "Default KNN (k=5)"

        return LoanPredictionResponse(
            prediction=prediction_str,
            status_code=status_code,
            approval_probability=round(prob_approval, 4),
            rejection_probability=round(prob_rejection, 4),
            confidence_score=round(confidence, 4),
            model_name=model_label,
            risk_level=risk_level,
            key_factors=key_factors
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
