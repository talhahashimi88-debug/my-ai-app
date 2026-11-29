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
    version="1.0.0",
    docs_url="/docs",
    openapi_url="/openapi.json"
)

# Enable CORS for Next.js frontend across any host or origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def resolve_path(filename: str, subfolder: str = "") -> Optional[str]:
    """Search multiple directory candidates to locate artifacts in any deployment environment (local, Vercel, Docker)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    cwd = os.getcwd()

    candidates = [
        # Explicit env override
        os.path.join(os.environ.get("PROJECT_ROOT", ""), subfolder, filename),
        os.path.join(os.environ.get("MODELS_DIR", ""), filename),
        # Relative to backend/
        os.path.join(current_dir, subfolder, filename),
        os.path.join(current_dir, filename),
        # Relative to project root
        os.path.join(parent_dir, subfolder, filename),
        os.path.join(parent_dir, filename),
        # Relative to working directory (Vercel serverless /var/task)
        os.path.join(cwd, subfolder, filename),
        os.path.join(cwd, "backend", subfolder, filename),
        os.path.join(cwd, "api", subfolder, filename),
        os.path.join(cwd, filename),
        # Standard Vercel task directory
        os.path.join("/var/task", subfolder, filename),
        os.path.join("/var/task/backend", subfolder, filename),
        os.path.join("/var/task/api", subfolder, filename),
    ]

    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return None

TUNED_MODEL_PATH = resolve_path("loan_knn_pipeline.joblib", "models")
DEFAULT_MODEL_PATH = resolve_path("loan_knn_default.joblib", "models")
METRICS_PATH = resolve_path("metrics.json", "results") or resolve_path("metrics.json", "api")

models = {}

def load_artifacts():
    global TUNED_MODEL_PATH, DEFAULT_MODEL_PATH, METRICS_PATH
    if not TUNED_MODEL_PATH:
        TUNED_MODEL_PATH = resolve_path("loan_knn_pipeline.joblib", "models")
    if not DEFAULT_MODEL_PATH:
        DEFAULT_MODEL_PATH = resolve_path("loan_knn_default.joblib", "models")
    if not METRICS_PATH:
        METRICS_PATH = resolve_path("metrics.json", "results") or resolve_path("metrics.json", "api")

    try:
        if "tuned" not in models and TUNED_MODEL_PATH and os.path.exists(TUNED_MODEL_PATH):
            models["tuned"] = joblib.load(TUNED_MODEL_PATH)
            print(f"Loaded tuned KNN pipeline from: {TUNED_MODEL_PATH}")
        if "default" not in models and DEFAULT_MODEL_PATH and os.path.exists(DEFAULT_MODEL_PATH):
            models["default"] = joblib.load(DEFAULT_MODEL_PATH)
            print(f"Loaded default KNN pipeline from: {DEFAULT_MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Artifact load error: {e}")

# Eagerly load models on module import and on startup
load_artifacts()

@app.on_event("startup")
def startup_event():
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
@app.get("/api")
@app.get("/health")
@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "Loan Approval Prediction API",
        "models_available": list(models.keys()),
        "version": "1.0.0"
    }

@app.get("/metrics")
@app.get("/api/metrics")
def get_model_metrics():
    path = METRICS_PATH or resolve_path("metrics.json", "results") or resolve_path("metrics.json", "api")
    if path and os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Metrics file not found.")

@app.get("/sample")
@app.get("/api/sample")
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
@app.post("/api/predict", response_model=LoanPredictionResponse)
def predict_loan_approval(application: LoanApplicationRequest):
    model_key = application.Model_Type if application.Model_Type in ["tuned", "default"] else "tuned"
    
    if model_key not in models:
        load_artifacts()
    
    if model_key not in models:
        # Fallback to whichever model is available
        available_keys = list(models.keys())
        if available_keys:
            model_key = available_keys[0]
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Model artifact '{model_key}' could not be located. Verified search paths: models/, backend/models/, api/models/."
            )

    pipeline = models[model_key]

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
        
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(input_df)[0]
            prob_rejection = float(probs[0])
            prob_approval = float(probs[1])
        else:
            prob_approval = 1.0 if status_code == 1 else 0.0
            prob_rejection = 1.0 - prob_approval

        confidence = max(prob_approval, prob_rejection)
        prediction_str = "Approved" if status_code == 1 else "Rejected"

        key_factors = []
        if application.Credit_History == 1.0:
            key_factors.append("Clean credit history meeting requirements (+)")
        else:
            key_factors.append("No/poor credit history recorded (-)")

        total_income = application.ApplicantIncome + application.CoapplicantIncome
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
