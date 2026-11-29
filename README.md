# 🏦 Loan Approval Prediction System using K-Nearest Neighbors (KNN)

A production-ready, full-stack Machine Learning project that classifies loan applications as **Approved** or **Rejected** using **K-Nearest Neighbors (KNN)**. It features a leakage-free Scikit-Learn preprocessing pipeline, 5-fold cross-validation tuning, a FastAPI REST API backend, a modern Next.js interactive frontend, and full Vercel serverless deployment support.

---

## 🚀 Vercel Deployment Guide

### Why the previous build error occurred:
Previously, the repository had `requirements.txt` in the root without a root `package.json`, and the FastAPI app was located at `backend/main.py` without an entrypoint in Vercel's default locations (`api/index.py`, `api/main.py`, `index.py`, `main.py`). This caused Vercel to detect the project as a pure Python app and report:
```text
No FastAPI entrypoint found in default locations. Potential entrypoint: backend/main.py (variable: app).
```

### How it is configured now:
1. **Unified Vercel Architecture:** The repository root contains both the Next.js application (`package.json`, `src/`) and the Vercel Serverless Python entrypoint (`api/index.py`).
2. **Standard Default Entrypoints:** `api/index.py`, `api/main.py`, `main.py`, and `index.py` are all configured and tracked, exposing `app = FastAPI(...)`.
3. **Automated Serverless Routing:** `vercel.json` routes all `/api/*` requests to the Python Serverless Function (`api/index.py`), while Next.js serves the frontend UI.
4. **Production Model Loading:** `resolve_path()` in `backend/main.py` searches candidate paths (`models/`, `backend/models/`, `api/models/`, `/var/task/...`) so trained pipelines are found in any deployment environment.
5. **Relative API Routing:** In production on Vercel, the frontend uses relative `/api` paths on the same origin (no CORS or hardcoded localhost required). In local development, Next.js rewrites proxy `/api/*` to `http://127.0.0.1:8000/api/*`.

### Exact Vercel Dashboard Settings:
When importing this repository into Vercel:

| Setting | Recommended Value | Notes |
| :--- | :--- | :--- |
| **Framework Preset** | `Next.js` | Automatically detected by Vercel from root `package.json` |
| **Root Directory** | `./` (default) | Leave as repository root |
| **Build Command** | `npm run build` | Default |
| **Output Directory** | `.next` | Default |
| **Install Command** | `npm install` | Default |
| **Node.js Version** | `18.x` or `20.x` | Standard Next.js runtime |
| **Environment Variables** | None required | Optional: set `NEXT_PUBLIC_API_URL` only if hosting FastAPI on an external domain |

---

## 📊 Dataset Overview
- **Source:** [Kaggle Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- **Total Records:** 614 rows × 13 columns
- **Target Variable:** `Loan_Status` (Y = 1: 422 records, N = 0: 192 records)
- **Features Used:**
  - **Numerical:** `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`
  - **Categorical:** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`

---

## 🛠️ Machine Learning Pipeline Architecture

To prevent data leakage, all imputation and scaling steps are encapsulated in a `scikit-learn.compose.ColumnTransformer` and fit **strictly on the 80% training set**:

1. **Numerical Pipeline:**
   - Missing values imputed using `SimpleImputer(strategy='median')`.
   - Feature normalization using `StandardScaler()`.
2. **Categorical Pipeline:**
   - Missing values imputed using `SimpleImputer(strategy='most_frequent')` (mode).
   - One-hot encoded using `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
3. **Partition:**
   - 80% Training (491 samples), 20% Testing (123 samples) with stratification (`stratify=y`, `random_state=42`).

---

## 📈 Model Evaluation & Real Results

| Model Configuration | Number of Neighbors ($k$) | 5-Fold CV Accuracy | Test Accuracy | Precision (Approved) | Recall (Approved) | F1-Score (Approved) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN Experiment (k=3)** | 3 | — | 83.74% | 0.85 | 0.93 | 0.89 |
| **Default KNN (k=5)** | 5 | — | **86.99%** | 0.85 | 0.99 | 0.91 |
| **KNN Experiment (k=7)** | 7 | — | 84.55% | 0.84 | 0.96 | 0.90 |
| **Tuned KNN (GridSearchCV)** | **19** | **79.83%** | **85.37%** | 0.83 | **0.99** | 0.90 |

### Confusion Matrix on Test Dataset (123 Applicants):
- **Default KNN ($k=5$):**
  - True Negatives (Rejected): 23
  - False Positives: 15
  - False Negatives: 1
  - True Positives (Approved): 84
- **Tuned KNN ($k=19$):**
  - True Negatives (Rejected): 21
  - False Positives: 17
  - False Negatives: 1
  - True Positives (Approved): 84

---

## 📁 Repository Directory Structure

```text
loan-approval-prediction/
├── api/
│   ├── index.py                    # Primary Vercel Python Serverless Function entrypoint
│   ├── main.py                     # Fallback Vercel entrypoint
│   └── models/                     # Bundled KNN model artifacts for serverless runtime
├── backend/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST API with dual routing (/ and /api)
├── src/
│   └── app/
│       ├── globals.css             # Tailwind CSS styles
│       ├── layout.tsx              # Root Next.js layout
│       └── page.tsx                # Interactive LoanPulse AI web app (relative /api routing)
├── frontend/                       # Preserved standalone frontend directory
├── models/
│   ├── loan_knn_pipeline.joblib    # Serialized tuned KNN pipeline (preprocessor + model)
│   └── loan_knn_default.joblib     # Serialized default KNN pipeline
├── results/
│   ├── confusion_matrix_default.png
│   ├── confusion_matrix_tuned.png
│   ├── k_vs_cv_accuracy.png
│   └── metrics.json                # Persisted metrics and CV results
├── vercel.json                     # Vercel Serverless Function and rewrite configuration
├── next.config.mjs                 # Next.js config with local dev proxy rewrites
├── package.json                    # Root npm configuration for Vercel Next.js framework
├── requirements.txt                # Production Python dependencies for Vercel
├── requirements-dev.txt            # Development & training dependencies
├── main.py                         # Root entrypoint
├── index.py                        # Root index entrypoint
├── train_model.py                  # End-to-end ML training & evaluation script
└── loan_approval_knn.ipynb         # Fully-documented Jupyter Notebook
```

---

## 💻 Local Development

### 1. Run Backend Service (FastAPI)
```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### 2. Run Frontend Web App (Next.js)
```bash
npm run dev
```
Open [http://localhost:3000](http://localhost:3000). The frontend automatically proxies `/api/*` calls to the local FastAPI server.
