# 🏦 Loan Approval Prediction System using K-Nearest Neighbors (KNN)

A production-ready, full-stack Machine Learning project that classifies loan applications as **Approved** or **Rejected** using **K-Nearest Neighbors (KNN)**. It features a leakage-free Scikit-Learn preprocessing pipeline, 5-fold cross-validation tuning, a FastAPI REST API backend, and a modern Next.js interactive frontend.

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

## 📁 Project Directory Structure

```text
loan-approval-prediction/
├── backend/
│   └── main.py                     # FastAPI REST API (inference, CORS, health)
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── globals.css         # Tailwind styles
│   │   │   ├── layout.tsx          # Root layout
│   │   │   └── page.tsx            # Interactive LoanPulse AI web app
│   │   └── components/
│   ├── package.json
│   └── tailwind.config.js
├── data/
│   └── train.csv                   # Kaggle training dataset
├── models/
│   ├── loan_knn_pipeline.joblib    # Tuned KNN pipeline (preprocessor + model)
│   └── loan_knn_default.joblib     # Default KNN pipeline
├── results/
│   ├── confusion_matrix_default.png
│   ├── confusion_matrix_tuned.png
│   ├── k_vs_cv_accuracy.png
│   └── metrics.json                # Persisted metrics and CV results
├── generate_notebook.py            # Automated notebook builder
├── loan_approval_knn.ipynb         # Fully-documented Jupyter Notebook
├── requirements.txt                # Python 3.12 dependencies
└── train_model.py                  # End-to-end ML training & evaluation script
```

---

## 🚀 Running the Project

### 1. Backend Service (FastAPI)
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Evaluation Metrics: [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics)

### 2. Frontend Application (Next.js)
```bash
cd frontend
npm run dev
# or for production:
npm start
```
Access the application at [http://localhost:3000](http://localhost:3000).
