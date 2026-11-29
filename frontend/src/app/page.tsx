"use client";

import React, { useState, useEffect } from "react";
import {
  CheckCircle2,
  XCircle,
  Building2,
  DollarSign,
  TrendingUp,
  AlertTriangle,
  RefreshCw,
  ShieldCheck,
  Brain,
  Sparkles,
  ArrowRight,
  Info
} from "lucide-react";

interface PredictionResult {
  prediction: "Approved" | "Rejected";
  status_code: number;
  approval_probability: number;
  rejection_probability: number;
  confidence_score: number;
  model_name: string;
  risk_level: string;
  key_factors: string[];
}

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "/api"
).replace(/\/+$/, "");

export default function LoanPredictionApp() {
  const [formData, setFormData] = useState({
    Gender: "Male",
    Married: "Yes",
    Dependents: "0",
    Education: "Graduate",
    Self_Employed: "No",
    ApplicantIncome: 5500,
    CoapplicantIncome: 1800,
    LoanAmount: 140,
    Loan_Amount_Term: 360,
    Credit_History: 1.0,
    Property_Area: "Semiurban",
    Model_Type: "tuned"
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Check backend health on load
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_URL}/health`);
        if (res.ok) {
          setApiOnline(true);
          return;
        }
      } catch (err) {
        // In local development without rewrite proxy, try direct localhost fallback
        if (API_URL === "/api") {
          try {
            const fallbackRes = await fetch("http://127.0.0.1:8000/health");
            if (fallbackRes.ok) {
              setApiOnline(true);
              return;
            }
          } catch (_) {}
        }
      }
      setApiOnline(false);
    };

    checkHealth();
  }, []);

  const handleChange = (
    e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>
  ) => {
    const { name, value, type } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]:
        type === "number"
          ? parseFloat(value) || 0
          : name === "Credit_History"
          ? parseFloat(value)
          : value,
    }));
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setErrorMessage(null);

    const targetUrl = `${API_URL}/predict`;

    try {
      let response = await fetch(targetUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(formData),
      });

      // Fallback for standalone local dev if /api proxy isn't active
      if (!response.ok && API_URL === "/api") {
        try {
          const fb = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(formData),
          });
          if (fb.ok) response = fb;
        } catch (_) {}
      }

      if (!response.ok) {
        throw new Error(`API returned ${response.status}: ${response.statusText}`);
      }

      const data: PredictionResult = await response.json();
      setResult(data);
    } catch (err: any) {
      setErrorMessage(
        err.message || `Failed to connect to API at ${targetUrl}`
      );
    } finally {
      setLoading(false);
    }
  };

  const loadPreset = (type: "strong" | "risky") => {
    if (type === "strong") {
      setFormData({
        Gender: "Female",
        Married: "Yes",
        Dependents: "1",
        Education: "Graduate",
        Self_Employed: "No",
        ApplicantIncome: 6500,
        CoapplicantIncome: 2500,
        LoanAmount: 130,
        Loan_Amount_Term: 360,
        Credit_History: 1.0,
        Property_Area: "Semiurban",
        Model_Type: "tuned"
      });
    } else {
      setFormData({
        Gender: "Male",
        Married: "No",
        Dependents: "2",
        Education: "Not Graduate",
        Self_Employed: "Yes",
        ApplicantIncome: 2200,
        CoapplicantIncome: 0,
        LoanAmount: 160,
        Loan_Amount_Term: 360,
        Credit_History: 0.0,
        Property_Area: "Rural",
        Model_Type: "tuned"
      });
    }
    setResult(null);
  };

  const totalHouseholdIncome = formData.ApplicantIncome + formData.CoapplicantIncome;
  const estimatedMonthlyPayment = formData.Loan_Amount_Term > 0
    ? (formData.LoanAmount * 1000) / formData.Loan_Amount_Term
    : 0;
  const dtiRatio = totalHouseholdIncome > 0
    ? ((estimatedMonthlyPayment / totalHouseholdIncome) * 100).toFixed(1)
    : "N/A";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 pb-16">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200 shadow-sm backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="h-10 w-10 rounded-xl bg-blue-600 flex items-center justify-center text-white shadow-md shadow-blue-500/20">
              <Building2 className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <h1 className="text-xl font-bold tracking-tight text-slate-900">
                  LoanPulse AI
                </h1>
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-blue-100 text-blue-700">
                  KNN v1.0
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Loan Approval Prediction Engine (K-Nearest Neighbors)
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-4">
            <div className="flex items-center space-x-2 text-xs">
              <span
                className={`inline-block w-2.5 h-2.5 rounded-full ${
                  apiOnline ? "bg-emerald-500 animate-pulse" : "bg-rose-500"
                }`}
              />
              <span className="text-slate-600 font-medium">
                {apiOnline ? "FastAPI Backend Online" : "FastAPI Disconnected"}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-8">
        {/* Banner with presets */}
        <div className="bg-gradient-to-r from-blue-900 via-indigo-900 to-slate-900 rounded-2xl p-6 text-white shadow-xl mb-8">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <div className="inline-flex items-center space-x-2 text-xs font-semibold uppercase tracking-wider text-blue-300 bg-blue-800/60 px-3 py-1 rounded-full mb-2">
                <Brain className="w-3.5 h-3.5" />
                <span>Machine Learning Evaluation</span>
              </div>
              <h2 className="text-2xl font-bold">Real-time Loan Eligibility Classifier</h2>
              <p className="text-slate-300 text-sm max-w-2xl mt-1">
                Trained on the Kaggle Loan Prediction Dataset using standardized K-Nearest Neighbors with automated imputation and stratified cross-validation.
              </p>
            </div>

            <div className="flex flex-wrap gap-2.5">
              <button
                type="button"
                onClick={() => loadPreset("strong")}
                className="px-3.5 py-2 text-xs font-medium bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-500/40 rounded-lg transition-colors flex items-center space-x-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
                <span>Sample Approved</span>
              </button>
              <button
                type="button"
                onClick={() => loadPreset("risky")}
                className="px-3.5 py-2 text-xs font-medium bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-500/40 rounded-lg transition-colors flex items-center space-x-1.5"
              >
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
                <span>Sample High-Risk</span>
              </button>
            </div>
          </div>
        </div>

        {errorMessage && (
          <div className="mb-6 p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-start space-x-3 text-rose-800 text-sm">
            <AlertTriangle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Connection Error</p>
              <p className="text-rose-700 mt-0.5">{errorMessage}</p>
              <p className="text-xs text-rose-600 mt-1">
                Ensure the FastAPI backend is running on {API_URL}.
              </p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Form Column (7 cols) */}
          <div className="lg:col-span-7">
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 sm:p-8">
              <div className="flex items-center justify-between pb-5 border-b border-slate-100 mb-6">
                <div>
                  <h3 className="text-lg font-bold text-slate-900">Applicant Details</h3>
                  <p className="text-xs text-slate-500">
                    Input all demographic, financial, and credit attributes for model inference
                  </p>
                </div>
                <div className="text-right">
                  <span className="text-xs font-medium text-slate-400">Total Income:</span>
                  <p className="text-sm font-bold text-slate-800">
                    ${totalHouseholdIncome.toLocaleString()} / mo
                  </p>
                </div>
              </div>

              <form onSubmit={handlePredict} className="space-y-6">
                {/* Section 1: Demographics */}
                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
                    1. Demographic & Household Info
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Gender
                      </label>
                      <select
                        name="Gender"
                        value={formData.Gender}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="Male">Male</option>
                        <option value="Female">Female</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Marital Status
                      </label>
                      <select
                        name="Married"
                        value={formData.Married}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="Yes">Married (Yes)</option>
                        <option value="No">Unmarried (No)</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Dependents
                      </label>
                      <select
                        name="Dependents"
                        value={formData.Dependents}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="0">0 Dependents</option>
                        <option value="1">1 Dependent</option>
                        <option value="2">2 Dependents</option>
                        <option value="3+">3+ Dependents</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Education
                      </label>
                      <select
                        name="Education"
                        value={formData.Education}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="Graduate">Graduate</option>
                        <option value="Not Graduate">Not Graduate</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Self Employed
                      </label>
                      <select
                        name="Self_Employed"
                        value={formData.Self_Employed}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="No">No (Salaried)</option>
                        <option value="Yes">Yes (Self-Employed)</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Section 2: Financial Details */}
                <div className="pt-4 border-t border-slate-100">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
                    2. Financial & Income Details
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Applicant Monthly Income ($)
                      </label>
                      <div className="relative">
                        <span className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-400 text-sm">
                          $
                        </span>
                        <input
                          type="number"
                          name="ApplicantIncome"
                          min="0"
                          step="100"
                          value={formData.ApplicantIncome}
                          onChange={handleChange}
                          className="w-full text-sm rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                          required
                        />
                      </div>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Co-applicant Monthly Income ($)
                      </label>
                      <div className="relative">
                        <span className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-400 text-sm">
                          $
                        </span>
                        <input
                          type="number"
                          name="CoapplicantIncome"
                          min="0"
                          step="100"
                          value={formData.CoapplicantIncome}
                          onChange={handleChange}
                          className="w-full text-sm rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Section 3: Loan Parameters */}
                <div className="pt-4 border-t border-slate-100">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
                    3. Loan Request Parameters
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Loan Amount (in $1,000s)
                      </label>
                      <div className="relative">
                        <span className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-400 text-sm">
                          k$
                        </span>
                        <input
                          type="number"
                          name="LoanAmount"
                          min="1"
                          step="5"
                          value={formData.LoanAmount}
                          onChange={handleChange}
                          className="w-full text-sm rounded-lg border border-slate-300 bg-white pl-10 pr-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                          required
                        />
                      </div>
                      <span className="text-[11px] text-slate-400 mt-1 block">
                        Equivalent to ${(formData.LoanAmount * 1000).toLocaleString()}
                      </span>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Loan Term (Months)
                      </label>
                      <select
                        name="Loan_Amount_Term"
                        value={formData.Loan_Amount_Term}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="360">360 Months (30 Years)</option>
                        <option value="240">240 Months (20 Years)</option>
                        <option value="180">180 Months (15 Years)</option>
                        <option value="120">120 Months (10 Years)</option>
                        <option value="84">84 Months (7 Years)</option>
                        <option value="60">60 Months (5 Years)</option>
                      </select>
                      <span className="text-[11px] text-slate-400 mt-1 block">
                        Est. Principal: ~${Math.round(estimatedMonthlyPayment).toLocaleString()}/mo
                      </span>
                    </div>
                  </div>
                </div>

                {/* Section 4: Credit History & Property */}
                <div className="pt-4 border-t border-slate-100">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
                    4. Credit History & Property Area
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Credit History Status
                      </label>
                      <select
                        name="Credit_History"
                        value={formData.Credit_History}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="1.0">1.0 — Meets Credit Guidelines (Good)</option>
                        <option value="0.0">0.0 — Unfavorable / No History (Poor)</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Property Area
                      </label>
                      <select
                        name="Property_Area"
                        value={formData.Property_Area}
                        onChange={handleChange}
                        className="w-full text-sm rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                      >
                        <option value="Semiurban">Semiurban</option>
                        <option value="Urban">Urban</option>
                        <option value="Rural">Rural</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Section 5: Model Selection */}
                <div className="pt-4 border-t border-slate-100">
                  <div className="flex items-center justify-between">
                    <div>
                      <span className="text-xs font-semibold text-slate-700">Inference Model</span>
                      <p className="text-[11px] text-slate-400">Select model pipeline variant</p>
                    </div>
                    <div className="flex items-center space-x-2">
                      <label className="inline-flex items-center text-xs text-slate-700 cursor-pointer">
                        <input
                          type="radio"
                          name="Model_Type"
                          value="tuned"
                          checked={formData.Model_Type === "tuned"}
                          onChange={handleChange}
                          className="mr-1.5 text-blue-600 focus:ring-blue-500"
                        />
                        Tuned (k=19)
                      </label>
                      <label className="inline-flex items-center text-xs text-slate-700 cursor-pointer ml-3">
                        <input
                          type="radio"
                          name="Model_Type"
                          value="default"
                          checked={formData.Model_Type === "default"}
                          onChange={handleChange}
                          className="mr-1.5 text-blue-600 focus:ring-blue-500"
                        />
                        Default (k=5)
                      </label>
                    </div>
                  </div>
                </div>

                {/* Action button */}
                <button
                  type="submit"
                  disabled={loading}
                  className="w-full mt-2 py-3.5 px-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold text-sm rounded-xl shadow-md shadow-blue-500/20 transition-all flex items-center justify-center space-x-2 disabled:opacity-50"
                >
                  {loading ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      <span>Computing Nearest Neighbors...</span>
                    </>
                  ) : (
                    <>
                      <span>Predict Loan Eligibility</span>
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>
              </form>
            </div>
          </div>

          {/* Right Result Column (5 cols) */}
          <div className="lg:col-span-5 space-y-6">
            {/* Live Prediction Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 sm:p-7 relative overflow-hidden">
              <div className="flex items-center justify-between pb-4 border-b border-slate-100 mb-5">
                <div className="flex items-center space-x-2">
                  <ShieldCheck className="w-5 h-5 text-blue-600" />
                  <h3 className="text-base font-bold text-slate-900">Prediction Verdict</h3>
                </div>
                <span className="text-xs text-slate-400 font-medium">Real-time</span>
              </div>

              {result ? (
                <div>
                  {/* Status Banner */}
                  <div
                    className={`rounded-2xl p-6 text-center border ${
                      result.prediction === "Approved"
                        ? "bg-emerald-50 border-emerald-200 text-emerald-950"
                        : "bg-rose-50 border-rose-200 text-rose-950"
                    }`}
                  >
                    <div className="inline-flex items-center justify-center p-3 rounded-full mb-3 shadow-inner">
                      {result.prediction === "Approved" ? (
                        <CheckCircle2 className="w-12 h-12 text-emerald-600 animate-in zoom-in duration-200" />
                      ) : (
                        <XCircle className="w-12 h-12 text-rose-600 animate-in zoom-in duration-200" />
                      )}
                    </div>
                    <h4 className="text-2xl font-black tracking-tight">
                      LOAN {result.prediction.toUpperCase()}
                    </h4>
                    <p
                      className={`text-xs mt-1 font-semibold ${
                        result.prediction === "Approved"
                          ? "text-emerald-700"
                          : "text-rose-700"
                      }`}
                    >
                      {result.risk_level} • Confidence: {(result.confidence_score * 100).toFixed(1)}%
                    </p>
                  </div>

                  {/* Probability Meter */}
                  <div className="mt-6 space-y-2">
                    <div className="flex justify-between text-xs font-semibold text-slate-700">
                      <span>Approval Probability</span>
                      <span>{(result.approval_probability * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-100 rounded-full h-3 overflow-hidden flex">
                      <div
                        className="bg-emerald-500 h-full transition-all duration-500 rounded-l-full"
                        style={{ width: `${result.approval_probability * 100}%` }}
                      />
                      <div
                        className="bg-rose-400 h-full transition-all duration-500 rounded-r-full"
                        style={{ width: `${result.rejection_probability * 100}%` }}
                      />
                    </div>
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Approval: {(result.approval_probability * 100).toFixed(1)}%</span>
                      <span>Rejection: {(result.rejection_probability * 100).toFixed(1)}%</span>
                    </div>
                  </div>

                  {/* Decision Drivers */}
                  <div className="mt-6 pt-5 border-t border-slate-100">
                    <h5 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-2.5">
                      Decision Factors
                    </h5>
                    <ul className="space-y-2">
                      {result.key_factors.map((factor, idx) => (
                        <li
                          key={idx}
                          className="text-xs text-slate-700 flex items-start space-x-2 bg-slate-50 p-2.5 rounded-lg border border-slate-100"
                        >
                          <Info className="w-3.5 h-3.5 text-blue-500 shrink-0 mt-0.5" />
                          <span>{factor}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  {/* Model Tag */}
                  <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-400">
                    <span>Engine:</span>
                    <span className="font-semibold text-slate-600">{result.model_name}</span>
                  </div>
                </div>
              ) : (
                <div className="py-12 text-center text-slate-400">
                  <Building2 className="w-12 h-12 mx-auto text-slate-200 mb-3" />
                  <p className="text-sm font-medium text-slate-600">Awaiting Input</p>
                  <p className="text-xs text-slate-400 mt-1 max-w-xs mx-auto">
                    Fill out the applicant details on the left and click "Predict Loan Eligibility" to run the model.
                  </p>
                </div>
              )}
            </div>

            {/* Benchmark Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
                Model Evaluation Summary
              </h4>
              <div className="grid grid-cols-2 gap-3">
                <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-100 text-center">
                  <span className="text-[11px] font-medium text-slate-500 block">
                    Default KNN (k=5)
                  </span>
                  <span className="text-xl font-bold text-blue-600">86.99%</span>
                  <span className="text-[10px] text-slate-400 block mt-0.5">Test Accuracy</span>
                </div>
                <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-100 text-center">
                  <span className="text-[11px] font-medium text-slate-500 block">
                    Tuned KNN (k=19)
                  </span>
                  <span className="text-xl font-bold text-emerald-600">85.37%</span>
                  <span className="text-[10px] text-slate-400 block mt-0.5">Test Accuracy (99% Recall)</span>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 text-xs text-slate-500 space-y-1.5">
                <div className="flex justify-between">
                  <span>Cross-Validation:</span>
                  <span className="font-semibold text-slate-700">5-Fold Stratified (79.83%)</span>
                </div>
                <div className="flex justify-between">
                  <span>Preprocessing:</span>
                  <span className="font-semibold text-slate-700">Median/Mode + StandardScaler</span>
                </div>
                <div className="flex justify-between">
                  <span>Data Split:</span>
                  <span className="font-semibold text-slate-700">80% Train (491) / 20% Test (123)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
