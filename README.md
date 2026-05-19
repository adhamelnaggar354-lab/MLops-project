# Telecom Customer Churn Prediction Service 🚀

An end-to-end production-ready Machine Learning service that predicts whether a telecom customer is likely to churn. This project focuses on the core principles of MLOps: rigorous data validation, reproducible training pipelines, packaging, containerization, and active operational monitoring.

---

## 📂 Project Architecture & Directory Structure

```text
telecom-churn-mlops/
│
├── data/                  # Data directory
│   ├── raw/               # Downloaded raw dataset
│   └── processed/         # Cleaned, encoded, and scaled splits
│
├── models/                # Saved production model artifacts (.pkl)
│
├── src/                   # Source code scripts
│   ├── __init__.py
│   ├── data_validation.py # Data profiling, schema validation & target distribution check
│   ├── preprocess.py      # Missing values handling, label encoding & feature scaling
│   ├── train.py           # Model training (Baseline vs XGBoost), metric tracking & logging
│   └── app.py             # FastAPI production engine with embedded operational metrics
│
├── Dockerfile             # Containerization blueprint for unified deployment
├── requirements.txt       # Strict Python dependency manifest
└── README.md              # Project comprehensive technical documentation