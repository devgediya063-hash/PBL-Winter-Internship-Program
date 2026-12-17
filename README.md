# Credit Card Fraud Detection System

An end-to-end Machine Learning and Streamlit Fintech Dashboard (**FraudGuard AI**) for detecting fraudulent credit card transactions using the Kaggle Credit Card Fraud Detection dataset.

> **Important Note for GitHub:** The raw dataset (`dataset/creditcard.csv`, ~144 MB) exceeds GitHub's 100 MB file size limit and is excluded from version control via `.gitignore`. Follow the setup instructions below to download it locally before running the app or training script.

---

## Project Structure

```text
Credit-Card-Fruad-Detection/
├── app.py                             # Streamlit Fintech Dashboard entry point
├── config.py                          # Central paths, features, and random seeds
├── requirements.txt                   # Python package dependencies
├── .gitignore                         # Excludes dataset/*, *.csv, .venv/, and local DB files
├── dataset/
│   ├── .gitkeep                       # Keeps dataset/ folder tracked in Git
│   └── creditcard.csv                 # Local only (download from Kaggle — ignored by Git)
├── notebooks/
│   └── 01_eda_creditcard_fraud.ipynb  # Executed Exploratory Data Analysis notebook
├── src/
│   ├── data_loader.py                 # Deduplication & stratified train-test split
│   ├── preprocessing.py               # ColumnTransformer (RobustScaler on Time & Amount)
│   ├── train.py                       # SMOTE (train-only) + 4 ML models + artifact export
│   ├── evaluate.py                    # Precision, Recall, F1, PR-AUC, Confusion Matrix
│   ├── predict.py                     # Validated single & batch transaction inference
│   └── history_db.py                  # Persistent SQLite store for prediction history
├── ui/
│   ├── styles.py                      # Modern fintech CSS & KPI card components
│   ├── data_service.py                # Cached data/model loaders & SQLite history service
│   ├── analytics_page.py              # Total, genuine/fraud stats, fraud % & amount charts
│   ├── models_page.py                 # Measured model benchmarks, PR curves & confusion matrices
│   ├── predictor_page.py              # Individual prediction form + batch CSV scoring
│   └── history_page.py                # Latest-25 SQLite audit log, search, filters & CSV export
└── artifacts/                         # Saved pipeline (.joblib), metrics JSON & charts
```

---

## Dataset Setup (Required)

1. Go to the **Kaggle Credit Card Fraud Detection** dataset page:  
   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click **Download** (you will need a free Kaggle account) to download the archive (`archive.zip`).
3. Extract `creditcard.csv` from the downloaded archive.
4. Place `creditcard.csv` directly inside the `dataset/` folder so the path is:
   ```text
   Credit-Card-Fruad-Detection/dataset/creditcard.csv
   ```

*(Alternative via Kaggle CLI, if configured):*
```powershell
kaggle datasets download -d mlg-ulb/creditcardfraud -p dataset --unzip
```

---

## Quick Start

1. **Create and activate a virtual environment, then install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Train & evaluate all models** *(optional if `artifacts/best_model_pipeline.joblib` is already present; recommended if cloning fresh to also generate `artifacts/sample_test_cases.csv`)*:
   ```powershell
   .\.venv\Scripts\python.exe -m src.train
   ```

3. **Launch the Streamlit Dashboard**:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
