# Streamlit Application Testing Report

**Project:** Credit Card Fraud Detection System (`FraudGuard AI`)  
**Tested Model:** `artifacts/best_model_pipeline.joblib` (`RobustScaler` + `XGBClassifier`)  
**Test Data:** Real held-out test transactions (`artifacts/sample_test_cases.csv`) and `dataset/creditcard.csv` (zero fake transactions or hardcoded predictions).  
**Final Automated Suite Summary (Post-Fix):** **25/25 PASSED, 0 FAILED**

---

## 1. Detailed Test Results Table (Verified After Fixes)

| ID | Category | Test Case | Status | Observed Result |
| :---: | :--- | :--- | :---: | :--- |
| **T01** | Startup & Dependencies | Import all 10 required Python packages (`streamlit`, `plotly`, `pandas`, `numpy`, `sklearn`, `imblearn`, `xgboost`, `joblib`, `matplotlib`, `seaborn`) | **PASS** | All 10 packages imported cleanly in `.venv`. |
| **T02** | Startup & Dependencies | Live Streamlit HTTP server startup (`streamlit run app.py --server.port 8509`) | **PASS** | Returned `HTTP 200` on `/` and `/_stcore/health` returned `ok`. |
| **T03** | Dashboard Pages | Page 1 (`Overview & Analytics`) renders with real dataset stats & charts | **PASS** | 2 subheaders, 5 Plotly charts, 0 errors/exceptions. |
| **T04** | Dashboard Pages | Page 3 (`Model Performance`) renders measured metrics, PR curves & confusion matrices | **PASS** | 3 subheaders, 1 styled table, 0 errors/exceptions. |
| **T05** | Dashboard Pages | Page 4 (`Transaction History`) empty-state renders cleanly | **PASS** | Shows friendly info guidance with 0 fake history rows and 0 errors. |
| **T06** | Dashboard Pages | Page 2 (`Fraud Prediction`) renders Single Form & Batch CSV tabs | **PASS** | 2 tabs rendered cleanly, 0 errors/exceptions. |
| **T07** | Prediction Functionality | Preset button (`Random Fraud Case`) loads a real held-out fraud transaction | **PASS** | Populated `Held-out Fraud ($76.94)` into form state cleanly. |
| **T08** | Pipeline Integration | Real Genuine transaction (`$21.20`) matches direct `joblib` pipeline output | **PASS** | UI prob `0.000009` == Direct pipeline prob `0.000009`; Predicted `Genuine (0)`. |
| **T09** | Pipeline Integration | Real Fraud transaction (`$1.18`) matches direct `joblib` pipeline output | **PASS** | UI prob `0.999980` == Direct pipeline prob `0.999980`; Predicted `Fraud (1)`. |
| **T10** | Prediction Functionality | Edge case: Real `$0.00` Fraud transaction scored accurately | **PASS** | UI prob `0.978906` vs Direct `0.978907` (within `1e-5` under `%.6f` form display); Predicted `Fraud (1)`. |
| **T11** | Transaction History | Real predictions persist to Transaction History table & CSV | **PASS** | All 3 real scored transactions appeared accurately in `Transaction History`. |
| **T12** | Transaction History | Empty filter selection in History page handled without crash | **PASS** | Displayed 0 rows cleanly with 0 exceptions. |
| **T13** | Transaction History | `Clear History` button deletes stored history cleanly | **PASS** | Remaining history rows = `0`. |
| **T14** | Invalid Inputs (UI Form & API) | Negative `Amount` (`-50.0`) blocked by UI widget & rejected by `predict_transactions` | **PASS** | `st.number_input(min_value=0.0)` clamped to `0.0`; `predict_transactions()` raised `ValueError`; both tabs rendered. |
| **T15** | Missing/Invalid Inputs (UI Form & API) | `NaN` value in PCA input (`V14`) blocked by UI widget & rejected by `predict_transactions` | **PASS** | `st.number_input` reset `NaN` to `0.0`; `predict_transactions()` raised `ValueError`. |
| **T16** | Batch CSV Scoring | Valid CSV with 20 real held-out transactions | **PASS** | Scored all 20 rows via real pipeline (`Status=OK`). |
| **T17** | Missing/Invalid Inputs (Batch CSV) | Empty CSV (headers only, 0 rows) | **PASS** | Caught cleanly (`st.warning`: 0 rows). |
| **T18** | Missing/Invalid Inputs (Batch CSV) | CSV missing required columns (`V14`, `Amount`) | **PASS** | Caught cleanly (`ValueError`: missing required columns). |
| **T19** | Missing/Invalid Inputs (Batch CSV) | CSV with `NaN` missing value | **PASS** | Caught cleanly (`ValueError`: missing or non-numeric values). |
| **T20** | Missing/Invalid Inputs (Batch CSV) | CSV with non-numeric text (`"invalid_text"`) | **PASS** | Caught cleanly (`ValueError`: missing or non-numeric values). |
| **T21** | Invalid Inputs (Batch CSV) | CSV containing `inf` / `-inf` values rejected cleanly | **PASS** | Caught cleanly (`ValueError`: infinite values in required feature columns). |
| **T22** | Invalid Inputs (Batch CSV) | CSV containing negative `Amount` (`-250.00`) or `Time` rejected cleanly | **PASS** | Caught cleanly (`ValueError`: Time and Amount must be non-negative). |
| **T23** | Format Edge Case (Batch CSV) | CSV with whitespace-padded numeric string (`" 25.00 "`) | **PASS** | Coerced cleanly to `float` and scored (`Status=OK`, 2 rows). |
| **T24** | Format Edge Case (Batch CSV) | Malformed binary bytes uploaded as `.csv` | **PASS** | Caught cleanly by `try/except` (`UnicodeDecodeError` -> `st.error`). |
| **T25** | Error Handling | Missing `.joblib` model file returns friendly error without crashing | **PASS** | `load_pipeline_cached()` returned friendly error message (`Saved model pipeline not found...`). |

---

## 2. Fixes Applied & Verified

1. **Shared Validation Helper (`validate_feature_dataframe`) in `src/predict.py`**:
   - Enforces non-empty DataFrame, required `FEATURE_COLS`, numeric coercion, finite values (`np.isfinite`), and non-negative `Time` and `Amount` before running inference.
   - Fixes **Bug #1** (`inf`/`-inf` crash), **Bug #2** (negative `Time`/`Amount` accepted in batch CSV), and **Bug #3** (coerced numeric columns now passed to model inference).
2. **Clean Tab Control Flow & Precision in `ui/predictor_page.py`**:
   - Removed early `return` statements inside `tab_single` and `tab_batch` so a validation error in one tab never interrupts rendering of the other tab.
   - Updated PCA `st.number_input` formatting from `%.4f` to `%.6f` to preserve input precision.
