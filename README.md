# PayShield AI – Intelligent Payment Fraud Detection System

Streamlit web application converted from `PayShield_AI.ipynb` using a clean,
leakage-free **Bernoulli Naive Bayes (`BernoulliNB`)** scikit-learn pipeline.

## Project Structure

```text
PayShield_AI/
├── app.py              # Multi-page Streamlit UI (Dashboard, Fraud Detection, Analytics, Model Performance)
├── model.py            # Shared preprocessing, training, evaluation & inference pipeline
├── requirements.txt    # Python dependencies
├── data/               # Place transactions_test.csv here
├── model/              # Saved model bundle (.joblib) & evaluation metrics (.json)
└── assets/
    ├── style.css       # Dark navy / white / blue / cyan theme
    └── logo.svg        # PayShield AI shield icon
```

## Key Fixes from `PayShield_AI.ipynb`

1. **Removed Target & Post-Auth Data Leakage**: Excluded `is_fraud` (target) and `post_auth_risk_score` (unavailable before decision time) as well as raw IDs (`transaction_id`, `customer_id`, `merchant_id`).
2. **Strict Train/Test Ordering**: Applies a stratified 80/20 split *before* fitting imputers, quantile discretizers, encoders, or `BernoulliNB`.
3. **Training-Serving Parity**: Both `model.py` training and `app.py` live prediction call the exact same `extract_model_features()` + saved `Pipeline`.
4. **Fixed `BernoulliNB` on Continuous Features**: Replaces default `binarize=0.0` (which mapped nearly all positive values to `1` and predicted 0 frauds) with training-fit quantile binning (`KBinsDiscretizer`) while keeping **Bernoulli Naive Bayes** as the validated model.
5. **Honest Imbalance-Aware Metrics**: Reports both binary fraud-class (`pos_label=1`) and weighted/macro metrics, Confusion Matrix, ROC-AUC, and PR-AUC — never hiding 0% fraud recall behind 98% weighted accuracy.

## How to Run Locally on Windows

1. Open Command Prompt or PowerShell inside `PayShield_AI/`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy your dataset `transactions_test.csv` into `PayShield_AI/data/` (or upload it directly inside the Streamlit app sidebar).
3. Train the model (optional if you upload via the UI):
   ```powershell
   python model.py
   ```
4. Launch the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
   The app opens in your browser at `http://localhost:8501`.
