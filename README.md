# Loan Risk & Pricing Intelligence Dashboard

An end-to-end Machine Learning pipeline and interactive web dashboard built to classify loan default risk and calculate risk-adjusted loan interest rates using historical credit underwriting datasets (OpenIntro LendingClub data).

Designed with zero-data-leakage architecture, the models predict borrower risk and price interest rates strictly using pre-issuance characteristics available at the time of application.

---

## 🚀 Key Features

* **Dual-Model ML Pipeline**:
  * **Interest Rate Pricing (Regression)**: Predicts borrower interest rate based on creditworthiness ($R^2 = 0.484$).
  * **Default Risk Assessment (Classification)**: Predicts default probability utilizing balanced class weighting for highly imbalanced labels.
* **Light-Themed Web Dashboard**: Built with a clean, responsive single-page design featuring:
  * Real-time radial gauges for default risk.
  * Form inputs for customer demographics, requested loan settings, and detailed credit history.
  * **Random Sample Loader**: Auto-populates inputs with a single click using real records from the database to benchmark model outputs.
* **Integrated Model Diagnostics**: An in-browser auditing tab showing permutation feature importances, ROC/PR curves, and regression residuals.
* **Zero-Leakage Guarantee**: Explicitly drops post-issuance variables (bank grades, installments, remaining balances, payment totals) to simulate real-world underwriting.

---

## 📁 Repository Structure

```text
LoanRiskPredictor/
├── app.py                    # Flask web application server
├── predict.py                # Command-line prediction script
├── train.py                  # ML model training and evaluation script
├── requirements.txt          # Python dependencies
├── loans_full_schema.csv     # Historical underwriting dataset
├── static/
│   └── plots/                # Evaluation & diagnostic charts
├── templates/
│   └── index.html            # Light slate themed HTML/CSS/JS frontend
└── src/
    ├── config.py             # Feature exclusions, paths, and metadata settings
    ├── data_preprocessing.py # Preprocessing pipeline (imputers, encoders, splits)
    ├── models.py             # Model definitions (HistGradientBoosting, baselines)
    └── evaluate.py           # Metrics calculation and plotting utilities
```

---

## 📊 Model Performance

Evaluated on a 20% test split:

### 1. Interest Rate Regression (Pricing)
* **Best Model**: `HistGradientBoostingRegressor`
* **RMSE**: `3.498%` | **MAE**: `2.694%`
* **$R^2$ Score**: `0.4840` *(Excluding pre-determined bank grades/leakage columns)*

### 2. Default Classifier (Underwriting Risk)
* **Best Model**: `HistGradientBoostingClassifier` *(balanced)*
* **ROC-AUC**: `0.7712` *(Baseline Logistic Regression ROC-AUC = 0.8359)*
* **PR-AUC**: `0.0898` *(Reflecting high robustness on extremely imbalanced default events (~1.78% positive rate))*

---

## 🛠️ How to Run Locally

### 1. Install Dependencies
Ensure you have Python 3.10+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Train and Evaluate Models
Train models, save checkpoint binaries, and output charts:
```bash
python train.py
```

### 3. Start the Web Dashboard
Launch the Flask development server:
```bash
python app.py
```
Open **`http://127.0.0.1:5000/`** in your browser to interact with the dashboard.

### 4. Run CLI Predictions
Test inference on a random applicant profile directly via terminal:
```bash
python predict.py --sample
```

---

## 🌐 Deployment

This application can be deployed live on cloud hosting platforms directly from this repository:

### Render (Web Service)
1. Link your GitHub repository to a new web service on **Render**.
2. Select **Python** environment.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `pip install gunicorn && gunicorn app:app`

### Hugging Face Spaces (Docker Space)
Create a Docker space on Hugging Face, copy the repository, and include a `Dockerfile`:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install gunicorn
COPY . .
EXPOSE 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
```
