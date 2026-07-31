import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "loans_full_schema.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Target Columns
REGRESSION_TARGET = "interest_rate"
CLASSIFICATION_TARGET = "is_default"

# Post-issuance and metadata features that MUST be dropped to avoid data leakage
EXCLUDE_FEATURES = [
    # Target variables themselves
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    "loan_status",
    
    # Pre-determined bank risk grades (leakage for interest rate)
    "grade",
    "sub_grade",
    
    # Post-issuance tracking columns
    "issue_month",
    "balance",
    "paid_total",
    "paid_principal",
    "paid_interest",
    "paid_late_fees",
    "installment"  # installment is derived directly from loan_amount, term, and interest_rate
]

# High-cardinality feature to drop
HIGH_CARDINALITY_FEATURES = [
    "emp_title"
]

# Joint application specific features
JOINT_FEATURES = [
    "annual_income_joint",
    "verification_income_joint",
    "debt_to_income_joint"
]

# Missing value imputations
# Columns where missing values have a semantic meaning (e.g. months since delinquency)
SPECIAL_IMPUTE_COLS = {
    "months_since_last_delinq": 999.0,  # 999 means "never delinquent"
    "months_since_90d_late": 999.0,     # 999 means "never late"
    "months_since_last_credit_inquiry": 999.0,  # 999 means "no inquiry"
    "num_accounts_120d_past_due": 0.0,
    "emp_length": 0.0  # assume 0 years employment if missing
}
