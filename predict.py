import os
import argparse
import joblib
import pandas as pd
import numpy as np
from src import config
from src.data_preprocessing import engineer_features

def load_saved_pipeline():
    """
    Loads saved preprocessor and trained models.
    """
    preprocessor_path = os.path.join(config.MODELS_DIR, "preprocessor.joblib")
    reg_model_path = os.path.join(config.MODELS_DIR, "regression_model.joblib")
    clf_model_path = os.path.join(config.MODELS_DIR, "classification_model.joblib")
    
    if not (os.path.exists(preprocessor_path) and os.path.exists(reg_model_path) and os.path.exists(clf_model_path)):
        raise FileNotFoundError(
            "Saved models or preprocessor not found! Please run train.py first to train models."
        )
        
    preprocessor = joblib.load(preprocessor_path)
    reg_model = joblib.load(reg_model_path)
    clf_model = joblib.load(clf_model_path)
    
    return preprocessor, reg_model, clf_model

def predict_single_applicant(applicant_data, preprocessor, reg_model, clf_model):
    """
    Generates prediction for a single applicant dataframe.
    """
    # Load raw feature columns list to align schema
    raw_features_path = os.path.join(config.MODELS_DIR, "raw_features.joblib")
    if os.path.exists(raw_features_path):
        raw_features = joblib.load(raw_features_path)
        applicant_data = applicant_data.copy()
        
        # Ensure all columns required for feature engineering and preprocessor exist
        for col in raw_features + ['annual_income_joint', 'debt_to_income_joint', 'verification_income_joint']:
            if col not in applicant_data.columns:
                applicant_data[col] = np.nan
    
    # Preprocess the data using the custom feature engineering
    processed_df = engineer_features(applicant_data)
    
    # Select and order features to match what preprocessor was fitted on
    if os.path.exists(raw_features_path):
        features_df = processed_df[raw_features]
    else:
        # Fallback drop logic
        exclude_cols = config.EXCLUDE_FEATURES
        features_df = processed_df.drop(columns=[c for c in exclude_cols if c in processed_df.columns], errors='ignore')
    
    # Run sklearn preprocessor pipeline
    X_processed = preprocessor.transform(features_df)
    
    # Predict interest rate
    pred_rate = reg_model.predict(X_processed)[0]
    
    # Predict default risk probability
    pred_prob = clf_model.predict_proba(X_processed)[0, 1]
    
    # Determine risk category based on default risk probability
    risk_label = "High Risk" if pred_prob >= 0.50 else "Low Risk"
    
    return pred_rate, pred_prob, risk_label

def main():
    parser = argparse.ArgumentParser(description="Predict Loan Interest Rate and Default Risk Probability.")
    parser.add_argument(
        "--sample", 
        action="store_true", 
        help="Run prediction on a random sample applicant from the dataset."
    )
    args = parser.parse_args()
    
    try:
        preprocessor, reg_model, clf_model = load_saved_pipeline()
    except FileNotFoundError as e:
        print(e)
        return
        
    if args.sample:
        # Load dataset
        if not os.path.exists(config.DATA_PATH):
            print(f"Dataset not found at {config.DATA_PATH}")
            return
            
        df = pd.read_csv(config.DATA_PATH)
        # Select a random row
        idx = np.random.randint(0, len(df))
        sample_row = df.iloc[[idx]].copy()
        
        # Keep copy of targets for actual comparison
        actual_status = sample_row['loan_status'].values[0]
        actual_rate = sample_row['interest_rate'].values[0]
        
        print("\n" + "=" * 60)
        print("SAMPLE APPLICANT PROFILE")
        print("=" * 60)
        print(f"Employment Title:  {sample_row['emp_title'].values[0]}")
        print(f"Emp Length (Years): {sample_row['emp_length'].values[0]}")
        print(f"State:              {sample_row['state'].values[0]}")
        print(f"Homeownership:      {sample_row['homeownership'].values[0]}")
        print(f"Annual Income:     ${sample_row['annual_income'].values[0]:,.2f}")
        print(f"Debt-to-Income:     {sample_row['debt_to_income'].values[0]}%")
        print(f"Loan Amount:       ${sample_row['loan_amount'].values[0]:,.2f}")
        print(f"Term:               {sample_row['term'].values[0]} months")
        print(f"Application Type:   {sample_row['application_type'].values[0]}")
        
        # Run prediction
        pred_rate, pred_prob, risk_label = predict_single_applicant(
            sample_row, preprocessor, reg_model, clf_model
        )
        
        print("\n" + "=" * 60)
        print("MODEL PREDICTIONS")
        print("=" * 60)
        print(f"Predicted Interest Rate:       {pred_rate:.2f}%  (Actual: {actual_rate}%)")
        print(f"Predicted Default Probability: {pred_prob * 100:.2f}%")
        print(f"Assigned Risk Status:         {risk_label}  (Actual Loan Status: '{actual_status}')")
        print("=" * 60 + "\n")
        
    else:
        print("No input provided. Use --sample to test prediction with a random row from dataset.")
        print("Example: python predict.py --sample")

if __name__ == "__main__":
    main()
