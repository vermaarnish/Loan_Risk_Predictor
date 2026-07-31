import os
import joblib
import pandas as pd
from src import config
from src.data_preprocessing import load_data, prepare_datasets
from src.models import train_regression_models, train_classification_models
from src.evaluate import evaluate_regression, evaluate_classification, generate_and_save_plots

def main():
    print("=" * 60)
    print("Starting Loan Risk Predictor Training Pipeline")
    print("=" * 60)
    
    # 1. Load data
    print(f"Loading dataset from: {config.DATA_PATH}")
    df = load_data()
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    
    # 2. Preprocess data and split into train/test sets
    print("\nPreparing datasets (feature engineering and preprocessing)...")
    (X_train, X_test, 
     y_train_reg, y_test_reg, 
     y_train_clf, y_test_clf, 
     preprocessor, feature_names) = prepare_datasets(df)
    
    print(f"Train features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")
    
    # Save the fitted preprocessor pipeline
    preprocessor_path = os.path.join(config.MODELS_DIR, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Saved fitted preprocessor to: {preprocessor_path}")
    
    # 3. Train Regression Models (predict interest rate)
    print("\n" + "-" * 40)
    reg_models = train_regression_models(X_train, y_train_reg)
    
    # Save the best regression model
    best_reg_model = reg_models["Gradient Boosting Regressor"]
    reg_model_path = os.path.join(config.MODELS_DIR, "regression_model.joblib")
    joblib.dump(best_reg_model, reg_model_path)
    print(f"Saved best regression model to: {reg_model_path}")
    
    # 4. Train Classification Models (predict default risk)
    print("\n" + "-" * 40)
    clf_models = train_classification_models(X_train, y_train_clf)
    
    # Save the best classification model
    best_clf_model = clf_models["Gradient Boosting Classifier"]
    clf_model_path = os.path.join(config.MODELS_DIR, "classification_model.joblib")
    joblib.dump(best_clf_model, clf_model_path)
    print(f"Saved best classification model to: {clf_model_path}")
    
    # Save the list of feature names for inference verification
    feature_names_path = os.path.join(config.MODELS_DIR, "feature_names.joblib")
    joblib.dump(feature_names, feature_names_path)
    
    # 5. Evaluate Models
    print("\n" + "-" * 40)
    print("Evaluating Regression Models (Interest Rate)...")
    reg_eval = evaluate_regression(reg_models, X_test, y_test_reg)
    print(reg_eval.to_string(index=False))
    
    print("\nEvaluating Classification Models (Default Risk)...")
    clf_eval = evaluate_classification(clf_models, X_test, y_test_clf)
    print(clf_eval.to_string(index=False))
    
    # Save evaluation summary to a text file
    eval_report_path = os.path.join(config.BASE_DIR, "evaluation_report.txt")
    with open(eval_report_path, "w") as f:
        f.write("=== REGRESSION MODEL EVALUATION ===\n")
        f.write(reg_eval.to_string(index=False))
        f.write("\n\n=== CLASSIFICATION MODEL EVALUATION ===\n")
        f.write(clf_eval.to_string(index=False))
    print(f"\nSaved evaluation metrics report to: {eval_report_path}")
    
    # 6. Generate and Save Plots
    generate_and_save_plots(
        reg_models, clf_models, X_test, y_test_reg, y_test_clf, feature_names
    )
    
    print("\n" + "=" * 60)
    print("Training Pipeline Completed Successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
