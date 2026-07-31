import os
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from predict import load_saved_pipeline, predict_single_applicant
from src import config

app = Flask(__name__)

# Load pipeline at startup
try:
    preprocessor, reg_model, clf_model = load_saved_pipeline()
    print("Preprocessors and ML models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    preprocessor, reg_model, clf_model = None, None, None

# Load dataset for sampling
try:
    df_data = pd.read_csv(config.DATA_PATH)
    print(f"Dataset loaded for sampling. Total rows: {df_data.shape[0]}")
except Exception as e:
    print(f"Error loading dataset: {e}")
    df_data = None

@app.route("/")
def index():
    """
    Serves the main dashboard page.
    """
    return render_template("index.html")

@app.route("/api/sample", methods=["GET"])
def get_sample():
    """
    Fetches a random applicant from the dataset, filters pre-issuance features,
    and returns it along with true values for comparison.
    """
    if df_data is None:
        return jsonify({"error": "Dataset not loaded"}), 500
        
    # Get a random row
    idx = np.random.randint(0, len(df_data))
    row = df_data.iloc[[idx]].copy()
    
    # Store target columns for verification
    actual_rate = float(row[config.REGRESSION_TARGET].values[0])
    actual_status = str(row["loan_status"].values[0])
    
    # Replace NaN values with None/null for JSON transmission
    # Use standard replace to handle pandas 3.0+ NAs
    row_clean = row.replace({np.nan: None})
    
    # Convert row to dictionary
    applicant_dict = row_clean.iloc[0].to_dict()
    
    return jsonify({
        "applicant_profile": applicant_dict,
        "actual_interest_rate": actual_rate,
        "actual_loan_status": actual_status
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Receives applicant parameters, runs inference through models, and returns results.
    """
    if not all([preprocessor, reg_model, clf_model]):
        return jsonify({"error": "ML Models not initialized properly on server."}), 500
        
    try:
        input_data = request.json
        if not input_data:
            return jsonify({"error": "No input data provided"}), 400
            
        # Convert dictionary to DataFrame
        applicant_df = pd.DataFrame([input_data])
        
        # Run prediction
        pred_rate, pred_prob, risk_label = predict_single_applicant(
            applicant_df, preprocessor, reg_model, clf_model
        )
        
        return jsonify({
            "success": True,
            "predicted_interest_rate": float(pred_rate),
            "predicted_default_probability": float(pred_prob),
            "assigned_risk_status": risk_label
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    # Start local server on port 5000
    app.run(host="127.0.0.1", port=5000, debug=True)
