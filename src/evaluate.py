import os
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, roc_curve, confusion_matrix
)
from sklearn.inspection import permutation_importance
from src import config

def evaluate_regression(models_dict, X_test, y_test):
    """
    Computes RMSE, MAE, and R^2 for each regression model.
    """
    results = []
    for name, model in models_dict.items():
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2 Score": r2
        })
    return pd.DataFrame(results)

def evaluate_classification(models_dict, X_test, y_test):
    """
    Computes Accuracy, Precision, Recall, F1-Score, ROC-AUC, and PR-AUC.
    """
    results = []
    for name, model in models_dict.items():
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        # PR-AUC calculation
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, probs)
        pr_auc = auc(recall_vals, precision_vals)
        
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
            "F1-Score": f1_score(y_test, preds, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probs),
            "PR-AUC": pr_auc
        })
    return pd.DataFrame(results)

def generate_and_save_plots(models_dict_reg, models_dict_clf, X_test, y_test_reg, y_test_clf, feature_names):
    """
    Generates and saves performance charts using Matplotlib and Seaborn.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style="whitegrid")
    except ImportError:
        print("Matplotlib or Seaborn not available. Skipping visual plots.")
        return

    print("Generating performance visualizations...")

    # 1. Classification: ROC and PR Curves
    plt.figure(figsize=(14, 6))
    
    # Left subplot: ROC Curve
    plt.subplot(1, 2, 1)
    for name, model in models_dict_clf.items():
        probs = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_clf, probs)
        roc_auc = roc_auc_score(y_test_clf, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Default Classification)")
    plt.legend(loc="lower right")

    # Right subplot: Precision-Recall Curve
    plt.subplot(1, 2, 2)
    for name, model in models_dict_clf.items():
        probs = model.predict_proba(X_test)[:, 1]
        precision_vals, recall_vals, _ = precision_recall_curve(y_test_clf, probs)
        pr_auc = auc(recall_vals, precision_vals)
        plt.plot(recall_vals, precision_vals, label=f"{name} (PR-AUC = {pr_auc:.3f})")
        
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Default Classification)")
    plt.legend(loc="lower left")
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, "classification_evaluation.png"), dpi=150)
    plt.close()
    print("- Classification curves saved to plots/classification_evaluation.png")

    # 2. Regression: Actual vs. Predicted & Residuals (for Gradient Boosting Regressor)
    gb_reg_name = "Gradient Boosting Regressor"
    if gb_reg_name in models_dict_reg:
        model = models_dict_reg[gb_reg_name]
        preds = model.predict(X_test)
        residuals = y_test_reg - preds
        
        plt.figure(figsize=(14, 5))
        
        # Left subplot: Actual vs Predicted
        plt.subplot(1, 2, 1)
        plt.scatter(y_test_reg, preds, alpha=0.3, color='royalblue')
        plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
        plt.xlabel("Actual Interest Rate (%)")
        plt.ylabel("Predicted Interest Rate (%)")
        plt.title("Actual vs. Predicted Interest Rate")
        
        # Right subplot: Residual plot
        plt.subplot(1, 2, 2)
        plt.scatter(preds, residuals, alpha=0.3, color='forestgreen')
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        plt.xlabel("Predicted Interest Rate (%)")
        plt.ylabel("Residuals")
        plt.title("Residuals vs. Predictions")
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.PLOTS_DIR, "regression_diagnostics.png"), dpi=150)
        plt.close()
        print("- Regression diagnostics saved to plots/regression_diagnostics.png")

    # 3. Permutation Feature Importance for Gradient Boosting Classifier
    gb_clf_name = "Gradient Boosting Classifier"
    if gb_clf_name in models_dict_clf:
        model = models_dict_clf[gb_clf_name]
        print("Calculating permutation feature importance (this might take a minute)...")
        # Compute permutation importance on test set
        r = permutation_importance(model, X_test, y_test_clf, n_repeats=5, random_state=42, n_jobs=-1)
        
        # Sort and get top features
        sorted_idx = r.importances_mean.argsort()[::-1]
        top_n = min(15, len(feature_names))
        top_idx = sorted_idx[:top_n]
        
        top_features = [feature_names[i] for i in top_idx]
        top_importances = r.importances_mean[top_idx]
        top_errors = r.importances_std[top_idx]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=top_importances, 
            y=top_features, 
            errorbar=None, 
            palette="viridis"
        )
        plt.errorbar(
            x=top_importances, 
            y=range(len(top_features)), 
            xerr=top_errors, 
            fmt='none', 
            c='black', 
            capsize=3
        )
        plt.xlabel("Decrease in Accuracy (Permutation Importance)")
        plt.title("Top 15 Feature Importances (Gradient Boosting Classifier)")
        plt.tight_layout()
        plt.savefig(os.path.join(config.PLOTS_DIR, "feature_importance.png"), dpi=150)
        plt.close()
        print("- Feature importance saved to plots/feature_importance.png")
