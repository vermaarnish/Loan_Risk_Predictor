from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GridSearchCV

def train_regression_models(X_train, y_train):
    """
    Trains regression models: Ridge baseline and HistGradientBoostingRegressor.
    Returns:
        dictionary of trained models
    """
    print("Training Regression Models...")
    
    # 1. Ridge Baseline
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    print("Ridge baseline trained.")
    
    # 2. HistGradientBoostingRegressor
    # Use robust defaults to avoid overfitting while maintaining capacity
    hgb_reg = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42
    )
    hgb_reg.fit(X_train, y_train)
    print("HistGradientBoostingRegressor trained.")
    
    return {
        "Ridge Baseline": ridge,
        "Gradient Boosting Regressor": hgb_reg
    }

def train_classification_models(X_train, y_train):
    """
    Trains classification models: LogisticRegression and HistGradientBoostingClassifier.
    Utilizes class weight balancing to handle the highly imbalanced default risk (1.78%).
    Returns:
        dictionary of trained models
    """
    print("Training Classification Models...")
    
    # 1. LogisticRegression (with balanced class weights)
    log_reg = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        C=0.1,
        random_state=42
    )
    log_reg.fit(X_train, y_train)
    print("Logistic Regression baseline trained.")
    
    # 2. HistGradientBoostingClassifier (with balanced class weights)
    hgb_clf = HistGradientBoostingClassifier(
        class_weight='balanced',
        learning_rate=0.05,
        max_iter=150,
        max_depth=5,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=42
    )
    hgb_clf.fit(X_train, y_train)
    print("HistGradientBoostingClassifier trained.")
    
    return {
        "Logistic Regression Baseline": log_reg,
        "Gradient Boosting Classifier": hgb_clf
    }
