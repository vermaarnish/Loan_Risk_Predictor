import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from src import config

def load_data(filepath=config.DATA_PATH):
    """
    Loads dataset and creates classification target.
    """
    df = pd.read_csv(filepath)
    # Define classification target: 0 = Safe, 1 = Risky
    # Risky: In Grace Period, Late (31-120 days), Late (16-30 days), Charged Off
    risky_statuses = ['Charged Off', 'Late (31-120 days)', 'Late (16-30 days)', 'In Grace Period']
    df[config.CLASSIFICATION_TARGET] = df['loan_status'].apply(
        lambda x: 1 if x in risky_statuses else 0
    )
    return df

def engineer_features(df):
    """
    Applies custom feature engineering.
    """
    df = df.copy()
    
    # Ensure joint columns exist in the input dataframe (e.g. for inference payloads)
    for col in ['annual_income_joint', 'debt_to_income_joint', 'verification_income_joint']:
        if col not in df.columns:
            df[col] = np.nan
    
    # 1. Combine joint and individual application income and debt-to-income
    # If it is a joint application, use joint values; otherwise, use individual values.
    is_joint = df['application_type'].str.lower() == 'joint'
    
    df['combined_annual_income'] = np.where(
        is_joint,
        df['annual_income_joint'].fillna(df['annual_income']),
        df['annual_income']
    )
    
    df['combined_dti'] = np.where(
        is_joint,
        df['debt_to_income_joint'].fillna(df['debt_to_income']),
        df['debt_to_income']
    )
    
    df['combined_verified_income'] = np.where(
        is_joint,
        df['verification_income_joint'].fillna(df['verified_income']),
        df['verified_income']
    )
    
    # 2. Add flag indicating if it was a joint application
    df['is_joint_app'] = is_joint.astype(int)
    
    # 3. Create historical delinquency risk flag
    df['has_delinq_history'] = (df['delinq_2y'] > 0).astype(int)
    
    # 4. Fill custom columns where NA has a semantic meaning (from config)
    for col, value in config.SPECIAL_IMPUTE_COLS.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)
            
    # Drop joint features that were combined to avoid redundancy
    cols_to_drop = config.JOINT_FEATURES + config.HIGH_CARDINALITY_FEATURES
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    return df

def get_preprocessing_pipeline(categorical_cols, numerical_cols):
    """
    Builds a scikit-learn ColumnTransformer pipeline for imputation,
    scaling, and one-hot encoding.
    """
    # Numerical pipeline: impute remaining missing values with median, scale features
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical pipeline: impute missing with 'unknown', one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Bundle preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )
    
    return preprocessor

def prepare_datasets(df, test_size=0.2, random_state=42):
    """
    Performs feature engineering, train-test splitting, and fits the preprocessing pipeline.
    Returns:
        X_train_proc, X_test_proc, y_train_reg, y_test_reg, y_train_clf, y_test_clf, preprocessor, feature_names
    """
    # Apply feature engineering
    df_engineered = engineer_features(df)
    
    # Separate features and targets
    y_reg = df_engineered[config.REGRESSION_TARGET]
    y_clf = df_engineered[config.CLASSIFICATION_TARGET]
    
    # Select features (excluding target, post-issuance leakage, and metadata)
    exclude_cols = config.EXCLUDE_FEATURES
    X = df_engineered.drop(columns=[c for c in exclude_cols if c in df_engineered.columns])
    
    # Save the list of raw features before preprocessing for inference alignment
    import joblib
    import os
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    joblib.dump(X.columns.tolist(), os.path.join(config.MODELS_DIR, "raw_features.joblib"))
    
    # Identify numerical and categorical columns
    categorical_cols = []
    numerical_cols = []
    
    for col in X.columns:
        if pd.api.types.is_string_dtype(X[col]) or pd.api.types.is_object_dtype(X[col]):
            categorical_cols.append(col)
        else:
            numerical_cols.append(col)
            
    print(f"Features: {len(numerical_cols)} numerical, {len(categorical_cols)} categorical.")
    
    # Train-test split
    # Stratify split by default risk classification to preserve class distribution
    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=test_size, random_state=random_state, stratify=y_clf
    )
    
    # Initialize and fit preprocessing pipeline on training data
    preprocessor = get_preprocessing_pipeline(categorical_cols, numerical_cols)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    
    # Get feature names after one-hot encoding
    # Handle category mapping
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    encoded_cat_names = cat_encoder.get_feature_names_out(categorical_cols)
    feature_names = list(numerical_cols) + list(encoded_cat_names)
    
    return X_train_proc, X_test_proc, y_train_reg, y_test_reg, y_train_clf, y_test_clf, preprocessor, feature_names
