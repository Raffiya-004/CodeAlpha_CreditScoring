"""
Data Preprocessing Utilities
=============================
Handles data loading, cleaning, missing value imputation,
feature engineering, encoding, and train-test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_and_clean_data(filepath):
    """
    Load the CSV dataset and perform initial cleaning.
    
    - Drops duplicate rows
    - Reports missing values
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    
    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    dict
        Summary of cleaning operations performed.
    """
    df = pd.read_csv(filepath)
    
    cleaning_report = {
        'original_shape': df.shape,
        'duplicates_removed': 0,
        'missing_values_before': {},
        'missing_values_after': {}
    }
    
    # Track missing values before cleaning
    missing_before = df.isnull().sum()
    cleaning_report['missing_values_before'] = missing_before[missing_before > 0].to_dict()
    
    # Remove duplicates
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    cleaning_report['duplicates_removed'] = n_before - len(df)
    
    return df, cleaning_report


def handle_missing_values(df):
    """
    Impute missing values using appropriate strategies.
    
    - Numeric columns: median imputation
    - Categorical columns: mode imputation
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with potential missing values.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with missing values handled.
    dict
        Imputation details.
    """
    df = df.copy()
    imputation_details = {}
    
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                fill_value = df[col].median()
                strategy = 'median'
            else:
                fill_value = df[col].mode()[0]
                strategy = 'mode'
            
            df[col] = df[col].fillna(fill_value)
            imputation_details[col] = {
                'strategy': strategy,
                'fill_value': fill_value
            }
    
    return df, imputation_details


def engineer_features(df):
    """
    Perform feature engineering on the dataset.
    
    - Creates derived ratio features (if not already present)
    - Encodes categorical variables using Label Encoding
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with engineered features.
    dict
        Details of transformations applied.
    """
    df = df.copy()
    engineering_details = {'new_features': [], 'encoded_columns': []}
    
    # Create derived features if they don't exist
    if 'debt_to_income_ratio' not in df.columns and 'debt' in df.columns and 'income' in df.columns:
        df['debt_to_income_ratio'] = np.where(
            df['income'] > 0,
            (df['debt'] / df['income'] * 100).round(2),
            0
        )
        engineering_details['new_features'].append('debt_to_income_ratio')
    
    if 'loan_to_income_ratio' not in df.columns and 'loan_amount' in df.columns and 'income' in df.columns:
        df['loan_to_income_ratio'] = np.where(
            df['income'] > 0,
            (df['loan_amount'] / df['income'] * 100).round(2),
            0
        )
        engineering_details['new_features'].append('loan_to_income_ratio')
    
    # Encode categorical columns
    label_encoders = {}
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        engineering_details['encoded_columns'].append({
            'column': col,
            'mapping': dict(zip(le.classes_, le.transform(le.classes_)))
        })
    
    return df, engineering_details, label_encoders


def split_data(df, target_col='creditworthy', test_size=0.2, random_state=42):
    """
    Split data into train and test sets with stratification and scaling.
    
    Parameters
    ----------
    df : pd.DataFrame
        The processed DataFrame.
    target_col : str
        Name of the target column.
    test_size : float
        Fraction of data for testing.
    random_state : int
        Random seed.
    
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    feature_names = [col for col in df.columns if col != target_col]
    X = df[feature_names]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_names,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names,
        index=X_test.index
    )
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def preprocess_pipeline(filepath):
    """
    Run the full preprocessing pipeline.
    
    Parameters
    ----------
    filepath : str
        Path to the dataset CSV.
    
    Returns
    -------
    dict
        Dictionary containing all processed data and reports.
    """
    # Step 1: Load and clean
    df_raw, cleaning_report = load_and_clean_data(filepath)
    
    # Step 2: Handle missing values
    df_clean, imputation_details = handle_missing_values(df_raw)
    
    # Step 3: Feature engineering
    df_engineered, engineering_details, label_encoders = engineer_features(df_clean)
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test, scaler, feature_names = split_data(df_engineered)
    
    return {
        'df_raw': df_raw,
        'df_clean': df_clean,
        'df_engineered': df_engineered,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': feature_names,
        'label_encoders': label_encoders,
        'cleaning_report': cleaning_report,
        'imputation_details': imputation_details,
        'engineering_details': engineering_details
    }
