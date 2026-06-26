"""
Model Training Script
======================
Trains Logistic Regression, Decision Tree, and Random Forest classifiers.
Evaluates with Accuracy, Precision, Recall, F1, and ROC-AUC.
Serializes models, scaler, and feature names via joblib.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import preprocess_pipeline


def get_models():
    """
    Return a dictionary of model instances to train.
    
    Returns
    -------
    dict
        {model_name: model_instance}
    """
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0,
            solver='lbfgs'
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=8,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1
        )
    }


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model and return all metrics.
    
    Parameters
    ----------
    model : sklearn estimator
        Trained model.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True labels.
    
    Returns
    -------
    dict
        Dictionary of metric_name: score.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    return {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1 Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    }


def train_and_save_models(data_path=None):
    """
    Full training pipeline: preprocess data, train models, evaluate, and save.
    
    Parameters
    ----------
    data_path : str, optional
        Path to the dataset CSV. If None, uses default location.
    
    Returns
    -------
    dict
        Complete results including models, metrics, and preprocessing artifacts.
    """
    if data_path is None:
        data_path = os.path.join(PROJECT_ROOT, 'dataset', 'credit_scoring.csv')
    
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Preprocess data
    print("\n[*] Preprocessing data...")
    pipeline_result = preprocess_pipeline(data_path)
    
    X_train = pipeline_result['X_train']
    X_test = pipeline_result['X_test']
    y_train = pipeline_result['y_train']
    y_test = pipeline_result['y_test']
    scaler = pipeline_result['scaler']
    feature_names = pipeline_result['feature_names']
    
    print(f"   Train set: {X_train.shape[0]} samples")
    print(f"   Test set:  {X_test.shape[0]} samples")
    print(f"   Features:  {len(feature_names)}")
    
    # Train and evaluate models
    models = get_models()
    results = {}
    
    print("\n[*] Training models...\n")
    print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
    print("-" * 78)
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'model': model,
            'metrics': metrics,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'y_test': y_test
        }
        
        print(f"{name:<25} {metrics['Accuracy']:>10.4f} {metrics['Precision']:>10.4f} "
              f"{metrics['Recall']:>10.4f} {metrics['F1 Score']:>10.4f} {metrics['ROC-AUC']:>10.4f}")
    
    # Save artifacts
    print("\n[*] Saving models and artifacts...")
    
    for name, data in results.items():
        safe_name = name.lower().replace(' ', '_')
        model_path = os.path.join(models_dir, f'{safe_name}.joblib')
        joblib.dump(data['model'], model_path)
        print(f"   [OK] {name} -> {model_path}")
    
    # Save scaler and feature names
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.joblib'))
    joblib.dump(feature_names, os.path.join(models_dir, 'feature_names.joblib'))
    
    # Save label encoders
    if pipeline_result.get('label_encoders'):
        joblib.dump(pipeline_result['label_encoders'],
                    os.path.join(models_dir, 'label_encoders.joblib'))
    
    print("   [OK] Scaler -> scaler.joblib")
    print("   [OK] Feature names -> feature_names.joblib")
    
    print("\n[OK] All models trained and saved successfully!\n")
    
    return {
        'results': results,
        'pipeline': pipeline_result,
        'feature_names': feature_names,
        'scaler': scaler
    }


def main():
    """Run model training from command line."""
    print("=" * 60)
    print("  Credit Scoring Model - Training Pipeline")
    print("=" * 60)
    
    train_and_save_models()
    
    print("=" * 60)


if __name__ == '__main__':
    main()
