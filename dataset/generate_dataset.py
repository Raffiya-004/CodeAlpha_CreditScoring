"""
Credit Scoring Dataset Generator
================================
Generates a realistic synthetic credit scoring dataset with 1500+ records.
Features realistic correlations between financial attributes and creditworthiness.
"""

import numpy as np
import pandas as pd
import os

def generate_credit_dataset(n_samples=1500, random_state=42):
    """
    Generate a synthetic credit scoring dataset with realistic feature distributions
    and correlations between features and the target variable.
    
    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    pd.DataFrame
        Generated dataset with features and target column 'creditworthy'.
    """
    np.random.seed(random_state)
    
    # --- Core Demographics ---
    age = np.random.normal(42, 12, n_samples).clip(18, 75).astype(int)
    
    education_levels = ['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate']
    education_weights = [0.25, 0.15, 0.35, 0.18, 0.07]
    education_level = np.random.choice(education_levels, n_samples, p=education_weights)
    
    # Education affects income
    edu_multiplier = {
        'High School': 0.7, 'Associate': 0.85, 'Bachelor': 1.0,
        'Master': 1.25, 'Doctorate': 1.5
    }
    edu_mult = np.array([edu_multiplier[e] for e in education_level])
    
    # --- Financial Features ---
    base_income = np.random.lognormal(10.8, 0.6, n_samples)
    income = (base_income * edu_mult).clip(15000, 350000).astype(int)
    
    # Employment length correlated with age
    max_emp = (age - 18).clip(0)
    employment_length = (np.random.beta(2, 3, n_samples) * max_emp).clip(0).astype(int)
    
    # Credit history length correlated with age
    max_credit_hist = (age - 18).clip(0)
    credit_history_length = (np.random.beta(2.5, 2, n_samples) * max_credit_hist).clip(0).astype(int)
    
    # Debt — inversely related to discipline (randomized)
    debt_ratio_base = np.random.beta(2, 5, n_samples)
    debt = (income * debt_ratio_base * np.random.uniform(0.5, 2.5, n_samples)).clip(0, 500000).astype(int)
    
    # Loan amount
    loan_amount = (income * np.random.uniform(0.1, 3.0, n_samples)).clip(1000, 500000).astype(int)
    
    # Number of credit lines
    num_credit_lines = np.random.poisson(4, n_samples).clip(0, 20)
    
    # Number of late payments — higher for risky profiles
    late_payment_base = np.random.exponential(1.5, n_samples)
    num_late_payments = late_payment_base.clip(0, 15).astype(int)
    
    # Credit utilization (0-100%)
    credit_utilization = np.random.beta(2, 3, n_samples) * 100
    credit_utilization = credit_utilization.clip(0, 100).round(1)
    
    # Binary features
    has_mortgage = np.random.choice([0, 1], n_samples, p=[0.45, 0.55])
    has_default_history = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
    
    # --- Derived Features ---
    debt_to_income_ratio = np.where(income > 0, (debt / income * 100).round(2), 0)
    loan_to_income_ratio = np.where(income > 0, (loan_amount / income * 100).round(2), 0)
    
    # --- Target Variable (Creditworthy) ---
    # Create a realistic scoring function
    score = np.zeros(n_samples, dtype=float)
    
    # Positive factors
    score += np.where(income > 60000, 1.5, 0)
    score += np.where(income > 100000, 1.0, 0)
    score += np.where(employment_length > 3, 1.2, 0)
    score += np.where(employment_length > 8, 0.8, 0)
    score += np.where(credit_history_length > 5, 1.0, 0)
    score += np.where(credit_history_length > 15, 0.5, 0)
    score += np.where(age > 25, 0.5, 0)
    score += np.where(education_level == 'Master', 0.5, 0)
    score += np.where(education_level == 'Doctorate', 0.7, 0)
    score += np.where(education_level == 'Bachelor', 0.3, 0)
    
    # Negative factors
    score -= np.where(debt_to_income_ratio > 40, 1.5, 0)
    score -= np.where(debt_to_income_ratio > 60, 1.5, 0)
    score -= np.where(loan_to_income_ratio > 200, 1.0, 0)
    score -= np.where(num_late_payments > 2, 1.2, 0)
    score -= np.where(num_late_payments > 5, 1.5, 0)
    score -= np.where(credit_utilization > 50, 0.8, 0)
    score -= np.where(credit_utilization > 75, 1.0, 0)
    score -= np.where(has_default_history == 1, 2.5, 0)
    score -= np.where(num_credit_lines > 10, 0.5, 0)
    
    # Add noise
    score += np.random.normal(0, 1.2, n_samples)
    
    # Convert to binary (threshold at median for ~balanced classes)
    threshold = np.percentile(score, 35)  # ~65% creditworthy
    creditworthy = (score > threshold).astype(int)
    
    # --- Build DataFrame ---
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'debt': debt,
        'loan_amount': loan_amount,
        'credit_history_length': credit_history_length,
        'employment_length': employment_length,
        'num_credit_lines': num_credit_lines,
        'num_late_payments': num_late_payments,
        'credit_utilization': credit_utilization,
        'debt_to_income_ratio': debt_to_income_ratio,
        'loan_to_income_ratio': loan_to_income_ratio,
        'has_mortgage': has_mortgage,
        'has_default_history': has_default_history,
        'education_level': education_level,
        'creditworthy': creditworthy
    })
    
    # --- Inject Missing Values (~5%) ---
    cols_with_missing = ['income', 'debt', 'employment_length', 'credit_utilization',
                         'num_late_payments', 'credit_history_length']
    for col in cols_with_missing:
        mask = np.random.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan
    
    return df


def main():
    """Generate and save the credit scoring dataset."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, 'credit_scoring.csv')
    
    print("=" * 60)
    print("  Credit Scoring Dataset Generator")
    print("=" * 60)
    
    df = generate_credit_dataset(n_samples=1500)
    df.to_csv(output_path, index=False)
    
    print("\n[OK] Dataset generated successfully!")
    print(f"Saved to: {output_path}")
    print(f"Shape: {df.shape}")
    print("\n--- Class Distribution ---")
    print(df['creditworthy'].value_counts().to_string())
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string())
    print("\n--- Sample Records ---")
    print(df.head().to_string())
    print("=" * 60)


if __name__ == '__main__':
    main()
