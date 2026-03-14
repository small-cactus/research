import os
import sys
import pandas as pd
import numpy as np
import ast
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def parse_token_metrics(row_str):
    """Parse the string representation of token metrics list of tuples."""
    if pd.isna(row_str) or row_str == "":
        return []
    try:
        # It's a string representation of a list of tuples: "[(val, correct), ...]"
        return ast.literal_eval(row_str)
    except:
        return []

def main():
    token_metrics_path = paths.METRICS_DIR / "token_metrics.jsonl"
    print(f"Loading data from {token_metrics_path}...")
    data = []
    import json
    import os
    
    if not os.path.exists(token_metrics_path):
        print("Error: token_metrics.jsonl not found.")
        return

    with open(token_metrics_path, "r") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    # Redirect print to file
    import sys
    original_stdout = sys.stdout
    
    df = pd.DataFrame(data)
    # Feature Engineering: Log-transform heavy-tailed metrics
    if 'z2' in df.columns:
        df['log_z2'] = np.log1p(df['z2'])
        
    analysis_path = paths.REPORTS_DIR / "analysis_results.txt"
    os.makedirs(analysis_path.parent, exist_ok=True)
    with open(analysis_path, 'w') as f:
        sys.stdout = f
        
        print(f"Loaded {len(df)} token samples.")
        
        # Check if we have both classes
        if df['correct'].nunique() < 2:
            print("Error: Data only contains one class output (all correct or all wrong). Cannot parse.")
            return

        # Features to analyze
        features = ['z2', 'log_z2', 'z2_rank', 'delta_surprise', 'c', 'K']
        available_features = [f for f in features if f in df.columns]
        
        print(f"analyzing features: {available_features}")
        
        # 1. Individual ROC AUC Analysis
        print("\nIndividual Feature ROC AUC (ability to distinguish wrong vs correct):")
        # Note: For z2, higher is usually WRONG. ROC AUC > 0.5 means positive value = Class 1 (Correct).
        # Since z2 is error signal, we expect AUC < 0.5 (or > 0.5 if we flip it).
        # scikit-learn ROC AUC assumes higher score = probability of class 1.
        
        results = []
        for feat in available_features:
            # Drop NaNs
            sub_df = df[[feat, 'correct']].dropna()
            if len(sub_df) < 10: continue
            
            auc = roc_auc_score(sub_df['correct'], sub_df[feat])
            
            # Calculate optimal threshold (Max Youden's J = Sensitivity + Specificity - 1)
            fpr, tpr, thresholds = roc_auc_score(sub_df['correct'], sub_df[feat]) if False else (None, None, None) # Placeholder
            
            # We can just report AUC. 
            # If AUC < 0.5, it means higher value predicts WRONG (Class 0).
            # Which is what we expect for z2.
            
            print(f"  {feat:15s}: AUC = {auc:.4f}  (>0.5 means higher val -> Correct, <0.5 means higher val -> Wrong)")
            results.append((feat, auc))

        # 2. Logistic Regression (Multi-variate)
        print("\nLogistic Regression (predicting Correctness):")
        X = df[available_features].dropna()
        y = df.loc[X.index, 'correct']
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        clf = LogisticRegression(class_weight='balanced')
        clf.fit(X_scaled, y)
        
        print("Coefficients (Normalized):")
        for feat, coef in zip(available_features, clf.coef_[0]):
            print(f"  {feat:15s}: {coef:.4f}")
            
        print(f"  Intercept      : {clf.intercept_[0]:.4f}")
        
        # Prediction accuracy
        score = clf.score(X_scaled, y)
        print(f"Model Accuracy: {score:.4f}")
        
        # 3. Suggest Optimal Gating Formula
        # gate = Sigmoid( w1*z2 + w2*rank + ... + b )
        print("\nSuggested Gating Function (Sigmoid argument):")
        formula_parts = [f"{clf.intercept_[0]:.2f}"]
        for feat, coef in zip(available_features, clf.coef_[0]):
            formula_parts.append(f"({coef:+.2f} * {feat}_norm)")
        print("Logit = " + " + ".join(formula_parts))
        
    sys.stdout = original_stdout
    print("Analysis saved to analysis_results.txt")

if __name__ == "__main__":
    main()
