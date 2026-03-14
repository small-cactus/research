import os
import sys
import json
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def analyze(file_path=str(paths.METRICS_DIR / "token_metrics.jsonl")):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    # Global Metrics
    print(f"Total Tokens: {len(df)}")
    
    # 1. Gain Stability
    mean_k = df['K'].mean() if 'K' in df else 0
    min_k = df['K'].min() if 'K' in df else 0
    collapse_rate = (df['K'] < 0.01).mean() * 100 if 'K' in df else 0
    
    # 2. Surprise Handling
    mean_z2 = df['z2'].mean()
    max_z2 = df['z2'].max()
    median_z2 = df['z2'].median()
    
    # 3. Correlation (Performance)
    # Correlation between K and Correctness? Higher K -> Better learning?
    if 'correct' in df and 'K' in df:
        k_corr_corr = df['K'].corr(df['correct'])
    else:
        k_corr_corr = 0
        
    print(f"\n# Stability Report")
    print(f"- **Mean Gain (K)**: {mean_k:.4f}")
    print(f"- **Collapse Rate (K<0.01)**: {collapse_rate:.2f}%")
    print(f"- **Mean Surprise (z2)**: {mean_z2:.4f}")
    print(f"- **Max Surprise (z2)**: {max_z2:.4f}")
    print(f"- **K-Correct Correlation**: {k_corr_corr:.4f}")

    # Per Task Type
    if 'task_type' in df:
        print("\n## Per Task Type")
        grp = df.groupby('task_type').agg({
            'K': ['mean', lambda x: (x<0.01).mean()*100],
            'z2': ['mean', 'max'],
            'correct': 'mean'
        })
        grp.columns = ['Mean K', 'Collapse(%)', 'Mean z2', 'Max z2', 'Accuracy']
        print(grp.to_markdown())

if __name__ == "__main__":
    analyze()
