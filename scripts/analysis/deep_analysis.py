import os
import sys
import json
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def deep_analysis(file_path=str(paths.METRICS_DIR / "token_metrics.jsonl")):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    print("=" * 80)
    print("DEEP ADAPTATION ANALYSIS")
    print("=" * 80)
    
    # 1. Pass Distribution
    print("\n## 1. Pass Distribution")
    print(df['pass'].value_counts().to_string())
    
    # 2. Per Task Type Accuracy
    print("\n## 2. Accuracy by Task Type")
    task_acc = df.groupby('task_type')['correct'].mean().sort_values()
    print(task_acc.to_string())
    
    # 3. K-Correctness Correlation
    print("\n## 3. K-Correctness Correlation (by Task Type)")
    for tt in df['task_type'].unique():
        sub = df[df['task_type'] == tt]
        if 'K' in sub and len(sub) > 2:
            corr = sub['K'].corr(sub['correct'])
            print(f"  {tt}: K-Correct r = {corr:.3f} (n={len(sub)})")
    
    # 4. Error Analysis: When model is wrong, what are the characteristics?
    print("\n## 4. Error Profile (Wrong Predictions)")
    wrong = df[df['correct'] == 0]
    right = df[df['correct'] == 1]
    
    print(f"  Total Wrong: {len(wrong)} / {len(df)} ({100*len(wrong)/len(df):.1f}%)")
    print(f"  Wrong - Mean K: {wrong['K'].mean():.4f}")
    print(f"  Right - Mean K: {right['K'].mean():.4f}")
    print(f"  Wrong - Mean z2: {wrong['z2'].mean():.4f}")
    print(f"  Right - Mean z2: {right['z2'].mean():.4f}")
    
    # 5. Pass-over-Pass Improvement
    print("\n## 5. Pass-over-Pass Accuracy (if multi-pass data exists)")
    pass_acc = df.groupby('pass')['correct'].mean()
    print(pass_acc.to_string())
    
    # 6. Hardest Task Types
    print("\n## 6. Hardest Task Types (Lowest Accuracy)")
    hardest = task_acc.head(3)
    print(hardest.to_string())
    
    print("\n" + "=" * 80)
    print("PAIN POINTS IDENTIFIED:")
    print("=" * 80)
    
    # Check if multi-pass data missing
    if df['pass'].nunique() == 1:
        print("[CRITICAL] Only Pass 0 data exists. Multi-pass adaptation NOT being measured.")
    
    # Check if K predicts correctness
    overall_corr = df['K'].corr(df['correct']) if 'K' in df else 0
    if abs(overall_corr) < 0.1:
        print(f"[WARNING] K does not predict correctness (r={overall_corr:.3f}). Gain is not driving learning.")
    
    # Check for task types with 0% accuracy
    zero_acc = task_acc[task_acc == 0]
    if len(zero_acc) > 0:
        print(f"[SEVERE] Task types with 0% accuracy: {list(zero_acc.index)}")

if __name__ == "__main__":
    deep_analysis()
