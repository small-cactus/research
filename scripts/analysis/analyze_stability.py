import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def analyze_stability(jsonl_path=str(paths.METRICS_DIR / "token_metrics.jsonl"), output_dir=str(paths.PLOTS_DIR / "stability")):
    if not os.path.exists(jsonl_path):
        print(f"Error: {jsonl_path} not found.")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    data = []
    with open(jsonl_path, "r") as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass
    
    print(f"Loaded {len(data)} data points from {jsonl_path}")
    
    # Convert to DataFrame for easier grouping
    # Fields: task_type, pass, correct, z2, K, c...
    df = pd.DataFrame(data)
    
    if df.empty:
        print("No data found.")
        return

    # 1. Plot Accuracy per Pass per Task Type
    task_types = df['task_type'].unique()
    
    plt.figure(figsize=(10, 6))
    
    summary_stats = []

    for tt in sorted(task_types):
        task_df = df[df['task_type'] == tt]
        
        # Group by pass and calculate mean accuracy
        pass_groups = task_df.groupby('pass')['correct'].mean()
        
        # Sort index just in case
        pass_groups = pass_groups.sort_index()
        
        x = pass_groups.index.tolist()
        y = pass_groups.values.tolist()
        
        plt.plot(x, y, marker='o', label=tt)
        
        # Record stats
        if len(y) > 0:
            start_acc = y[0]
            end_acc = y[-1]
            gain = end_acc - start_acc
            summary_stats.append({
                "Task": tt,
                "Start Acc": start_acc,
                "End Acc": end_acc,
                "Gain": gain
            })

    plt.title("Learning Curves: Accuracy vs Pass Index")
    plt.xlabel("Pass Index")
    plt.ylabel("Token Accuracy")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{output_dir}/learning_curves.png")
    plt.close()
    
    # 2. Print Summary Table
    print("\n" + "="*60)
    print(f"{'Task Type':<15} | {'Start Acc':<10} | {'End Acc':<10} | {'Gain':<10}")
    print("-" * 60)
    for stat in summary_stats:
        print(f"{stat['Task']:<15} | {stat['Start Acc']:<10.3f} | {stat['End Acc']:<10.3f} | {stat['Gain']:<+10.3f}")
    print("="*60 + "\n")
    
    # 3. Calculate "Noise" (Volatility)
    # Define noise as sum of absolute differences between consecutive passes
    # A smooth curve (monotonic) has volatility = abs(total_change)
    # A zig-zag curve has high volatility
    
    print("Stability Analysis (Volatility):")
    print(f"{'Task Type':<15} | {'Volatility':<10} | {'Status':<15}")
    print("-" * 60)
    
    for tt in sorted(task_types):
        task_df = df[df['task_type'] == tt]
        pass_groups = task_df.groupby('pass')['correct'].mean().sort_index().values
        
        volatility = 0.0
        if len(pass_groups) > 1:
            diffs = np.diff(pass_groups)
            volatility = np.sum(np.abs(diffs))
        
        status = "Stable"
        if volatility > abs(pass_groups[-1] - pass_groups[0]) + 0.1:
            status = "Noisy"
        
        print(f"{tt:<15} | {volatility:<10.3f} | {status:<15}")
    print("="*60 + "\n")

if __name__ == "__main__":
    analyze_stability()
