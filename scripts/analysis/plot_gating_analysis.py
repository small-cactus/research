import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def main():
    token_metrics_path = paths.METRICS_DIR / "token_metrics.jsonl"
    if not os.path.exists(token_metrics_path):
        print(f"{token_metrics_path} not found.")
        return

    data = []
    with open(token_metrics_path, "r") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    if 'z2' in df.columns:
        df['log_z2'] = np.log1p(df['z2'])
    
    # Filter reasonable range for plots
    df = df[df['log_z2'] < 10] 
    
    plt.figure(figsize=(15, 5))
    
    # 1. z2 Distribution
    plt.subplot(1, 3, 1)
    sns.histplot(data=df, x='z2', hue='correct', log_scale=True, element="step", stat="density", common_norm=False)
    plt.title("z2 Distribution (Log Scale)")
    plt.xlabel("z2 (Surprise)")
    
    # 2. log_z2 Distribution
    plt.subplot(1, 3, 2)
    sns.histplot(data=df, x='log_z2', hue='correct', kde=True, element="step", stat="density", common_norm=False)
    plt.title("log(z2) Distribution")
    plt.xlabel("log(z2 + 1)")
    
    # 3. Decision Boundary (log_z2 vs K)
    # We want to see where Correct vs Wrong clusters are
    if 'K' in df.columns:
        plt.subplot(1, 3, 3)
        sns.scatterplot(data=df.sample(min(2000, len(df))), x='log_z2', y='K', hue='correct', alpha=0.5, s=15)
        
        # Plot Logic Regression Boundary from Phase 2 results
        # Coeffs: K=0.28, log_z2=-0.77, bias=-0.11 (Normalized!)
        
        # === NEW: Plot Gaussian Gate Response ===
        # We want to show which regions get High Gate.
        # Overlay the gate strength as a heatmap or just a contour?
        
        x_range = np.linspace(df['log_z2'].min(), df['log_z2'].max(), 100)
        # Gate = exp( - (x - 1.0)**2 / 2.0 )
        # To plot this on K-axis? No, Gate is value 0..1.
        # We can plot it on a secondary axis? 
        # Or just plot lines of constant Gate value (e.g. Gate=0.5)?
        
        # Gaussian Gate depends only on log_z2 (and K scales it).
        # Gate = exp(...) * (1 + k*K).
        # Threshold: Gate > 0.5?
        # exp(...) * (1 + K) > 0.5
        # 1 + K > 0.5 / exp(...)
        # K > (0.5 / exp(...)) - 1
        
        # Let's plot the K threshold for Gate=0.5 (assuming k=1.0)
        target_z = 1.0
        width = 2.0
        gate_k = 1.0
        
        y_threshold = (0.5 / np.exp(-((x_range - target_z)**2)/width)) - 1.0
        # Clip for plot
        y_threshold = np.clip(y_threshold, 0, 1.0)
        
        plt.plot(x_range, y_threshold, 'g-', linewidth=2, label='Gaussian Gate=0.5 (Target=1.0)')
        
        plt.legend()
        plt.title("Gating Decision (Goldilocks Zone)")
    
    plt.tight_layout()
    out_dir = paths.PLOTS_DIR / "gating"
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / "gating_analysis.png"
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    main()
