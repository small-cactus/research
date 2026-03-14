import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def plot_benchmark_metrics(jsonl_path=str(paths.METRICS_DIR / "token_metrics.jsonl"), output_dir=str(paths.PLOTS_DIR / "benchmark")):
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
    
    # Organize by Task Type
    tasks = {}
    for row in data:
        tt = row.get("task_type", "unknown")
        if tt not in tasks:
            tasks[tt] = {"correct": [], "wrong": []}
        
        # We need log_z2 and gate (if gate is not in row, we might need to calc it or just plot z2)
        # Row keys: task_type, pass, correct, z2, K, c, z2_rank...
        # We don't have 'gate' explicitly in token_metrics.jsonl unless we added it?
        # Check arc2_precision_analysis.py... 
        # It saves: correct, z2, K, c, z2_rank, delta_surprise.
        # It DOES NOT save 'gate'.
        # We need to reconstruct 'gate' from K and z2 using the formula.
        
        # Formula: gate = gaussian(log_z2) * (1 + gate_k * K)
        # We need to know the config parameters used... assuming defaults or args.
        # Let's assume the new defaults: target=1.0, width=4.0, k=5.0
        
        z2 = row.get("z2", 0)
        log_z2 = np.log(max(z2, 1e-9))
        K = row.get("K", 0)
        
        # Reconstruct Gate
        # Config:
        gate_target_z = 1.0
        gate_width = 4.0
        gate_k = 5.0
        
        diff = log_z2 - gate_target_z
        gaussian = np.exp(-(diff**2)/gate_width)
        gate = gaussian * (1.0 + gate_k * K)
        
        # Store
        pt = {"log_z2": log_z2, "gate": gate, "z2": z2, "K": K}
        
        if row.get("correct", 0) == 1:
            tasks[tt]["correct"].append(pt)
        else:
            tasks[tt]["wrong"].append(pt)

    # Plot
    for tt, groups in tasks.items():
        print(f"Plotting {tt}...")
        
        # Scatter Plot: Log Z2 vs Gate
        plt.figure(figsize=(10, 6))
        
        # Correct
        cx = [p["log_z2"] for p in groups["correct"]]
        cy = [p["gate"] for p in groups["correct"]]
        plt.scatter(cx, cy, c='orange', alpha=0.6, label='Correct', s=20)
        
        # Wrong
        wx = [p["log_z2"] for p in groups["wrong"]]
        wy = [p["gate"] for p in groups["wrong"]]
        plt.scatter(wx, wy, c='blue', alpha=0.4, label='Wrong', s=20)
        
        plt.axvline(x=1.0, color='red', linestyle='--', label='Target Surp (1.0)')
        plt.title(f"Task: {tt.upper()} - Gate Activation vs Surprise")
        plt.xlabel("Log(z2) (Surprise)")
        plt.ylabel("Gate Strength (Plasticity)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(f"{output_dir}/{tt}_gate_scatter.png")
        plt.close()
        
        # Histogram of Gate Strength
        plt.figure(figsize=(10, 6))
        plt.hist(cy, bins=30, alpha=0.5, color='orange', label='Correct', density=True)
        plt.hist(wy, bins=30, alpha=0.5, color='blue', label='Wrong', density=True)
        plt.title(f"Task: {tt.upper()} - Gate Strength Distribution")
        plt.xlabel("Gate Strength")
        plt.ylabel("Density")
        plt.legend()
        plt.savefig(f"{output_dir}/{tt}_gate_dist.png")
        plt.close()

if __name__ == "__main__":
    plot_benchmark_metrics()
