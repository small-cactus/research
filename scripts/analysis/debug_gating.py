import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def main():
    debug_metrics_path = paths.METRICS_DIR / "debug_metrics.json"
    if not os.path.exists(debug_metrics_path):
        print(f"{debug_metrics_path} not found.")
        return

    with open(debug_metrics_path, "r") as f:
        data = json.load(f)

    # We might have multiple passes. Plot each.
    for entry in data:
        task_idx = entry["task_idx"]
        pass_idx = entry.get("pass_idx", 0)
        seq = entry["sequence"]
        
        steps = [s["step"] for s in seq]
        log_z2 = [s["log_z2"] for s in seq]
        gate = [s["gate"] for s in seq]
        correct = [s["correct"] for s in seq]
        k_val = [s["K"] for s in seq]
        
        plt.figure(figsize=(15, 10))
        
        # Subplot 1: Log z2 and Gate
        plt.subplot(3, 1, 1)
        plt.plot(steps, log_z2, label="log(z2)", color="blue", alpha=0.7)
        
        # Plot Gate on secondary axis
        ax2 = plt.gca().twinx()
        ax2.plot(steps, gate, label="Gate", color="red", linewidth=2)
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel("Gate Strength")
        
        # Color background by correctness
        # We draw spans where correct=0 (Red) and correct=1 (Green)
        # Or just vertical lines for errors
        for i, is_cor in enumerate(correct):
            if is_cor == 0:
                plt.axvspan(steps[i]-0.5, steps[i]+0.5, color='red', alpha=0.2)
            else:
                 plt.axvspan(steps[i]-0.5, steps[i]+0.5, color='green', alpha=0.1)
        
        plt.title(f"Task {task_idx} Pass {pass_idx}: Surprise vs Gate vs Correctness")
        plt.legend(loc="upper left")
        ax2.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: Gain (K)
        plt.subplot(3, 1, 2)
        plt.plot(steps, k_val, label="K (Gain)", color="orange")
        plt.title("Gain (K) - Plasticity Signal")
        plt.grid(True)
        
        # Subplot 3: Gate vs log_z2 (Scatter) to see the Gaussian shape
        plt.subplot(3, 1, 3)
        plt.scatter(log_z2, gate, c=correct, cmap="RdYlGn", alpha=0.6)
        plt.xlabel("log(z2)")
        plt.ylabel("Gate")
        plt.title("Gate Activation Curve (Green=Correct, Red=Wrong)")
        plt.grid(True)
        
        out_dir = paths.PLOTS_DIR / "arc2"
        os.makedirs(out_dir, exist_ok=True)
        outfile = out_dir / f"debug_task_{task_idx}_pass_{pass_idx}.png"
        plt.tight_layout()
        plt.savefig(outfile)
        print(f"Saved {outfile}")
        plt.close()
        
        # Print Text Stats
        correct_gates = [g for g, c in zip(gate, correct) if c == 1]
        wrong_gates = [g for g, c in zip(gate, correct) if c == 0]
        
        avg_g_cor = sum(correct_gates)/len(correct_gates) if correct_gates else 0
        avg_g_wr = sum(wrong_gates)/len(wrong_gates) if wrong_gates else 0
        
        print(f"Pass {pass_idx}:")
        print(f"  Avg Gate (Correct): {avg_g_cor:.4f} (N={len(correct_gates)})")
        print(f"  Avg Gate (Wrong):   {avg_g_wr:.4f} (N={len(wrong_gates)})")
        print(f"  Gate Discrim:       {avg_g_cor - avg_g_wr:.4f}")


if __name__ == "__main__":
    main()
