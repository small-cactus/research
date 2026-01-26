import os
import sys
import json
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.utils import paths

def parse_logs():
    # 1. Determine Task Order from current token_metrics.jsonl (from Exp B)
    task_order = []
    seen_tasks = set()
    try:
        token_metrics_path = paths.METRICS_DIR / "token_metrics.jsonl"
        with open(token_metrics_path, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    t_type = obj.get("task_type")
                    if t_type and t_type not in seen_tasks:
                        task_order.append(t_type)
                        seen_tasks.add(t_type)
                except:
                    pass
    except FileNotFoundError:
        print("token_metrics.jsonl not found.")

    print(f"Detected Task Order: {task_order}")
    
    crop_idx = -1
    recolor_idx = -1
    
    if "crop" in task_order:
        crop_idx = task_order.index("crop")
    if "recolor" in task_order:
        recolor_idx = task_order.index("recolor")
        
    print(f"Crop Index: {crop_idx}")
    print(f"Recolor Index: {recolor_idx}")

    # Helper to parse log file
    def get_metrics_from_log(filename, target_task_idx_0based):
        # Log format: "[ARC2-Analysis] Task 1/6 Pair 1/1 Pass 0 | Exact 0 | TokenAcc 0.000 | NLL 2.966 | PPL 19.41 | H 6.275 ..."
        # Task X/6 means 1-based index. So target_task_idx_0based corresponds to "Task {target+1}/"
        
        target_str = f"Task {target_task_idx_0based + 1}/"
        metrics = {}
        
        try:
            # Handle potential UTF-16 from PowerShell
            try:
                with open(filename, "r", encoding="utf-16") as f:
                    content = f.read()
            except UnicodeError:
                with open(filename, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                # Catch-all for other encodings
                with open(filename, "r", encoding="cp1252") as f:
                    content = f.read()

            best_acc = -1.0
            
            for line in content.splitlines():
                if target_str in line and "TokenAcc" in line:
                    # Extract metrics
                    # Parse: | TokenAcc 0.123 | ... | PPL 12.34 | H 1.23
                    
                    try:
                        acc = float(re.search(r"TokenAcc ([\d\.]+)", line).group(1))
                        ppl = float(re.search(r"PPL ([\d\.]+)", line).group(1))
                        ent = float(re.search(r"H ([\d\.]+)", line).group(1))
                        
                        # We want the best pass (highest accuracy)
                        if acc > best_acc:
                            best_acc = acc
                            metrics = {
                                "Acc": acc,
                                "PPL": ppl,
                                "Entropy": ent
                            }
                    except:
                        continue
                        
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            
        return metrics

    # 2. Get CROP Metrics from Exp A (Log A)
    if crop_idx != -1:
        crop_metrics = get_metrics_from_log(str(paths.LOGS_DIR / "exp_a.log"), crop_idx)
        print(f"EXP A (Crop Hero): {crop_metrics}")
    else:
        print("Crop task not found in order.")

    # 3. Get RECOLOR Metrics from Exp B (Log B)
    if recolor_idx != -1:
        recolor_metrics = get_metrics_from_log(str(paths.LOGS_DIR / "exp_b.log"), recolor_idx)
        print(f"EXP B (Recolor Stable): {recolor_metrics}")
    else:
        print("Recolor task not found in order.")

if __name__ == "__main__":
    parse_logs()
