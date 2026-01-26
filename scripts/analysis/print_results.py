import os
import sys
import subprocess
import json
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def get_metrics(model, dataset, d_model):
    try:
        # Use --dataset instead of --data_file
        eval_script = os.path.join(ROOT, "scripts", "evaluate.py")
        cmd = [sys.executable, eval_script, "--model_type", model, "--dataset", dataset, "--d_model", str(d_model)]
        output = subprocess.check_output(cmd).decode('utf-8')
        if "JSON_START" in output:
            json_str = output.split("JSON_START")[1].split("JSON_END")[0].strip()
            return json.loads(json_str)
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--dataset", type=str, choices=['val', 'test_shifted', 'test_noise', 'test_recursive', 'test_associative'], help="Run for specific dataset")
    args = parser.parse_args()

    print(f"{'Model':<12} | {'Dataset':<20} | {'Loss':<8} | {'ACF':<8} | {'UEC':<8} | {'Ratio':<6}")
    print("-" * 75)

    datasets_to_run = ['val', 'test_shifted', 'test_recursive', 'test_associative', 'test_noise']
    if args.dataset:
        datasets_to_run = [args.dataset]

    for model in ['standard', 'precision']:
        results = {}
        # 1. Collect all metrics
        for ds in datasets_to_run:
            m = get_metrics(model, ds, args.d_model)
            if m:
                results[ds] = m

        # 2. Print Rows
        for ds in datasets_to_run:
            if ds not in results: continue
            
            m = results[ds]
            
            # Calculate Ratio if possible (Change vs Noise)
            # We assign ratio to the 'test_shifted' row usually
            ratio = 0.0
            if ds == 'test_shifted' and 'test_noise' in results and results['test_noise']['mean_k'] > 0:
                 ratio = m['mean_k'] / results['test_noise']['mean_k']
            
            # Formatted Print
            print(f"{model:<12} | {ds:<20} | {m['loss']:.4f}   | {m.get('acf_z2', 0):.4f}   | {m.get('uec', 0):.4f}   | {ratio:.2f}")
