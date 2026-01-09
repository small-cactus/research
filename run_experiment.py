
import os
import warnings
warnings.filterwarnings("ignore")
import subprocess
import argparse
import sys
import time
import json
from generate_data import generate_synthetic_data

def run_command(cmd, description):
    print(f"\n[Runner] {description}...")
    try:
        full_cmd = f"{sys.executable} {cmd}"
        # We don't print output to keep it clean, unless error
        subprocess.check_call(full_cmd, shell=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running: {cmd}")
        sys.exit(1)

def get_eval_metrics(cmd):
    try:
        full_cmd = f"{sys.executable} {cmd}"
        output = subprocess.check_output(full_cmd, shell=True).decode('utf-8')
        
        # Parse JSON from output
        if "JSON_START" in output:
            json_str = output.split("JSON_START")[1].split("JSON_END")[0].strip()
            return json.loads(json_str)
        return None
    except Exception as e:
        print(f"Error getting metrics: {e}")
        return None

DATASET_CONFIG = {
    "normal": {"shift": "normal", "data_dir": "data"},
    "shifted": {"shift": "shifted", "data_dir": os.path.join("data", "shifted")},
    "noise": {"shift": "noise", "data_dir": os.path.join("data", "noise")},
    "recursive": {"shift": "recursive", "data_dir": os.path.join("data", "recursive")},
    "associative": {"shift": "associative", "data_dir": os.path.join("data", "associative")},
    "arc2": {"shift": "arc2", "data_dir": os.path.join("data", "arc2")},
}

def ensure_dataset(data_dir, shift, train_tokens, val_tokens, vocab_size, complexity):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    expected_train_bytes = train_tokens * 2 # uint16
    expected_val_bytes = val_tokens * 2 # uint16

    if os.path.exists(train_path):
        if os.path.getsize(train_path) != expected_train_bytes:
            print(f"[Runner] train.bin size mismatch (Got {os.path.getsize(train_path)} bytes, Expected {expected_train_bytes} bytes). Regenerating...")
            os.remove(train_path)
    if not os.path.exists(train_path):
        generate_synthetic_data(vocab_size, train_tokens, train_path, complexity, shift=shift)

    if os.path.exists(val_path):
        if os.path.getsize(val_path) != expected_val_bytes:
            print(f"[Runner] val.bin size mismatch (Got {os.path.getsize(val_path)} bytes, Expected {expected_val_bytes} bytes). Regenerating...")
            os.remove(val_path)
    if not os.path.exists(val_path):
        generate_synthetic_data(vocab_size, val_tokens, val_path, complexity, shift=shift)

    return train_path, val_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Run a fast demo version")
    parser.add_argument("--complexity", type=str, default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--model_d_size", type=int, default=64, help="Model dimension size")
    parser.add_argument("--block_size", type=int, default=None, help="Override context length (block size) for train/eval.")
    parser.add_argument("--num_steps", type=int, default=None, help="Number of steps to train (overrides max_iters default)")
    parser.add_argument("--dataset", type=str, default="normal", choices=list(DATASET_CONFIG.keys()), help="Training dataset")
    parser.add_argument("--force_r", type=float, default=None, help="Force expected-noise R during evaluation.")
    args = parser.parse_args()

    # Settings
    if args.fast:
        train_tokens = 1_000_000
        val_tokens = 100_000
        max_iters = 100
        eval_interval = 50
    else:
        train_tokens = 50_000_000
        val_tokens = 5_000_000
        max_iters = 1000
        eval_interval = 100

    # Override max_iters if num_steps is provided
    if args.num_steps is not None:
        max_iters = args.num_steps
        print(f"Num Steps provided -> Max Iters: {max_iters}")

    print(f"{'='*60}")
    print(f"STARTING EXPERIMENT LOOP (Dataset: {args.dataset}, Complexity: {args.complexity}, d_model: {args.model_d_size})")
    print(f"{'='*60}")

    # 1. Generate Data
    if args.dataset not in DATASET_CONFIG:
        print(f"Unknown dataset: {args.dataset}")
        sys.exit(1)

    vocab_size = 4096
    dataset_cfg = DATASET_CONFIG[args.dataset]
    train_data_dir = dataset_cfg["data_dir"]
    train_shift = dataset_cfg["shift"]
    base_data_dir = "data"

    ensure_dataset(train_data_dir, train_shift, train_tokens, val_tokens, vocab_size, args.complexity)
    
    # Always regenerate test sets to ensure they match current args/logic if needed, 
    # or arguably we should check them too, but the user's complaint was about "training on new dataset".
    # Typically test sets are fine to regenerate or check. 
    # To be safe and consistent with "OOD" logic (always fresh?), I'll leave them, 
    # but the critical fix is the training data protection.
    run_command(f"generate_data.py --vocab_size {vocab_size} --complexity {args.complexity} --val_tokens {val_tokens} --shift shifted", "Generating Shifted (OOD) Data")
    run_command(f"generate_data.py --vocab_size {vocab_size} --complexity {args.complexity} --val_tokens {val_tokens} --shift noise", "Generating Noise Data")
    run_command(f"generate_data.py --vocab_size {vocab_size} --complexity {args.complexity} --val_tokens {val_tokens} --shift recursive", "Generating Recursive Data")
    run_command(f"generate_data.py --vocab_size {vocab_size} --complexity {args.complexity} --val_tokens {val_tokens} --shift associative", "Generating Associative Data")

    # 2. Training
    arc2_train_flag = " --arc2_only_test_output" if args.dataset == "arc2" else ""
    block_flag = f" --block_size {args.block_size}" if args.block_size is not None else ""
    run_command(
        f"train.py --model_type standard --max_iters {max_iters} --eval_interval {eval_interval} "
        f"--d_model {args.model_d_size} --data_dir {train_data_dir}{arc2_train_flag}{block_flag}",
        "Training Standard Model"
    )
    run_command(
        f"train.py --model_type precision --max_iters {max_iters} --eval_interval {eval_interval} "
        f"--d_model {args.model_d_size} --data_dir {train_data_dir}{arc2_train_flag}{block_flag}",
        "Training Precision Model"
    )


    # 3. Evaluation
    print("\n\n" + "="*60)
    print("COMPARATIVE EVALUATION")
    print("="*60)
    
    results = []
    
    for model in ['standard', 'precision']:
        for dataset in ['val.bin', 'test_shifted.bin']:
            dataset_name = "Normal" if dataset == 'val.bin' else "SHIFTED (OOD)"
            # ComputeMetrics
            eval_dir = train_data_dir if dataset == 'val.bin' else base_data_dir
            metrics = get_eval_metrics(f"evaluate.py --model_type {model} --data_file {dataset} --data_dir {eval_dir} --d_model {args.model_d_size}")
            if metrics:
                metrics['dataset_name'] = dataset_name
                results.append(metrics)

    
    results = []

    # Define all datasets to evaluate on
    # (filename, display_name, use_analysis)
    # val.bin is "Normal", test_shifted.bin is "Shifted"
    # Plus the special ones
    
    train_label = "Normal" if args.dataset == "normal" else f"Train({args.dataset})"
    datasets = [
        ('val.bin', train_label, train_data_dir),
        ('test_shifted.bin', 'Shifted', base_data_dir),
        ('test_changepoint.bin', 'Changepoint', base_data_dir),
        ('test_noise.bin', 'Noise Injection', base_data_dir),
        ('test_stationary.bin', 'Stationary z2', base_data_dir),
        ('test_recursive.bin', 'Recursive (Fib)', base_data_dir),
        ('test_associative.bin', 'Associative (KV)', base_data_dir)
    ]

    print("\n\n" + "="*60)
    print("RUNNING ALL EVALUATIONS")
    print("="*60)

    # Generate Special Test Sets if needed
    if not os.path.exists("data/test_changepoint.bin"):
        run_command("generate_data_exp.py --out_dir data --vocab_size 4096", "Generating Test Sets")

    for model in ['standard', 'precision']:
        for filename, name, data_dir in datasets:
            
            # Determine flags
            # Always run analysis for precision to fill the table
            # Standard doesn't have internal states, but we run same script
            
            flags = f"--model_type {model} --data_file {filename} --data_dir {data_dir} --d_model {args.model_d_size} --vocab_size {vocab_size}"
            if args.block_size is not None:
                flags += f" --block_size {args.block_size}"
            if args.force_r is not None:
                flags += f" --force_r {args.force_r}"
            
            # analysis_mode is now default in evaluate.py
            
            metrics = get_eval_metrics(f"evaluate.py {flags}")
            
            if metrics:
                metrics['dataset_name'] = name
                results.append(metrics)

        
    # 4. Final Report
    print("\n\n" + "="*60)
    print("FINAL RESULTS TABLE")
    print("="*60)
    
    print(f"{'Model':<12} | {'Dataset':<15} | {'Loss':<8} | {'PPL':<8} | {'Delta':<8} | {'AUC(c)':<8} | {'Rho(z2)':<8} | {'R_Ratio':<8}")
    print("-" * 100)
    
    
    # Sort by dataset then model
    results.sort(key=lambda x: (x['dataset_name'], x['model_type']))
    
    for r in results:
        # Format optional metrics
        auc = f"{r.get('auc_c', 0.0):.4f}" if r.get('auc_c', 0.0) != 0 else "-"
        rho = f"{r.get('spearman_z2', 0.0):.4f}" if r.get('spearman_z2', 0.0) != 0 else "-"
        r_rat = f"{r.get('r_noise_ratio', 0.0):.4f}" if r.get('r_noise_ratio', 1.0) != 1.0 else "-"
        
        print(f"{r['model_type']:<12} | {r['dataset_name']:<15} | {r['loss']:.4f}   | {r['perplexity']:.1f}    | {r['adaptation_delta']:.4f}   | {auc:<8} | {rho:<8} | {r_rat:<8}")

    print("-" * 100)
    print(" * Delta = Adaptation Delta (Loss Start - Loss End)")
    print(" * AUC(c) = Change-point Detection AUC (1.0 is perfect)")
    print(" * Rho(z2) = Spearman Correlation of z2 vs NLL")
    print(" * R_Ratio = R on Noisy / R on Clean (Expected Noise Tracking)")
    
if __name__ == "__main__":
    main()
