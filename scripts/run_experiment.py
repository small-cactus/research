
import os
import sys
import warnings
warnings.filterwarnings("ignore")
import subprocess
import argparse
import time
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.data.generate_data import generate_synthetic_data
from src.utils import paths

def run_command(args, description):
    print(f"\n[Runner] {description}...")
    try:
        full_cmd = [sys.executable] + args
        subprocess.check_call(full_cmd)
    except subprocess.CalledProcessError as e:
        print(f"Error running: {' '.join(args)}")
        sys.exit(1)

def get_eval_metrics(args):
    try:
        full_cmd = [sys.executable] + args
        output = subprocess.check_output(full_cmd).decode('utf-8')
        
        # Parse JSON from output
        if "JSON_START" in output:
            json_str = output.split("JSON_START")[1].split("JSON_END")[0].strip()
            return json.loads(json_str)
        return None
    except Exception as e:
        print(f"Error getting metrics: {e}")
        return None

def ensure_random_injected_dataset(data_dir, vocab_size, inject_prob=0.01, high_frac=0.01, seed=0):
    base_path = os.path.join(data_dir, "val.bin")
    out_path = os.path.join(data_dir, "test_random_injected.bin")
    if not os.path.exists(base_path):
        print(f"[Runner] Base val.bin not found at {base_path}. Skipping random-injected dataset.")
        return None

    expected_bytes = os.path.getsize(base_path)
    if os.path.exists(out_path) and os.path.getsize(out_path) == expected_bytes:
        return out_path

    base = np.memmap(base_path, dtype=np.uint16, mode='r')
    out = np.memmap(out_path, dtype=np.uint16, mode='w+', shape=base.shape)
    out[:] = base[:]

    total = out.shape[0]
    num_inject = max(1, int(total * inject_prob))
    rng = np.random.default_rng(seed)
    indices = rng.choice(total, size=num_inject, replace=False)

    high_span = max(1, int(vocab_size * high_frac))
    high_min = max(0, vocab_size - high_span)
    out[indices] = rng.integers(high_min, vocab_size, size=num_inject, dtype=np.uint16)
    out.flush()

    return out_path

DATASET_CONFIG = {
    "normal": {"shift": "normal", "data_dir": str(paths.DATA_DIR)},
    "shifted": {"shift": "shifted", "data_dir": str(paths.DATA_DIR / "shifted")},
    "noise": {"shift": "noise", "data_dir": str(paths.DATA_DIR / "noise")},
    "recursive": {"shift": "recursive", "data_dir": str(paths.DATA_DIR / "recursive")},
    "associative": {"shift": "associative", "data_dir": str(paths.DATA_DIR / "associative")},
    "arc2": {"shift": "arc2", "data_dir": str(paths.DATA_DIR / "arc2")},
}

def ensure_dataset(data_dir, shift, train_tokens, val_tokens, vocab_size, complexity):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    expected_train_bytes = train_tokens * 2 # uint16
    expected_val_bytes = val_tokens * 2 # uint16
    meta_path = os.path.join(data_dir, "dataset_meta.json")
    meta = {
        "shift": shift,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "vocab_size": vocab_size,
        "complexity": complexity,
    }

    regen = False
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                prev = json.load(f)
            if prev != meta:
                regen = True
        except Exception:
            regen = True
    else:
        regen = True

    if os.path.exists(train_path) and os.path.getsize(train_path) != expected_train_bytes:
        print(f"[Runner] train.bin size mismatch (Got {os.path.getsize(train_path)} bytes, Expected {expected_train_bytes} bytes). Regenerating...")
        regen = True
    if os.path.exists(val_path) and os.path.getsize(val_path) != expected_val_bytes:
        print(f"[Runner] val.bin size mismatch (Got {os.path.getsize(val_path)} bytes, Expected {expected_val_bytes} bytes). Regenerating...")
        regen = True

    if regen:
        if os.path.exists(train_path):
            os.remove(train_path)
        if os.path.exists(val_path):
            os.remove(val_path)

    if not os.path.exists(train_path):
        generate_synthetic_data(vocab_size, train_tokens, train_path, complexity, shift=shift)

    if not os.path.exists(val_path):
        generate_synthetic_data(vocab_size, val_tokens, val_path, complexity, shift=shift)

    # Save metadata to ensure train/val consistency across runs
    try:
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        print(f"[Runner] Warning: failed to write dataset metadata ({e})")

    return train_path, val_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Run a fast demo version")
    parser.add_argument("--normal", action="store_true", help="Run 1500-step quick eval (val+shifted, plus --extra_eval)")
    parser.add_argument("--complexity", type=str, default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--model_d_size", type=int, default=None, help="Model dimension size (default: model config; 256 when --normal)")
    parser.add_argument("--n_layers", type=int, default=None, help="Number of layers (default: model config)")
    parser.add_argument("--n_heads", type=int, default=None, help="Number of heads (default: model config)")
    parser.add_argument("--block_size", type=int, default=None, help="Override context length (block size) for train/eval.")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size override (default: train.py default; 64 when --normal)")
    parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate override (default: train.py default; 3e-3 when --normal)")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay override (default: train.py default; 0.0 when --normal)")
    parser.add_argument("--grad_clip", type=float, default=None, help="Grad clip override (default: train.py default; 5.0 when --normal)")
    parser.add_argument("--adam_beta1", type=float, default=None, help="Adam beta1 override (default: train.py default; 0.9 when --normal)")
    parser.add_argument("--adam_beta2", type=float, default=None, help="Adam beta2 override (default: train.py default; 0.95 when --normal)")
    parser.add_argument("--adam_eps", type=float, default=None, help="Adam eps override (default: train.py default; 1e-8 when --normal)")
    parser.add_argument("--warmup_iters", type=int, default=None, help="LR warmup steps (default: 0; 200 when --normal)")
    parser.add_argument("--lr_min", type=float, default=None, help="Min LR for decay (default: 0.0; 1e-3 when --normal)")
    parser.add_argument("--lr_decay_iters", type=int, default=None, help="LR decay steps (default: max_iters)")
    parser.add_argument("--num_steps", type=int, default=None, help="Number of steps to train (overrides max_iters default)")
    parser.add_argument("--dataset", type=str, default="normal", choices=list(DATASET_CONFIG.keys()), help="Training dataset")
    parser.add_argument("--force_r", type=float, default=None, help="Force expected-noise R during evaluation.")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for train/eval models.")
    parser.add_argument("--use_normal_precision", action="store_true", help="Use the full precision_transformer.py implementation (not internal).")
    parser.add_argument(
        "--extra_eval",
        nargs="*",
        default=[],
        choices=["shifted", "changepoint", "noise", "stationary", "recursive", "associative"],
        help="Additional datasets to include in quick evaluation runs.",
    )
    args = parser.parse_args()

    if args.fast and args.normal:
        print("Error: --fast and --normal are mutually exclusive.")
        sys.exit(1)

    # Settings
    if args.fast:
        train_tokens = 1_000_000
        val_tokens = 100_000
        max_iters = 100
        eval_interval = 50
        quick_eval = True
    elif args.normal:
        train_tokens = 10_000_000
        val_tokens = 100_000
        max_iters = 1500
        eval_interval = 100
        quick_eval = True
    else:
        train_tokens = 50_000_000
        val_tokens = 5_000_000
        max_iters = 1000
        eval_interval = 100
        quick_eval = False

    if args.model_d_size is None and args.normal:
        args.model_d_size = 256
    if args.batch_size is None and args.normal:
        args.batch_size = 64
    if args.n_layers is None and args.normal:
        args.n_layers = 4
    if args.n_heads is None and args.normal:
        args.n_heads = 8
    if args.learning_rate is None and args.normal:
        args.learning_rate = 3e-3
    if args.weight_decay is None and args.normal:
        args.weight_decay = 0.01
    if args.grad_clip is None and args.normal:
        args.grad_clip = 1.0
    if args.adam_beta1 is None and args.normal:
        args.adam_beta1 = 0.9
    if args.adam_beta2 is None and args.normal:
        args.adam_beta2 = 0.999
    if args.adam_eps is None and args.normal:
        args.adam_eps = 1e-8
    if args.warmup_iters is None and args.normal:
        args.warmup_iters = 200
    if args.lr_min is None and args.normal:
        args.lr_min = 1e-3
    if args.lr_decay_iters is None and args.normal:
        args.lr_decay_iters = None

    # Override max_iters if num_steps is provided
    if args.num_steps is not None:
        max_iters = args.num_steps
        print(f"Num Steps provided -> Max Iters: {max_iters}")

    print(f"{'='*60}")
    d_model_label = args.model_d_size if args.model_d_size is not None else "model_default"
    n_layers_label = args.n_layers if args.n_layers is not None else "model_default"
    n_heads_label = args.n_heads if args.n_heads is not None else "model_default"
    print(f"STARTING EXPERIMENT LOOP (Dataset: {args.dataset}, Complexity: {args.complexity}, d_model: {d_model_label}, n_layers: {n_layers_label}, n_heads: {n_heads_label}, batch_size: {args.batch_size}, lr: {args.learning_rate}, wd: {args.weight_decay}, grad_clip: {args.grad_clip}, betas: ({args.adam_beta1}, {args.adam_beta2}), eps: {args.adam_eps}, warmup: {args.warmup_iters}, lr_min: {args.lr_min}, lr_decay_iters: {args.lr_decay_iters})")
    print(f"{'='*60}")

    # 1. Generate Data
    if args.dataset not in DATASET_CONFIG:
        print(f"Unknown dataset: {args.dataset}")
        sys.exit(1)

    vocab_size = 4096
    dataset_cfg = DATASET_CONFIG[args.dataset]
    train_data_dir = dataset_cfg["data_dir"]
    train_shift = dataset_cfg["shift"]
    base_data_dir = str(paths.DATA_DIR)

    ensure_dataset(train_data_dir, train_shift, train_tokens, val_tokens, vocab_size, args.complexity)
    
    # Always regenerate test sets to ensure they match current args/logic if needed, 
    # or arguably we should check them too, but the user's complaint was about "training on new dataset".
    # Typically test sets are fine to regenerate or check. 
    # To be safe and consistent with "OOD" logic (always fresh?), I'll leave them, 
    # but the critical fix is the training data protection.
    run_command(
        [os.path.join(os.path.dirname(__file__), "generate_data.py"), "--vocab_size", str(vocab_size),
         "--complexity", args.complexity, "--val_tokens", str(val_tokens), "--shift", "shifted"],
        "Generating Shifted (OOD) Data"
    )
    run_command(
        [os.path.join(os.path.dirname(__file__), "generate_data.py"), "--vocab_size", str(vocab_size),
         "--complexity", args.complexity, "--val_tokens", str(val_tokens), "--shift", "noise"],
        "Generating Noise Data"
    )
    run_command(
        [os.path.join(os.path.dirname(__file__), "generate_data.py"), "--vocab_size", str(vocab_size),
         "--complexity", args.complexity, "--val_tokens", str(val_tokens), "--shift", "recursive"],
        "Generating Recursive Data"
    )
    run_command(
        [os.path.join(os.path.dirname(__file__), "generate_data.py"), "--vocab_size", str(vocab_size),
         "--complexity", args.complexity, "--val_tokens", str(val_tokens), "--shift", "associative"],
        "Generating Associative Data"
    )

    # 2. Training
    train_script = os.path.join(os.path.dirname(__file__), "train.py")
    run_command(
        [train_script, "--model_type", "standard", "--max_iters", str(max_iters), "--eval_interval", str(eval_interval),
         "--data_dir", train_data_dir] +
        (["--d_model", str(args.model_d_size)] if args.model_d_size is not None else []) +
        (["--n_layers", str(args.n_layers)] if args.n_layers is not None else []) +
        (["--n_heads", str(args.n_heads)] if args.n_heads is not None else []) +
        (["--batch_size", str(args.batch_size)] if args.batch_size is not None else []) +
        (["--learning_rate", str(args.learning_rate)] if args.learning_rate is not None else []) +
        (["--weight_decay", str(args.weight_decay)] if args.weight_decay is not None else []) +
        (["--grad_clip", str(args.grad_clip)] if args.grad_clip is not None else []) +
        (["--adam_beta1", str(args.adam_beta1)] if args.adam_beta1 is not None else []) +
        (["--adam_beta2", str(args.adam_beta2)] if args.adam_beta2 is not None else []) +
        (["--adam_eps", str(args.adam_eps)] if args.adam_eps is not None else []) +
        (["--warmup_iters", str(args.warmup_iters)] if args.warmup_iters is not None else []) +
        (["--lr_min", str(args.lr_min)] if args.lr_min is not None else []) +
        (["--lr_decay_iters", str(args.lr_decay_iters)] if args.lr_decay_iters is not None else []) +
        (["--compile"] if args.compile else []) +
        (["--arc2_only_test_output"] if args.dataset == "arc2" else []) +
        (["--block_size", str(args.block_size)] if args.block_size is not None else []),
        "Training Standard Model"
    )
    run_command(
        [train_script, "--model_type", "precision", "--max_iters", str(max_iters), "--eval_interval", str(eval_interval),
         "--data_dir", train_data_dir] +
        (["--d_model", str(args.model_d_size)] if args.model_d_size is not None else []) +
        (["--n_layers", str(args.n_layers)] if args.n_layers is not None else []) +
        (["--n_heads", str(args.n_heads)] if args.n_heads is not None else []) +
        (["--batch_size", str(args.batch_size)] if args.batch_size is not None else []) +
        (["--learning_rate", str(args.learning_rate)] if args.learning_rate is not None else []) +
        (["--weight_decay", str(args.weight_decay)] if args.weight_decay is not None else []) +
        (["--grad_clip", str(args.grad_clip)] if args.grad_clip is not None else []) +
        (["--adam_beta1", str(args.adam_beta1)] if args.adam_beta1 is not None else []) +
        (["--adam_beta2", str(args.adam_beta2)] if args.adam_beta2 is not None else []) +
        (["--adam_eps", str(args.adam_eps)] if args.adam_eps is not None else []) +
        (["--warmup_iters", str(args.warmup_iters)] if args.warmup_iters is not None else []) +
        (["--lr_min", str(args.lr_min)] if args.lr_min is not None else []) +
        (["--lr_decay_iters", str(args.lr_decay_iters)] if args.lr_decay_iters is not None else []) +
        (["--use_normal_precision"] if args.use_normal_precision else []) +
        (["--compile"] if args.compile else []) +
        (["--arc2_only_test_output"] if args.dataset == "arc2" else []) +
        (["--block_size", str(args.block_size)] if args.block_size is not None else []),
        "Training Precision Model"
    )


    # 3. Evaluation
    print("\n\n" + "="*60)
    print("RUNNING EVALUATIONS")
    print("="*60)

    results = []

    train_label = "Normal" if args.dataset == "normal" else f"Train({args.dataset})"
    eval_map = {
        "shifted": ("test_shifted.bin", "Shifted", base_data_dir),
        "changepoint": ("test_changepoint.bin", "Changepoint", base_data_dir),
        "noise": ("test_noise.bin", "Noise Injection", base_data_dir),
        "stationary": ("test_stationary.bin", "Stationary z2", base_data_dir),
        "recursive": ("test_recursive.bin", "Recursive (Fib)", base_data_dir),
        "associative": ("test_associative.bin", "Associative (KV)", base_data_dir),
    }

    if quick_eval:
        extra = list(dict.fromkeys(args.extra_eval))  # preserve order, remove dups
        datasets = [('val.bin', train_label, train_data_dir)]
        seen = set()
        for key in ["shifted"] + extra:
            if key in seen:
                continue
            seen.add(key)
            if key in eval_map:
                datasets.append(eval_map[key])
        if args.normal:
            datasets.append(("test_random_injected.bin", "Random Injected", train_data_dir))
    else:
        datasets = [('val.bin', train_label, train_data_dir)] + list(eval_map.values())
        if args.extra_eval:
            for key in args.extra_eval:
                if key in eval_map and eval_map[key] not in datasets:
                    datasets.append(eval_map[key])

    print("\n\n" + "="*60)
    print("RUNNING ALL EVALUATIONS")
    print("="*60)

    # Generate Special Test Sets if needed
    needs_special = any(name in ("Changepoint", "Noise Injection", "Stationary z2") for _, name, _ in datasets)
    if needs_special and not os.path.exists(str(paths.DATA_DIR / "test_changepoint.bin")):
        run_command(
            [os.path.join(os.path.dirname(__file__), "generate_data_exp.py"),
             "--out_dir", str(paths.DATA_DIR), "--vocab_size", "4096"],
            "Generating Test Sets"
        )

    needs_random_injected = any(name == "Random Injected" for _, name, _ in datasets)
    if needs_random_injected:
        ensure_random_injected_dataset(train_data_dir, vocab_size)

    for model in ['standard', 'precision']:
        for filename, name, data_dir in datasets:
            
            # Determine flags
            # Always run analysis for precision to fill the table
            # Standard doesn't have internal states, but we run same script
            
            flags = [
                os.path.join(os.path.dirname(__file__), "evaluate.py"),
                "--model_type", model,
                "--data_file", filename,
                "--data_dir", data_dir,
                "--vocab_size", str(vocab_size),
            ]
            if args.model_d_size is not None:
                flags += ["--d_model", str(args.model_d_size)]
            if args.n_layers is not None:
                flags += ["--n_layers", str(args.n_layers)]
            if args.n_heads is not None:
                flags += ["--n_heads", str(args.n_heads)]
            if args.compile:
                flags += ["--compile"]
            if args.block_size is not None:
                flags += ["--block_size", str(args.block_size)]
            if args.force_r is not None:
                flags += ["--force_r", str(args.force_r)]
            if args.use_normal_precision and model == "precision":
                flags += ["--use_normal_precision"]
            
            # analysis_mode is now default in evaluate.py
            
            metrics = get_eval_metrics(flags)
            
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
