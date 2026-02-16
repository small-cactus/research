"""
Test hybrid model robustness using interventional analysis from test_theory.md

This script implements the parameter-free reliability test:
1. Measure true interventional logit change
2. Compare to linear prediction
3. Check linearity and stability
4. Bootstrap confidence intervals
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

# Disable torch.compile to avoid compilation overhead
os.environ["TORCH_COMPILE_DISABLE"] = "1"
try:
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
except:
    pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models.precision_transformer_hybrid_gate import PPTransformerLMHybridGate, PPHybridGateConfig
from src.utils.checkpoints import normalize_state_dict


def load_model(checkpoint_path: str, device: str) -> Tuple[nn.Module, dict]:
    """Load a hybrid model from checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint: {checkpoint_path}")
    raw_state = torch.load(checkpoint_path, map_location="cpu")
    state = normalize_state_dict(raw_state)
    
    # Detect config from checkpoint or use WikiText defaults
    # WikiText SP defaults: d_model=256, n_layers=4, n_heads=8, block_size=128
    vocab_size = 4096
    n_embd = 256
    max_seq_len = 128
    n_layers = 4
    n_heads = 8
    
    # Try to detect dimensions from state dict
    for key, val in state.items():
        if key.endswith("wte.weight") or key.endswith("tok_emb.weight"):
            vocab_size = int(val.shape[0])
            n_embd = int(val.shape[1])
        elif key.endswith("wpe.weight") or key.endswith("pos_emb.weight"):
            max_seq_len = int(val.shape[0])
            
    print(f"Config: vocab_size={vocab_size}, d_model={n_embd}, max_seq_len={max_seq_len}, n_layers={n_layers}, n_heads={n_heads}")
    
    # Extract config from checkpoint
    config = PPHybridGateConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        n_layers=n_layers,
        n_heads=n_heads,
        d_model=n_embd,
        dropout=0.0,
    )
    
    # Check for TD module in state dict
    has_td = any(k.startswith("td_module.") for k in state.keys())
    has_router = any(k.startswith("router.") for k in state.keys())
    
    if has_td:
        config.td_enabled = True
        print("Detected TD module in checkpoint")
    if has_router:
        config.td_router_on = True
        print("Detected router in checkpoint")
    
    model = PPTransformerLMHybridGate(config)
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    
    return model, {"config": config, "has_td": has_td, "has_router": has_router}


def load_wikitext_data(data_file: str, max_tokens: int = 10000) -> np.ndarray:
    """Load WikiText data from binary file."""
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")
    
    print(f"Loading data from {data_file}")
    data = np.memmap(data_file, dtype=np.uint16, mode='r')
    
    # Get a subset of data
    if len(data) > max_tokens:
        data = np.array(data[:max_tokens])
    else:
        data = np.array(data[:])
    
    return data


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Find the transformer layers in the model."""
    if hasattr(model, "base"):
        # Hybrid model wrapper
        if hasattr(model.base, "transformer") and hasattr(model.base.transformer, "h"):
            return model.base.transformer.h
        elif hasattr(model.base, "layers"): 
            return model.base.layers
        elif hasattr(model.base, "blocks"):
            return model.base.blocks
            
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "blocks"):
        return model.blocks
        
    # Recursive search if needed, or simple error
    raise ValueError(f"Could not find transformer layers in model. Available keys in base: {dir(model.base) if hasattr(model, 'base') else []}")


def intervention_hook(module, args, output, vector, scale):
    """Hook to inject intervention vector into hidden state."""
    # Output is typically (hidden_state, aux, state_out) or just hidden_state
    if isinstance(output, tuple):
        hidden = output[0]
        # Inject vector: h' = h + alpha * u
        # vector shape [D], hidden shape [B, T, D]
        perturbed = hidden + scale * vector.view(1, 1, -1)
        # Reconstruct tuple
        return (perturbed,) + output[1:]
    else:
        return output + scale * vector.view(1, 1, -1)


def extract_jacobian_and_component(
    model: nn.Module,
    idx: torch.Tensor,
    layer_idx: int,
    device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract a random semantic component and compute its LINEAR PREDICTION using finite differences.
    Returns:
    - linear_pred_unit: The estimated change in logits for alpha=1.0 (vector [V])
    - u_sem: The random semantic direction (vector [D])
    - baseline_logits: The unperturbed logits
    """
    model.eval()
    
    # 1. Get baseline logits
    with torch.no_grad():
        # Handle different model signatures
        try:
            logits, _ = model(idx, return_aux=True, return_full_states=True)
            baseline_logits = logits[0, -1, :] 
        except:
            logits, _ = model(idx) # Fallback
            baseline_logits = logits[0, -1, :]

    # 2. Generate random direction
    try:
        if hasattr(model, "cfg"):
            d_model = model.cfg.d_model
        elif hasattr(model, "config"):
            d_model = model.config.d_model
        elif hasattr(model, "base") and hasattr(model.base, "cfg"):
            d_model = model.base.cfg.d_model
        else:
            d_model = 256
    except Exception:
        d_model = 256
        
    # torch.manual_seed(42) # Removing seed to allow variety in bootstrap if desired
    # Or keep it random per call.
    u_sem = torch.randn(d_model, device=device)
    u_sem = u_sem / torch.norm(u_sem)
    
    # 3. Compute linear prediction via small epsilon
    epsilon = 1e-4
    layers = get_transformer_layers(model)
    layer = layers[layer_idx]
    
    # Define hook for epsilon
    hook_fn = lambda m, i, o: intervention_hook(m, i, o, u_sem, epsilon)
    handle = layer.register_forward_hook(hook_fn)
    
    try:
        with torch.no_grad():
            try:
                perturbed_logits, _ = model(idx, return_aux=True, return_full_states=True)
            except:
                perturbed_logits, _ = model(idx)
            perturbed_logits = perturbed_logits[0, -1, :]
    finally:
        handle.remove()
        
    # Linear prediction (approx Jacobian * u)
    linear_pred_unit = (perturbed_logits - baseline_logits) / epsilon
    
    return linear_pred_unit, u_sem, baseline_logits


def interventional_test(
    model: nn.Module,
    idx: torch.Tensor,
    linear_pred_unit: torch.Tensor,
    u_sem: torch.Tensor,
    baseline_logits: torch.Tensor,
    alphas: List[float],
    layer_idx: int,
    device: str
) -> Dict[str, np.ndarray]:
    """
    Perform interventional test comparing true change vs linear prediction.
    """
    layers = get_transformer_layers(model)
    layer = layers[layer_idx]
    
    results = {
        "alphas": np.array(alphas),
        "error_norms": [],
        "relative_errors": [],
        "true_norms": [],
        "linear_norms": []
    }
    
    for alpha in alphas:
        # 1. True intervention
        hook_fn = lambda m, i, o: intervention_hook(m, i, o, u_sem, alpha)
        handle = layer.register_forward_hook(hook_fn)
        
        try:
            with torch.no_grad():
                logits_alpha, _ = model(idx)
                logits_alpha = logits_alpha[0, -1, :]
        finally:
            handle.remove()
            
        true_change = logits_alpha - baseline_logits
        
        # 2. Linear prediction
        linear_change = alpha * linear_pred_unit
        
        # 3. Metrics
        diff = true_change - linear_change
        error_norm = torch.norm(diff).item()
        true_norm = torch.norm(true_change).item()
        linear_norm = torch.norm(linear_change).item()
        
        rel_error = error_norm / (true_norm + 1e-9)
        
        results["error_norms"].append(error_norm)
        results["relative_errors"].append(rel_error)
        results["true_norms"].append(true_norm)
        results["linear_norms"].append(linear_norm)

    # Convert lists to arrays
    results["error_norms"] = np.array(results["error_norms"])
    results["relative_errors"] = np.array(results["relative_errors"])
    results["true_norms"] = np.array(results["true_norms"])
    results["linear_norms"] = np.array(results["linear_norms"])
            
    return results


def bootstrap_stability(
    model: nn.Module,
    data: np.ndarray,
    n_bootstrap: int,
    context_size: int,
    alphas: List[float],
    layer_idx: int,
    device: str
) -> Dict[str, np.ndarray]:
    """Run interventional test multiple times to assess stability."""
    print(f"Running bootstrap stability test (n={n_bootstrap})...")
    
    all_relative_errors = []
    all_error_norms = []
    
    max_start = len(data) - context_size - 1
    
    for boot_idx in range(n_bootstrap):
        if (boot_idx + 1) % 5 == 0:
            print(f"Bootstrap {boot_idx + 1}/{n_bootstrap}")
            
        # Sample random context
        start_idx = np.random.randint(0, max_start)
        # Convert to tensor correctly
        context = torch.from_numpy(data[start_idx:start_idx + context_size].astype(np.int64)).unsqueeze(0).to(device)
        
        # Extract components (linear pred direction and random sem vector)
        linear_pred_unit, u_sem, baseline_logits = extract_jacobian_and_component(
            model, context, layer_idx, device
        )
        
        # Run interventional test
        results = interventional_test(
            model, context, linear_pred_unit, u_sem, baseline_logits, alphas, layer_idx, device
        )
        
        all_relative_errors.append(results["relative_errors"])
        all_error_norms.append(results["error_norms"])
    
    all_relative_errors = np.stack(all_relative_errors) # [n_boot, n_alphas]
    all_error_norms = np.stack(all_error_norms)
    
    return {
        "relative_error_mean": all_relative_errors.mean(axis=0),
        "relative_error_std": all_relative_errors.std(axis=0),
        "error_norm_mean": all_error_norms.mean(axis=0),
        "error_norm_std": all_error_norms.std(axis=0),
        "alphas": np.array(alphas)
    }


def main():
    parser = argparse.ArgumentParser(description="Test hybrid model robustness")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_file", type=str, required=True, help="Path to WikiText binary data file (e.g., test.bin)")
    parser.add_argument("--layer_idx", type=int, default=3, help="Which layer to test (0-indexed)")
    parser.add_argument("--alphas", type=str, default="0.25,0.5,1.0", help="Comma-separated intervention scales")
    parser.add_argument("--n_bootstrap", type=int, default=10, help="Number of bootstrap samples")
    parser.add_argument("--context_size", type=int, default=256, help="Context window size")
    parser.add_argument("--max_tokens", type=int, default=2000, help="Max tokens to load from dataset")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for results")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Setup
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    alphas = [float(x.strip()) for x in args.alphas.split(",")]
    print(f"Testing intervention scales: {alphas}")
    
    # Load model
    model, model_info = load_model(args.checkpoint, device)
    print(f"Model loaded. Config: {model_info['config']}")
    
    # Load data
    print(f"Loading WikiText data from {args.data_file}")
    data = load_wikitext_data(args.data_file, args.max_tokens)
    print(f"Loaded {len(data)} tokens")
    
    # Run bootstrap stability test
    print(f"\nRunning bootstrap stability test with {args.n_bootstrap} samples...")
    print(f"Testing layer {args.layer_idx}")
    
    results = bootstrap_stability(
        model=model,
        data=data,
        n_bootstrap=args.n_bootstrap,
        context_size=args.context_size,
        alphas=alphas,
        layer_idx=args.layer_idx,
        device=device
    )
    
    # Print results
    print("\n" + "="*60)
    print("ROBUSTNESS TEST RESULTS")
    print("="*60)
    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Layer: {args.layer_idx}")
    print(f"Bootstrap samples: {args.n_bootstrap}")
    print(f"\nRelative Error r(α) = ||Δℓ_true - Δℓ_lin|| / ||Δℓ_true||")
    print("-"*60)
    print(f"{'Alpha':>10} {'Mean Error':>15} {'Std Error':>15} {'Status':>15}")
    print("-"*60)
    
    for i, alpha in enumerate(alphas):
        mean_err = results["relative_error_mean"][i]
        std_err = results["relative_error_std"][i]
        
        # Determine if robust (error stays low and doesn't explode)
        if mean_err < 0.1:
            status = "✓ ROBUST"
        elif mean_err < 0.3:
            status = "~ MODERATE"
        else:
            status = "✗ UNSTABLE"
        
        print(f"{alpha:>10.2f} {mean_err:>15.4f} {std_err:>15.4f} {status:>15}")
    
    print("-"*60)
    
    # Overall assessment
    max_mean_error = results["relative_error_mean"].max()
    if max_mean_error < 0.1:
        assessment = "ROBUST - Linear approximation is reliable"
    elif max_mean_error < 0.3:
        assessment = "MODERATE - Some nonlinearity present"
    else:
        assessment = "UNSTABLE - Significant nonlinear effects"
    
    print(f"\nOverall Assessment: {assessment}")
    print("="*60)
    
    # Save results
    if args.output:
        output_data = {
            "checkpoint": args.checkpoint,
            "layer_idx": args.layer_idx,
            "alphas": alphas,
            "n_bootstrap": args.n_bootstrap,
            "context_size": args.context_size,
            "relative_error_mean": results["relative_error_mean"].tolist(),
            "relative_error_std": results["relative_error_std"].tolist(),
            "error_norm_mean": results["error_norm_mean"].tolist(),
            "error_norm_std": results["error_norm_std"].tolist(),
            "assessment": assessment,
            "max_mean_error": float(max_mean_error)
        }
        
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
