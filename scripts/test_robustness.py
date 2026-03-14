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
import sympy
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
    """Hook to inject intervention vector into hidden state at the last position."""
    # Output is typically (hidden_state, aux, state_out) or just hidden_state
    if isinstance(output, tuple):
        hidden = output[0]
        # Inject vector only at the last time step: h_T' = h_T + alpha * u
        # vector shape [D]
        # hidden shape [B, T, D]
        
        # We need to clone to avoid in-place modification errors in autograd if gradients were involved,
        # but here we are in no_grad usually. However, safety first.
        # But for hook, if we return modified tensor, it continues.
        
        # Note: If we modify in-place, we might affect other things.
        # Let's create a new tensor with the modification.
        perturbed = hidden.clone()
        perturbed[:, -1, :] = perturbed[:, -1, :] + scale * vector
        
        # Reconstruct tuple
        return (perturbed,) + output[1:]
    else:
        perturbed = output.clone()
        perturbed[:, -1, :] = perturbed[:, -1, :] + scale * vector
        return perturbed


def extract_jacobian_and_component(
    model: nn.Module,
    idx: torch.Tensor,
    layer_idx: int,
    device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract the LOCAL STRUCTURE direction (gradient of top logit) and compute 
    its LINEAR PREDICTION using symmetric finite differences.
    
    Returns:
    - linear_pred_unit: Estimated change in logits for alpha=1.0
    - u_sem: The structure direction (grad of top logit w.r.t hidden) [D]
    - baseline_logits: The unperturbed logits
    """
    model.eval()
    model.zero_grad() 
    
    # container for hidden state
    captured = {}
    
    def capture_hook(module, args, output):
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
            
        # Ensure it requires grad so we can get dL/dh
        # If the tensor is part of a graph (non-leaf), it might already have requires_grad=True.
        # If it doesn't, we force it (making it a leaf or starting tracking).
        if not h.requires_grad:
            h.requires_grad_(True)
            
        h.retain_grad()
        captured['h'] = h
        return output

    layers = get_transformer_layers(model)
    layer = layers[layer_idx]
    
    # 1. Forward pass with gradient tracking to extract u_sem
    handle = layer.register_forward_hook(capture_hook)
    try:
        # Enable grad for extraction
        with torch.enable_grad():
            try:
                logits, _ = model(idx, return_aux=True, return_full_states=True)
            except:
                logits, _ = model(idx)
            
            # Select top token
            last_token_logits = logits[0, -1, :]
            top_val, top_idx = torch.max(last_token_logits, dim=0)
            
            # Backward to get gradient w.r.t hidden
            top_val.backward(retain_graph=False)
            
            # Extract gradient
            if 'h' in captured and captured['h'].grad is not None:
                # captured['h'] is [B, T, D]
                # We want the gradient at the last token position
                grad = captured['h'].grad[0, -1, :].detach().clone()
                u_sem = grad
            else:
                print("Warning: Failed to capture gradient. Using random.")
                d_model = last_token_logits.shape[-1] if hasattr(model.config, 'd_model') else 256
                u_sem = torch.randn(d_model, device=device)

            baseline_logits = last_token_logits.detach()
            
    except Exception as e:
        print(f"Error extracting structure: {e}")
        # Fallback
        baseline_logits = torch.zeros(1, device=device) # Dummy
        u_sem = torch.randn(256, device=device)
        
    finally:
        handle.remove()
        model.zero_grad()
        
    # Normalize u_sem
    if torch.norm(u_sem) < 1e-9:
        u_sem = torch.randn_like(u_sem)
    u_sem = u_sem / torch.norm(u_sem)

    # 3. Compute linear prediction via SYMMETRIC finite differences
    # J*u approx (L(h+e) - L(h-e)) / 2e
    epsilon = 1e-3 # Larger epsilon for stability
    
    # Forward with +epsilon
    hook_fn_pos = lambda m, i, o: intervention_hook(m, i, o, u_sem, epsilon)
    handle_pos = layer.register_forward_hook(hook_fn_pos)
    try:
        with torch.no_grad():
            try:
                logits_pos, _ = model(idx, return_aux=True, return_full_states=True)
            except:
                logits_pos, _ = model(idx)
            logits_pos = logits_pos[0, -1, :]
    finally:
        handle_pos.remove()

    # Forward with -epsilon
    hook_fn_neg = lambda m, i, o: intervention_hook(m, i, o, u_sem, -epsilon)
    handle_neg = layer.register_forward_hook(hook_fn_neg)
    try:
        with torch.no_grad():
            try:
                logits_neg, _ = model(idx, return_aux=True, return_full_states=True)
            except:
                logits_neg, _ = model(idx)
            logits_neg = logits_neg[0, -1, :]
    finally:
        handle_neg.remove()
        
    # Symmetric difference
    linear_pred_unit = (logits_pos - logits_neg) / (2 * epsilon)
    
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
        "cosine_sims": [],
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
        
        # Cosine similarity
        if true_norm > 1e-9 and linear_norm > 1e-9:
            cos_sim = torch.dot(true_change, linear_change) / (torch.norm(true_change) * torch.norm(linear_change))
            cos_sim = cos_sim.item()
        else:
            cos_sim = 0.0
        
        results["error_norms"].append(error_norm)
        results["relative_errors"].append(rel_error)
        results["cosine_sims"].append(cos_sim)
        results["true_norms"].append(true_norm)
        results["linear_norms"].append(linear_norm)

    # Convert lists to arrays
    results["error_norms"] = np.array(results["error_norms"])
    results["relative_errors"] = np.array(results["relative_errors"])
    results["cosine_sims"] = np.array(results["cosine_sims"])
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
    all_cosine_sims = []
    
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
        all_cosine_sims.append(results["cosine_sims"])
    
    all_relative_errors = np.stack(all_relative_errors) # [n_boot, n_alphas]
    all_error_norms = np.stack(all_error_norms)
    all_cosine_sims = np.stack(all_cosine_sims)
    
    return {
        "relative_error_mean": all_relative_errors.mean(axis=0),
        "relative_error_std": all_relative_errors.std(axis=0),
        "error_norm_mean": all_error_norms.mean(axis=0),
        "error_norm_std": all_error_norms.std(axis=0),
        "cosine_sim_mean": all_cosine_sims.mean(axis=0),
        "cosine_sim_std": all_cosine_sims.std(axis=0),
        "alphas": np.array(alphas)
    }


def main():
    parser = argparse.ArgumentParser(description="Test hybrid model robustness")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_file", type=str, required=True, help="Path to WikiText binary data file (e.g., test.bin)")
    parser.add_argument("--layer_idx", type=int, default=3, help="Which layer to test (0-indexed)")
    parser.add_argument("--alphas", type=str, default="0.1,0.5,1.0,2.0,5.0,10.0", help="Comma-separated intervention scales")
    parser.add_argument("--n_bootstrap", type=int, default=10, help="Number of bootstrap samples")
    parser.add_argument("--context_size", type=int, default=128, help="Context window size")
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
    print("\n" + "="*80)
    print("ROBUSTNESS TEST RESULTS")
    print("="*80)
    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Layer: {args.layer_idx}")
    print(f"Bootstrap samples: {args.n_bootstrap}")
    print(f"\nRelative Error r(α) = ||Δℓ_true - Δℓ_lin|| / ||Δℓ_true||")
    print(f"Cosine Similarity = cos(Δℓ_true, Δℓ_lin)")
    print("-"*80)
    print(f"{'Alpha':>10} {'Mean Error':>15} {'Std Error':>15} {'Mean CosSim':>15} {'Std CosSim':>15}")
    print("-"*80)
    
    for i, alpha in enumerate(alphas):
        mean_err = results["relative_error_mean"][i]
        std_err = results["relative_error_std"][i]
        mean_cos = results["cosine_sim_mean"][i]
        std_cos = results["cosine_sim_std"][i]

        print(f"{alpha:>10.2f} {mean_err:>15.4f} {std_err:>15.4f} {mean_cos:>15.4f} {std_cos:>15.4f}")
    
    print("-"*80)
    
    # Overall assessment
    # Check where error exceeds 0.5 or cosine drops below 0.8
    # Find the largest alpha where linearity holds
    valid_alphas = []
    for i, alpha in enumerate(alphas):
        if results["relative_error_mean"][i] < 0.5 and results["cosine_sim_mean"][i] > 0.8:
            valid_alphas.append(alpha)
            
    if valid_alphas:
        max_alpha = max(valid_alphas)
        assessment = f"Linearity holds up to alpha={max_alpha}"
    else:
        assessment = "Linearity breaks even at small scales"
    
    print(f"\nOverall Assessment: {assessment}")
    print("="*80)
    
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
            "cosine_sim_mean": results["cosine_sim_mean"].tolist(),
            "cosine_sim_std": results["cosine_sim_std"].tolist(),
            "assessment": assessment
        }
        
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
