import os
import sys
import argparse
import json
import csv
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer import PPTransformerLM, PPConfig
from src.data.generate_data import (
    _arc2_task_generator, 
    ARC2_MAX_TASK_TOKENS, 
    ARC2_MAX_GRID,
    _arc2_rule_recolor,
    _arc2_rule_flip,
    _arc2_rule_translate,
    _arc2_rule_crop,
    _arc2_rule_count_line,
    _arc2_rule_compose,
    ARC2_MIN_GRID,
    ARC2_TRAIN_PAIRS,
    _arc2_serialize_task,
)
from src.utils import paths
from src.utils.checkpoints import normalize_state_dict
import random


def _arc2_special_tokens(vocab_size):
    names = ["TASK_START", "TASK_END", "TRAIN", "TEST", "PAIR", "INPUT", "OUTPUT"]
    if vocab_size - len(names) < 10:
        raise ValueError("vocab_size too small for arc2 encoding (need >= 17)")
    base = vocab_size - 1
    return {name: base - i for i, name in enumerate(names)}


def _arc2_parse_grid(tokens, idx, max_cells):
    if idx + 2 > len(tokens):
        return None, idx
    h = int(tokens[idx])
    w = int(tokens[idx + 1])
    idx += 2
    if h <= 0 or w <= 0 or h * w > max_cells or idx + h * w > len(tokens):
        return None, idx
    cells = tokens[idx:idx + h * w]
    idx += h * w
    grid = np.array(cells, dtype=np.int64).reshape(h, w)
    return grid, idx


def _arc2_parse_tasks(tokens, vocab_size, max_cells, max_tasks=0):
    special = _arc2_special_tokens(vocab_size)
    tasks = []
    i = 0
    n = len(tokens)

    while i < n:
        if int(tokens[i]) != special["TASK_START"]:
            i += 1
            continue

        start = i
        i += 1
        if i >= n or int(tokens[i]) != special["TRAIN"]:
            i = start + 1
            continue
        i += 1

        ok = True
        train_pairs = []
        while i < n and int(tokens[i]) == special["PAIR"]:
            i += 1
            if i >= n or int(tokens[i]) != special["INPUT"]:
                ok = False
                break
            i += 1
            inp_grid, i = _arc2_parse_grid(tokens, i, max_cells)
            if inp_grid is None:
                ok = False
                break
            if i >= n or int(tokens[i]) != special["OUTPUT"]:
                ok = False
                break
            i += 1
            out_grid, i = _arc2_parse_grid(tokens, i, max_cells)
            if out_grid is None:
                ok = False
                break
            train_pairs.append((inp_grid, out_grid))

        if not ok or i >= n or int(tokens[i]) != special["TEST"]:
            i = start + 1
            continue
        i += 1

        test_pairs = []
        while i < n and int(tokens[i]) == special["PAIR"]:
            i += 1
            if i >= n or int(tokens[i]) != special["INPUT"]:
                ok = False
                break
            i += 1
            test_inp, i = _arc2_parse_grid(tokens, i, max_cells)
            if test_inp is None:
                ok = False
                break
            if i >= n or int(tokens[i]) != special["OUTPUT"]:
                ok = False
                break
            i += 1
            test_out, i = _arc2_parse_grid(tokens, i, max_cells)
            if test_out is None:
                ok = False
                break
            test_pairs.append((test_inp, test_out))

        if not ok or i >= n or int(tokens[i]) != special["TASK_END"]:
            i = start + 1
            continue

        tasks.append({"train": train_pairs, "test": test_pairs})

        if max_tasks and len(tasks) >= max_tasks:
            break
        i = i + 1

    return tasks


def _arc2_serialize_grid(grid):
    h, w = grid.shape
    return [int(h), int(w)] + grid.flatten().astype(int).tolist()


def _arc2_serialize_task_prefix(special, train_pairs, test_input):
    seq = [special["TASK_START"], special["TRAIN"]]
    for inp, out in train_pairs:
        seq.extend([special["PAIR"], special["INPUT"]])
        seq.extend(_arc2_serialize_grid(inp))
        seq.extend([special["OUTPUT"]])
        seq.extend(_arc2_serialize_grid(out))
    seq.extend([special["TEST"], special["PAIR"], special["INPUT"]])
    seq.extend(_arc2_serialize_grid(test_input))
    seq.append(special["OUTPUT"])
    return np.array(seq, dtype=np.int64)


def _render_grid(grid):
    if grid is None:
        return "[invalid]"
    lines = []
    for row in grid:
        lines.append(" ".join(str(int(x)) for x in row))
    return "\n".join(lines)


def _render_side_by_side(input_grid, target_grid, pred_grid, use_color=True):
    def fmt_row(row, color_mask=None):
        parts = []
        for i, v in enumerate(row):
            token = str(int(v))
            if use_color and color_mask is not None and color_mask[i]:
                token = f"\x1b[32m{token}\x1b[0m"
            parts.append(token)
        return " ".join(parts)

    in_rows = input_grid.shape[0] if input_grid is not None else 1
    tgt_rows = target_grid.shape[0] if target_grid is not None else 1
    pred_rows = pred_grid.shape[0] if pred_grid is not None else 1
    rows = max(in_rows, tgt_rows, pred_rows)

    lines = []
    for r in range(rows):
        in_row = input_grid[r] if input_grid is not None and r < in_rows else []
        tgt_row = target_grid[r] if target_grid is not None and r < tgt_rows else []
        pred_row = pred_grid[r] if pred_grid is not None and r < pred_rows else []

        # Color correct tokens only when shapes match
        color_mask = None
        if target_grid is not None and pred_grid is not None and target_grid.shape == pred_grid.shape and r < tgt_rows:
            color_mask = [int(pred_row[i]) == int(tgt_row[i]) for i in range(len(tgt_row))]

        left = fmt_row(in_row) if len(in_row) else ""
        mid = fmt_row(tgt_row) if len(tgt_row) else ""
        right = fmt_row(pred_row, color_mask=color_mask) if len(pred_row) else ""
        lines.append(f"{left:<20} | {mid:<20} | {right}")

    header = "INPUT               | TARGET              | PRED"
    return "\n".join([header] + lines), len(lines) + 1


def _model_next_logits(model, model_type, idx, max_seq_len, force_r, state_in=None):
    if idx.size(1) > max_seq_len:
        idx = idx[:, -max_seq_len:]
    if model_type == "precision":
        if state_in is None:
            logits, _ = model(idx, return_aux=False, return_full_states=False, force_r_value=force_r)
            return logits[:, -1, :], None
        logits, _, state_out = model(
            idx,
            return_aux=False,
            return_full_states=False,
            force_r_value=force_r,
            state_in=state_in,
            return_state=True,
        )
        return logits[:, -1, :], state_out
    else:
        logits, _ = model(idx)
    return logits[:, -1, :], None


def _sample_next_token(logits, temperature, top_k, generator):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    logits = logits / temperature
    if top_k and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, top_k)
        kth = v[..., -1, None]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _sample_next_token_masked(logits, allowed_ids, temperature, top_k, generator):
    vocab = logits.size(-1)
    mask = torch.full((vocab,), float("-inf"), device=logits.device, dtype=logits.dtype)
    mask[allowed_ids] = 0.0
    masked_logits = logits + mask
    if torch.isneginf(masked_logits).all():
        # fallback uniform over allowed ids
        probs = torch.zeros_like(mask)
        probs[allowed_ids] = 1.0 / max(len(allowed_ids), 1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return _sample_next_token(masked_logits, temperature, top_k, generator)


def _arc2_generate_grid(model, model_type, prefix_tokens, args, device, generator, temperature, top_k, state_in=None):
    context = torch.tensor(prefix_tokens, dtype=torch.long, device=device).unsqueeze(0)

    logits, state = _model_next_logits(model, model_type, context, args.block_size, args.force_r, state_in=state_in)
    h = _sample_next_token_masked(
        logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
    )
    context = torch.cat([context, torch.tensor([[h]], device=device)], dim=1)

    logits, state = _model_next_logits(model, model_type, context, args.block_size, args.force_r, state_in=state)
    w = _sample_next_token_masked(
        logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
    )
    context = torch.cat([context, torch.tensor([[w]], device=device)], dim=1)

    cells = []
    total = h * w
    for _ in range(total):
        logits, state = _model_next_logits(model, model_type, context, args.block_size, args.force_r, state_in=state)
        tok = _sample_next_token_masked(
            logits, list(range(0, 10)), temperature, top_k, generator
        )
        cells.append(tok)
        context = torch.cat([context, torch.tensor([[tok]], device=device)], dim=1)

    return np.array(cells, dtype=np.int64).reshape(h, w)


def _clone_cache(cache):
    out = []
    for layer in cache:
        cloned = {}
        for k, v in layer.items():
            if isinstance(v, torch.Tensor):
                cloned[k] = v.clone()
            else:
                cloned[k] = v
        out.append(cloned)
    return tuple(out)

def _clone_state(state):
    if state is None:
        return None
    out = []
    for layer in state:
        layer_out = {}
        for k, v in layer.items():
            if isinstance(v, torch.Tensor):
                layer_out[k] = v.clone()
            else:
                layer_out[k] = v
        out.append(layer_out)
    return tuple(out)

def _clone_gate(gate_state):
    if gate_state is None:
        return None
    out = {}
    for k, v in gate_state.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


def _stream_prefix(model, prefix, args, device, state_in=None, gate_state=None):
    if len(prefix) > args.block_size:
        prefix = prefix[-args.block_size:]
    x = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
    logits, cache, state_out, gate_state = model.forward_incremental(
        x,
        cache=None,
        state_in=state_in,
        gate_state=gate_state,
        force_r_value=args.force_r,
    )
    last_logits = logits[:, -1, :]
    return cache, state_out, gate_state, last_logits


class DimensionPredictor:
    """Predicts output grid dimensions using hypothesis testing across common ARC transformation rules."""
    
    def predict(self, train_pairs, test_input):
        def get_bbox_dim(grid):
            ys, xs = np.where(grid != 0)
            if len(ys) == 0: return (1, 1)
            return (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
            
        def get_count(grid):
            return int(np.sum(grid != 0))

        # 1. Check Fixed Dimensions
        first_out = train_pairs[0][1].shape
        if all(out.shape == first_out for inp, out in train_pairs):
            return first_out
            
        # 2. Check Identity
        if all(out.shape == inp.shape for inp, out in train_pairs):
            return test_input.shape
            
        # 3. Check Transpose (Flip/Rotate)
        if all(out.shape == (inp.shape[1], inp.shape[0]) for inp, out in train_pairs):
            return (test_input.shape[1], test_input.shape[0])
            
        # 4. Check BBox (Crop to Content)
        if all(out.shape == get_bbox_dim(inp) for inp, out in train_pairs):
            return get_bbox_dim(test_input)
            
        # 5. Check Count (Count -> 1xN or Nx1)
        # Metric: Height=1, Width=Count
        if all(out.shape == (1, get_count(inp)) for inp, out in train_pairs):
            c = get_count(test_input)
            return (1, c if c > 0 else 1)
            
        # Metric: Height=Count, Width=1
        if all(out.shape == (get_count(inp), 1) for inp, out in train_pairs):
            c = get_count(test_input)
            return (c if c > 0 else 1, 1)

        # 6. Fallback: Affine Heuristic
        h_in_test, w_in_test = test_input.shape
        h_ratios, w_ratios, h_diffs, w_diffs = [], [], [], []
        
        for inp, out in train_pairs:
            hi, wi = inp.shape
            ho, wo = out.shape
            h_ratios.append(ho / hi if hi != 0 else 1.0)
            w_ratios.append(wo / wi if wi != 0 else 1.0)
            h_diffs.append(ho - hi)
            w_diffs.append(wo - wi)

        avg_h_ratio = sum(h_ratios) / len(h_ratios)
        avg_w_ratio = sum(w_ratios) / len(w_ratios)
        if all(abs(r - avg_h_ratio) < 1e-4 for r in h_ratios) and all(abs(r - avg_w_ratio) < 1e-4 for r in w_ratios):
            return (round(h_in_test * avg_h_ratio), round(w_in_test * avg_w_ratio))
            
        avg_h_diff = sum(h_diffs) / len(h_diffs)
        avg_w_diff = sum(w_diffs) / len(w_diffs)
        if all(d == avg_h_diff for d in h_diffs) and all(d == avg_w_diff for d in w_diffs):
            return (h_in_test + int(avg_h_diff), w_in_test + int(avg_w_diff))

        return (h_in_test, w_in_test)


class GeometricAligner:
    """
    Detects and applies geometric alignment (Flip/Rotate) to inputs so that Input matches Output.
    """
    def __init__(self):
        self.transforms = {
            "identity": lambda x: x,
            "fliph": lambda x: np.flip(x, axis=0), # axis 0? usually (H, W). flip vertical axis? numpy axis 0 is rows. flipud.
            "flipv": lambda x: np.flip(x, axis=1), # fliplr
            "rot90": lambda x: np.rot90(x, k=1),
            "rot180": lambda x: np.rot90(x, k=2),
            "rot270": lambda x: np.rot90(x, k=3),
            "transpose": lambda x: x.T,
        }
        self.best_transform = "identity"

    def fit(self, train_pairs):
        """
        Find transform T such that T(Input) approximates Output best.
        Metric: Fraction of matching non-zero pixels? Or Grid Shape Match?
        Prioritize Shape Match first, then Content Match.
        """
        scores = {}
        for name, fn in self.transforms.items():
            valid_count = 0
            match_score = 0
            
            for inp, out in train_pairs:
                try:
                    transformed = fn(inp)
                except:
                    continue
                    
                # 1. Shape Check
                if transformed.shape != out.shape:
                    continue
                    
                valid_count += 1
                
                # 2. Content Match
                # Exact match?
                if np.array_equal(transformed, out):
                    match_score += 1.0
                else:
                    # Partial match?
                    # Check overlap of non-zero masks?
                    # Or just 0.5 for shape match?
                    # Let's say shape match is baseline.
                    match_score += 0.1
                    
            if valid_count == len(train_pairs):
                scores[name] = match_score
            else:
                scores[name] = -1

        # Pick best
        # Sort by score desc, then by name preference (Identity > Flip > Rot)
        # Python sort is stable.
        best = max(scores.items(), key=lambda x: x[1])
        if best[1] > 0:
            self.best_transform = best[0]
        else:
            self.best_transform = "identity"
            
        return self.best_transform

    def apply(self, task):
        """Apply detected transform to ALL inputs in the task."""
        fn = self.transforms[self.best_transform]
        new_task = {"train": [], "test": [], "type": task.get("type", "")}
        
        for inp, out in task["train"]:
            new_task["train"].append((fn(inp), out))
            
        for inp, out in task["test"]:
            new_task["test"].append((fn(inp), out))
            
        return new_task


def _compute_constrained_vocab(task, test_input=None):
    """
    Compute constrained vocabulary for generation.
    
    If each training pair's output only uses colors from that same pair's input,
    then we can constrain test output to only use colors from the test input.
    
    Args:
        task: Task dictionary with 'train' pairs
        test_input: The test input grid (numpy array)
    
    Returns:
        list of allowed token IDs (0-9 range) or None if unconstrained
    """
    # Check per-example: does each output only use colors from its own input?
    for inp_grid, out_grid in task["train"]:
        inp_vocab = set(inp_grid.flatten().tolist())
        out_vocab = set(out_grid.flatten().tolist())
        if not out_vocab.issubset(inp_vocab):
            # This example introduces new colors - no constraint
            return None
    
    # All examples maintain input vocab - constrain test to test input vocab
    if test_input is not None:
        return sorted(list(set(test_input.flatten().tolist())))
    else:
        return None

def _compute_arc_position_mapping(model, task, device):
    """
    Compute position mapping matrix M from ARC train examples.
    
    For each train pair, we flatten the input and output grids and find
    correspondences based on where the same values appear.
    """
    if not hasattr(model, 'compute_position_mapping'):
        return None
    
    train_inputs = []
    train_outputs = []
    
    for inp_grid, out_grid in task["train"]:
        # Flatten grids to 1D token sequences
        inp_flat = torch.tensor(inp_grid.flatten(), dtype=torch.long, device=device)
        out_flat = torch.tensor(out_grid.flatten(), dtype=torch.long, device=device)
        train_inputs.append(inp_flat)
        train_outputs.append(out_flat)
    
    if len(train_inputs) == 0:
        return None
    
    return model.compute_position_mapping(train_inputs, train_outputs)


def _arc2_benchmark_generator(vocab_size, max_task_tokens=ARC2_MAX_TASK_TOKENS, count=1):
    """
    Generates exactly `count` tasks of each available type with a fixed seed.
    Useful for consistent benchmarking.
    """
    # Fix seed for consistency
    random.seed(42)
    np.random.seed(42)
    
    tokens = _arc2_special_tokens(vocab_size)
    object_colors = list(range(1, 10))
    rule_fns = [
        _arc2_rule_recolor,
        _arc2_rule_flip,
        _arc2_rule_translate,
        _arc2_rule_crop,
        _arc2_rule_count_line,
        _arc2_rule_compose,
    ]
    
    total_tasks = len(rule_fns) * count
    print(f"[Benchmark] Generating {count} task(s) of each type ({total_tasks} total) with fixed seed 42...")
    
    for rule_fn in rule_fns:
        rule_name = rule_fn.__name__.replace("_arc2_rule_", "")
        
        for task_num in range(count):
            # Retry until we get a valid task under max token length
            while True:
                make_input, apply_rule = rule_fn(object_colors, ARC2_MIN_GRID, ARC2_MAX_GRID)
                n_train = random.choice(ARC2_TRAIN_PAIRS)
                train_pairs = []
                for _ in range(n_train):
                    inp = make_input()
                    out = apply_rule(inp)
                    train_pairs.append((inp, out))
                test_inp = make_input()
                test_out = apply_rule(test_inp)
                task_tokens = _arc2_serialize_task(train_pairs, (test_inp, test_out), tokens)
                
                if len(task_tokens) <= max_task_tokens:
                    yield task_tokens, rule_name
                    break



                
def _generate_grid_z2_bruteforce(
    model,
    prefix_tokens,
    forced_dims,
    args,
    device,
    constrained_vocab=None,
    special=None,
):
    """
    Z2-guided brute force generation:
    For each cell position, try all candidate tokens and select the one with lowest z2.
    
    Args:
        model: PPTransformerLM
        prefix_tokens: np.array of prefix tokens (context)
        forced_dims: (h, w) tuple for output dimensions
        args: command line args
        device: torch device
        constrained_vocab: optional list of allowed tokens (default: 0-9)
        special: special tokens dict (needed for enc-dec mode)
    
    Returns:
        tuple: (grid np.array, per_cell_z2s dict with z2 values per candidate per cell)
    """
    from torch.amp import autocast
    
    h, w = forced_dims
    total_cells = h * w
    
    # Default vocab: 0-9 for grid cells
    candidates = constrained_vocab if constrained_vocab is not None else list(range(10))
    
    use_enc_dec = getattr(args, 'use_encoder_decoder', False)
    
    # Encoder-Decoder mode: encode prefix once
    encoder_out = None
    if use_enc_dec and special is not None:
        enc_t = torch.tensor(prefix_tokens, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=getattr(args, 'bf16', False)):
                encoder_out = model.encode(enc_t)
        # Decoder context starts with OUTPUT token + dimensions
        context = [special["OUTPUT"], h, w]
    else:
        # Standard mode: prefix + dimensions
        context = list(prefix_tokens) + [h, w]
    
    cells = []
    per_cell_z2s = {}  # {cell_idx: {token: z2}}
    
    for cell_idx in range(total_cells):
        cell_z2s = {}
        best_token = None
        best_z2 = float('inf')
        
        for candidate in candidates:
            # Build sequence with this candidate
            test_seq = context + cells + [candidate]
            x = torch.tensor(test_seq, dtype=torch.long, device=device).unsqueeze(0)
            
            # Forward pass to get z2
            with torch.no_grad():
                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=getattr(args, 'bf16', False)):
                    if use_enc_dec and encoder_out is not None:
                        logits, aux = model(
                            x,
                            encoder_out=encoder_out,
                            return_aux=True,
                            return_full_states=True,
                            force_r_value=getattr(args, 'force_r', None)
                        )
                    else:
                        logits, aux = model(
                            x,
                            return_aux=True,
                            return_full_states=True,
                            force_r_value=getattr(args, 'force_r', None)
                        )
            
            # Extract z2 for the last position (the candidate token)
            z2_full = aux.get("layer0_attn_z2")
            if z2_full is not None:
                z2_val = z2_full[0, -1, 0].item()  # [B, T, 1] -> scalar
            else:
                z2_val = float('inf')
            
            cell_z2s[candidate] = z2_val
            
            if z2_val < best_z2:
                best_z2 = z2_val
                best_token = candidate
        
        # Select best token
        cells.append(best_token)
        per_cell_z2s[cell_idx] = cell_z2s
    
    grid = np.array(cells, dtype=np.int64).reshape(h, w)
    return grid, per_cell_z2s


def _stream_generate_grid_structural(
    model,
    prefix_cache,
    state_in,
    gate_state,
    args,
    device,
    generator,
    temperature,
    top_k,
    initial_logits=None,
    prefix_tokens=None,
    test_input=None,
    position_mapping=None,
    structural_boost=2.0,
    forced_dimensions=None,
    constrained_vocab=None,  # List of allowed token IDs for cells, or None for 0-9
):
    """
    Generate grid with structural guidance from position mapping M and optional forced dimensions.
    If constrained_vocab is provided, only those token IDs are allowed for cell generation.
    """
    if initial_logits is None:
        return None, prefix_cache, state_in, gate_state
    
    last_logits = initial_logits
    
    # 1. Height
    if forced_dimensions is not None:
        h = forced_dimensions[0]
        # Note: We use the logits to forward the forced token, but we ignore the logits for sampling
    else:
        h = _sample_next_token_masked(
            last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
        )

    logits, prefix_cache, state_in, gate_state = model.forward_incremental(
        torch.tensor([[h]], device=device),
        cache=prefix_cache,
        state_in=state_in,
        gate_state=gate_state,
        force_r_value=args.force_r,
    )

    # 2. Width
    last_logits = logits[:, -1, :]
    if forced_dimensions is not None:
        w = forced_dimensions[1]
    else:
        w = _sample_next_token_masked(
            last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
        )

    logits, prefix_cache, state_in, gate_state = model.forward_incremental(
        torch.tensor([[w]], device=device),
        cache=prefix_cache,
        state_in=state_in,
        gate_state=gate_state,
        force_r_value=args.force_r,
    )
    
    # Validate dimensions
    if h <= 0 or w <= 0:
        return None, prefix_cache, state_in, gate_state

    # Flatten test input for structural guidance
    test_flat = None
    if test_input is not None and position_mapping is not None:
        test_flat = torch.tensor(test_input.flatten(), dtype=torch.long, device=device)

    cells = []
    total = h * w
    for cell_idx in range(total):
        last_logits = logits[:, -1, :]
        
        # Apply structural guidance if available
        if test_flat is not None and position_mapping is not None:
            # Compute expected token from position mapping
            # Current output position is 2 (dims) + cell_idx
            output_pos = 2 + cell_idx
            
            # We need a dummy predicted sequence of correct length for relative position calc
            # compute_structural_surprise needs len(predicted_tokens) to estimate current length
            dummy_predicted = torch.zeros(output_pos + 1, dtype=torch.long, device=device)
            
            z2_struct, expected_token = model.compute_structural_surprise(
                dummy_predicted,
                test_flat,
                position_mapping,
                output_pos,
            )
            
            # Boost expected token in logits
            if expected_token >= 0 and expected_token < 10:  # Valid grid cell value
                last_logits = model.get_structurally_guided_logits(
                    last_logits.squeeze(0),
                    expected_token,
                    1.0,  # Always apply boost when we have an expectation
                    structural_boost,
                ).unsqueeze(0)
        
        # Determine allowed vocabulary for cells
        # Use constrained vocab if provided, otherwise default to 0-9
        allowed_tokens = constrained_vocab if constrained_vocab is not None else list(range(0, 10))
        tok = _sample_next_token_masked(
            last_logits, allowed_tokens, temperature, top_k, generator
        )
        cells.append(tok)

        logits, prefix_cache, state_in, gate_state = model.forward_incremental(
            torch.tensor([[tok]], device=device),
            cache=prefix_cache,
            state_in=state_in,
            gate_state=gate_state,
            force_r_value=args.force_r,
        )

    return np.array(cells, dtype=np.int64).reshape(h, w), prefix_cache, state_in, gate_state


def _stream_generate_grid(
    model,
    prefix_cache,
    state_in,
    gate_state,
    args,
    device,
    generator,
    temperature,
    top_k,
    initial_logits=None,
    prefix_tokens=None,
    retry_on_surprise=False,
    surprise_threshold=2.0,
    max_token_retries=3,
):
    # Generate grid tokens incrementally using streaming state/caches
    if initial_logits is None:
        return None, prefix_cache, state_in, gate_state
    last_logits = initial_logits
    h = _sample_next_token_masked(
        last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
    )

    logits, prefix_cache, state_in, gate_state = model.forward_incremental(
        torch.tensor([[h]], device=device),
        cache=prefix_cache,
        state_in=state_in,
        gate_state=gate_state,
        force_r_value=args.force_r,
    )

    last_logits = logits[:, -1, :]
    w = _sample_next_token_masked(
        last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator
    )

    logits, prefix_cache, state_in, gate_state = model.forward_incremental(
        torch.tensor([[w]], device=device),
        cache=prefix_cache,
        state_in=state_in,
        gate_state=gate_state,
        force_r_value=args.force_r,
    )

    cells = []
    total = h * w
    for _ in range(total):
        last_logits = logits[:, -1, :]
        accepted = False
        retry = 0
        while not accepted and retry <= max_token_retries:
            tok = _sample_next_token_masked(
                last_logits, list(range(0, 10)), temperature, top_k, generator
            )

            cache_before = _clone_cache(prefix_cache)
            state_before = _clone_state(state_in)
            gate_before = _clone_gate(gate_state)

            logits, prefix_cache, state_in, gate_state = model.forward_incremental(
                torch.tensor([[tok]], device=device),
                cache=prefix_cache,
                state_in=state_in,
                gate_state=gate_state,
                force_r_value=args.force_r,
            )

            if retry_on_surprise and prefix_tokens is not None:
                seq = np.concatenate([prefix_tokens, [h, w], np.array(cells + [tok], dtype=np.int64)])
                if len(seq) > args.block_size:
                    seq = seq[-args.block_size:]
                x = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits_full, aux = model(x, return_aux=True, return_full_states=True, force_r_value=args.force_r)
                z2 = aux.get("layer0_attn_z2")
                if z2 is not None and z2.size(1) > 0:
                    z2_last = float(z2[0, -1, 0].item())
                    if z2_last > surprise_threshold and retry < max_token_retries:
                        prefix_cache = cache_before
                        state_in = state_before
                        gate_state = gate_before
                        retry += 1
                        continue

            accepted = True
            cells.append(tok)

    return np.array(cells, dtype=np.int64).reshape(h, w), prefix_cache, state_in, gate_state


def _run_rumination_mode(
    model,
    args,
    task,
    passes=10,
    attempts=2,
    retry_on_surprise=False,
    recompute_prefix=True,
    surprise_threshold=2.0,
    max_token_retries=3,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    special = _arc2_special_tokens(args.vocab_size)
    results = []

    for pair_idx, (test_inp, gt) in enumerate(task["test"]):
        prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)
        prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(model, prefix, args, device)
        prev_state = prefix_state
        prev_gate = prefix_gate

        for p in range(passes):
            if p == 0 or recompute_prefix:
                if p == 0:
                    gate_in = dict(prefix_gate)
                    state_in = prefix_state
                    cache_in = _clone_cache(prefix_cache)
                    logits_in = prefix_logits
                else:
                    gate_in = {"bar": prev_gate["bar"], "prev_logp": None, "t": 0}
                    prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                        model, prefix, args, device, state_in=prev_state, gate_state=gate_in
                    )
                    gate_in = dict(prefix_gate)
                    state_in = prefix_state
                    cache_in = _clone_cache(prefix_cache)
                    logits_in = prefix_logits
            else:
                gate_in = {"bar": prev_gate["bar"], "prev_logp": None, "t": 0}
                state_in = prev_state
                cache_in = _clone_cache(prefix_cache)
                logits_in = prefix_logits

            pred = None
            state_out = state_in
            gate_out = gate_in
            exact = 0

            for attempt in range(attempts):
                temperature = 0.0 if attempt == 0 else args.temperature
                top_k = 0 if attempt == 0 else args.top_k
                generator = torch.Generator(device=device)
                generator.manual_seed(args.arc_seed + p * 10 + attempt)
                pred, _, state_out, gate_out = _stream_generate_grid(
                    model,
                    _clone_cache(cache_in),
                    state_in,
                    gate_in,
                    args,
                    device,
                    generator,
                    temperature,
                    top_k,
                    initial_logits=logits_in,
                    prefix_tokens=prefix,
                    retry_on_surprise=retry_on_surprise,
                    surprise_threshold=surprise_threshold,
                    max_token_retries=max_token_retries,
                )
                exact = int(pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt))
                if exact:
                    break

            prev_state = state_out
            prev_gate = gate_out

            correct_tokens, total_tokens, token_acc = _token_accuracy(pred, gt)
            results.append({
                "pass": p,
                "exact": exact,
                "token_acc": token_acc,
                "pred": pred,
            })

    best_exact = max((r["exact"] for r in results), default=0)
    best_token = max((r["token_acc"] for r in results), default=0.0)
    return {
        "best_exact": best_exact,
        "best_token_acc": best_token,
        "results": results,
    }


def _teacher_forced_signals(model, seq, args, device):
    seq = np.array(seq, dtype=np.int64)
    mask = np.zeros(len(seq), dtype=np.float32)
    if len(seq) < 3:
        return None, None

    # Output tokens are the last grid (h, w, cells) after OUTPUT token
    # Mark only those tokens for output mask
    # Find the last OUTPUT token in seq
    output_idx = None
    for i in range(len(seq) - 1, -1, -1):
        if int(seq[i]) == _arc2_special_tokens(args.vocab_size)["OUTPUT"]:
            output_idx = i
            break
    if output_idx is not None and output_idx + 2 < len(seq):
        mask[output_idx + 1:] = 1.0

    # Align to model max seq length
    if len(seq) > args.block_size:
        seq = seq[-args.block_size:]
        mask = mask[-args.block_size:]

    x = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, aux = model(x, return_aux=True, return_full_states=True, force_r_value=args.force_r)

    # layer0 attention signals
    z2 = aux.get("layer0_attn_z2")
    c_val = aux.get("layer0_attn_c")
    k_val = aux.get("layer0_attn_K")
    r_val = aux.get("layer0_attn_R_minus")

    if z2 is None or c_val is None or k_val is None or r_val is None:
        return None, None

    mask_t = torch.tensor(mask, device=device).view(1, -1)
    out_mask = mask_t.bool()
    in_mask = ~out_mask

    def _masked_mean(x, m):
        if x.dim() == 3:
            x = x.squeeze(-1)
        vals = x[m]
        if vals.numel() == 0:
            return float("nan")
        return float(vals.mean().item())

    stats = {
        "z2_out": _masked_mean(z2, out_mask),
        "z2_in": _masked_mean(z2, in_mask),
        "c_out": _masked_mean(c_val, out_mask),
        "c_in": _masked_mean(c_val, in_mask),
        "k_out": _masked_mean(k_val, out_mask),
        "k_in": _masked_mean(k_val, in_mask),
        "r_out": _masked_mean(r_val, out_mask),
        "r_in": _masked_mean(r_val, in_mask),
    }
    return stats, mask.sum()


def _token_accuracy(pred, gt):
    total = int(gt.size)
    if pred is None or pred.shape != gt.shape:
        return 0, total, 0.0
    correct = int((pred == gt).sum())
    acc = float(correct / max(total, 1))
    return correct, total, acc


def _compute_pass_metrics(model, model_type, seq, args, device, gt_flat=None):
    seq = np.array(seq, dtype=np.int64)
    mask = np.zeros(len(seq), dtype=np.float32)
    if len(seq) < 3:
        return {"valid": 0}

    output_idx = None
    for i in range(len(seq) - 1, -1, -1):
        if int(seq[i]) == _arc2_special_tokens(args.vocab_size)["OUTPUT"]:
            output_idx = i
            break
    if output_idx is not None and output_idx + 2 < len(seq):
        mask[output_idx + 1:] = 1.0
    if mask.sum() <= 0:
        return {"valid": 0}

    if len(seq) > args.block_size:
        seq = seq[-args.block_size:]
        mask = mask[-args.block_size:]

    x = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        if model_type == "precision":
            logits, aux = model(x, return_aux=True, return_full_states=True, force_r_value=args.force_r)
        else:
            logits, _ = model(x)
            aux = {}

    B, T, V = logits.shape
    if T < 2:
        return {}

    targets = x[:, 1:].contiguous()
    logits_t = logits[:, :-1, :].contiguous()
    loss_t = F.cross_entropy(logits_t.view(-1, V), targets.view(-1), reduction='none').view(B, T - 1)

    mask_t = torch.tensor(mask, device=device).view(1, -1)[:, 1:]
    out_mask = mask_t.bool()
    in_mask = ~out_mask

    def _masked_mean(x, m):
        if x.dim() == 3:
            x = x.squeeze(-1)
        vals = x[m]
        if vals.numel() == 0:
            return float("nan")
        return float(vals.mean().item())

    # Entropy
    probs = F.softmax(logits_t, dim=-1)
    log_probs = F.log_softmax(logits_t, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)

    out_loss = (loss_t * mask_t).sum() / max(mask_t.sum().item(), 1.0)
    ppl_out = float(torch.exp(out_loss).item())

    metrics = {
        "valid": 1,
        "nll_out": float(out_loss.item()),
        "ppl_out": ppl_out,
        "entropy_out": _masked_mean(entropy, out_mask),
        "entropy_in": _masked_mean(entropy, in_mask),
    }

    if model_type == "precision":
        z2 = aux.get("layer0_attn_z2")
        c_val = aux.get("layer0_attn_c")
        k_val = aux.get("layer0_attn_K")
        r_val = aux.get("layer0_attn_R_minus")
        # Align aux to token prediction positions (1..T-1)
        if z2 is not None and z2.size(1) == T:
            z2 = z2[:, 1:, :]
        if c_val is not None and c_val.size(1) == T:
            c_val = c_val[:, 1:, :]
        if k_val is not None and k_val.size(1) == T:
            k_val = k_val[:, 1:, :]
        if r_val is not None and r_val.size(1) == T:
            r_val = r_val[:, 1:, :]
        metrics.update({
            "z2_out": _masked_mean(z2, out_mask),
            "z2_in": _masked_mean(z2, in_mask),
            "c_out": _masked_mean(c_val, out_mask),
            "c_in": _masked_mean(c_val, in_mask),
            "k_out": _masked_mean(k_val, out_mask),
            "k_in": _masked_mean(k_val, in_mask),
            "r_out": _masked_mean(r_val, out_mask),
            "r_in": _masked_mean(r_val, in_mask),
        })

        # === PER-TOKEN CORRELATION ANALYSIS ===
        if gt_flat is not None and output_idx is not None:
            # seq indexes: 0 ... output_idx (OUTPUT token) ... 
            # First predicted token is at output_idx + 1
            start_idx = output_idx + 1
            
            # Length of predicted sequence part
            pred_len = len(seq) - start_idx
            
            # Compare with ground truth (truncate to min length)
            length = min(len(gt_flat), pred_len)
            
            if length > 0:
                # Extract predicted tokens and compute correctness
                pred_segment = seq[start_idx : start_idx + length]
                gt_segment = gt_flat[:length]
                # Cast to int for storage
                correctness = (pred_segment == gt_segment).astype(int).tolist()
                
                # Extract aligned metrics directly from the aux tensors we just processed
                # z2, c_val, k_val are already sliced to match seq[1:] (prediction positions)
                # We want metrics for `seq[start_idx]`.
                # That corresponds to aux index `start_idx - 1`.
                
                aux_start = start_idx - 1
                
                def get_segment(tensor, name):
                    if tensor is None: return None
                    # tensor is [1, T-1, 1] aligned to seq[1:]
                    # We want indices [aux_start : aux_start + length]
                    vals = tensor.squeeze().cpu().numpy()
                    if aux_start < len(vals):
                       return vals[aux_start : aux_start + length].tolist()
                    return None

                token_metrics = {}
                token_metrics["z2"] = list(zip(get_segment(z2, "z2") or [], correctness))
                token_metrics["K"] = list(zip(get_segment(k_val, "K") or [], correctness))
                token_metrics["c"] = list(zip(get_segment(c_val, "c") or [], correctness))
                
                # === NEW CONTRASTIVE METRICS ===
                z2_segment = get_segment(z2, "z2")
                if z2_segment and len(z2_segment) > 1:
                    z2_arr = np.array(z2_segment)
                    
                    # z2_rank: percentile rank within output sequence (0-1, lower = less surprised)
                    # Using scipy-style rankdata approach
                    sorted_indices = np.argsort(z2_arr)
                    ranks = np.empty_like(sorted_indices)
                    ranks[sorted_indices] = np.arange(len(z2_arr))
                    z2_rank = ranks / max(len(z2_arr) - 1, 1)  # Normalize to [0, 1]
                    
                    # delta_surprise: deviation from causal EMA (computed causally)
                    # EMA at position t only uses z2[0:t]
                    lam = 0.2  # Match lam_M from config
                    ema = np.zeros_like(z2_arr)
                    running_ema = z2_arr[0]
                    for t in range(len(z2_arr)):
                        if t == 0:
                            ema[t] = z2_arr[t]  # No prior history, delta = 0
                        else:
                            ema[t] = running_ema
                        running_ema = (1 - lam) * running_ema + lam * z2_arr[t]
                    delta_surprise = z2_arr - ema
                    
                    token_metrics["z2_rank"] = list(zip(z2_rank.tolist(), correctness))
                    token_metrics["delta_surprise"] = list(zip(delta_surprise.tolist(), correctness))
                    
                    # Summary stats for CSV
                    metrics["z2_rank_out"] = float(z2_rank.mean())
                    metrics["delta_surprise_out"] = float(delta_surprise.mean())
                    metrics["z2_rank_std"] = float(z2_rank.std())
                
                # Debug Sequence Export
                if getattr(args, 'debug_task', None) is not None:
                    debug_seq = []
                    z2_vals = get_segment(z2, "z2") or []
                    k_vals = get_segment(k_val, "K") or []
                    
                    target_z = getattr(model.cfg, 'gate_target_z', 1.0)
                    width = getattr(model.cfg, 'gate_width', 2.0)
                    gate_k = getattr(model.cfg, 'gate_k', 1.0)
                    
                    import math
                    seq_len = min(len(z2_vals), len(k_vals), len(correctness))
                    
                    for i in range(seq_len):
                         zv = z2_vals[i]
                         kv = k_vals[i]
                         is_cor = correctness[i]
                         
                         log_z = math.log(zv + 1e-6)
                         gate_val = math.exp( -((log_z - target_z)**2)/width ) * (1.0 + gate_k * kv)
                         
                         debug_seq.append({
                             "step": i,
                             "z2": zv,
                             "log_z2": log_z,
                             "K": kv,
                             "gate": gate_val,
                             "correct": is_cor
                         })
                    
                    metrics["debug_sequence"] = debug_seq
                
                metrics["token_metrics"] = token_metrics
    else:
        metrics.update({
            "z2_out": float("nan"),
            "z2_in": float("nan"),
            "c_out": float("nan"),
            "c_in": float("nan"),
            "k_out": float("nan"),
            "k_in": float("nan"),
            "r_out": float("nan"),
            "r_in": float("nan"),
        })

    return metrics


def build_model(args, device):
    if args.model_type == "standard":
        cfg = StandardConfig(
            vocab_size=args.vocab_size,
            max_seq_len=args.block_size,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_model=args.d_model,
            dropout=0.0,
        )
        model = StandardTransformer(cfg)
    else:
        cfg = PPConfig(
            vocab_size=args.vocab_size,
            max_seq_len=args.block_size,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_model=args.d_model,
            dropout=0.0,
            use_disentangled=getattr(args, 'use_disentangled', False),
            use_fast_weights=getattr(args, 'use_fast_weights', False),
            use_encoder_decoder=getattr(args, 'use_encoder_decoder', False),
            n_encoder_layers=getattr(args, 'n_encoder_layers', 2),
            use_rope=getattr(args, 'use_rope', False),
        )
        # Apply Overrides
        if getattr(args, 'gate_k', None) is not None: cfg.gate_k = args.gate_k
        if getattr(args, 'gate_width', None) is not None: cfg.gate_width = args.gate_width
        if getattr(args, 'gate_target_z', None) is not None: cfg.gate_target_z = args.gate_target_z
        
        model = PPTransformerLM(cfg)

    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model_type}_best.pt")
    state = normalize_state_dict(torch.load(ckpt_path, map_location=device))
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def _print_token_correlation_analysis(all_summaries, task_type=None, title_suffix=""):
    """Print token correlation analysis, optionally filtered by task type."""
    title = "PER-TOKEN CORRELATION ANALYSIS (Correct vs Incorrect)"
    if title_suffix:
        title = f"{title} [{title_suffix}]"
    
    print("\n" + "="*80)
    print(title)
    print("="*80)
    
    # Filter summaries by task type if specified
    if task_type:
        filtered = [s for s in all_summaries if s.get("task_type") == task_type]
    else:
        filtered = all_summaries
        
    if not filtered:
        print(f"No data for analysis.")
        return
    
    # Collect all (metric_val, correct_flag) pairs
    # Include new contrastive metrics: z2_rank and delta_surprise
    data = {"z2": [], "K": [], "c": [], "z2_rank": [], "delta_surprise": []}
    
    total_tokens = 0
    correct_tokens = 0
    
    for summary in filtered:
        for p_info in summary.get("pass_infos", []):
            metrics = p_info.get("metrics", {})
            token_stats = metrics.get("token_metrics", {})
            
            for key in data:
                if key in token_stats:
                    data[key].extend(token_stats[key])
                    
    # Analyze
    for key, pairs in data.items():
        if not pairs: continue
        
        vals = np.array([p[0] for p in pairs])
        corrects = np.array([p[1] for p in pairs])
        
        total = len(vals)
        total_correct = corrects.sum()
        total_incorrect = total - total_correct
        
        if total_correct == 0 or total_incorrect == 0:
            print(f"[{key}] Not enough data for comparison (Corr={total_correct}, Wrong={total_incorrect})")
            continue
            
        mean_c = vals[corrects == 1].mean()
        mean_w = vals[corrects == 0].mean()
        
        # Point-biserial correlation
        std = vals.std()
        if std < 1e-9:
            corr = 0.0
        else:
            p = total_correct / total
            q = total_incorrect / total
            corr = (mean_c - mean_w) / std * np.sqrt(p*q)

        print(f"[{key}] Total: {total} (C:{total_correct}, W:{total_incorrect})")
        print(f"      Mean Correct: {mean_c:.4f}")
        print(f"      Mean Wrong:   {mean_w:.4f}")
        print(f"      Diff (W-C):   {mean_w - mean_c:.4f}")
        print(f"      Correlation:  {corr:.4f} (Negative = metric predicts correctness)")
        print("-" * 40)

    print("\n" + "="*80)
    print("INTRA-SEQUENCE ANALYSIS (Normalized per prediction)")
    print("="*80)
    
    # Analyze z2 differences relative to sequence mean or direct comparison
    # Ideally: For each sequence that has BOTH correct and incorrect tokens,
    # compute mean(z2_wrong) - mean(z2_correct).
    
    seq_diffs = {"z2": [], "K": [], "c": [], "z2_rank": [], "delta_surprise": []}
    
    for summary in filtered:
        for p_info in summary.get("pass_infos", []):
            metrics = p_info.get("metrics", {})
            token_stats = metrics.get("token_metrics", {})
            
            for key in seq_diffs:
                if key in token_stats:
                    pairs = token_stats[key]
                    if not pairs: continue
                    
                    vals = np.array([p[0] for p in pairs])
                    corrects = np.array([p[1] for p in pairs])
                    
                    # Need both correct and incorrect tokens to compare
                    if corrects.sum() > 0 and corrects.sum() < len(corrects):
                        mean_c = vals[corrects == 1].mean()
                        mean_w = vals[corrects == 0].mean()
                        diff = mean_w - mean_c
                        # Also relative ratio? mean_w / (mean_c + epsilon)
                        ratio = mean_w / (mean_c + 1e-6)
                        seq_diffs[key].append((diff, ratio))

    for key, diffs in seq_diffs.items():
        if not diffs:
            print(f"[{key}] No sequences with mixed (correct/incorrect) results for comparison.")
            continue
            
        diff_vals = np.array([d[0] for d in diffs])
        ratio_vals = np.array([d[1] for d in diffs])
        
        pos_diff_pct = (diff_vals > 0).mean() * 100
        
        print(f"[{key}] Analyzed {len(diffs)} mixed sequences:")
        print(f"      Mean Diff (Wrong - Correct): {diff_vals.mean():.4f}")
        print(f"      Median Diff:                 {np.median(diff_vals):.4f}")
        print(f"      % Seq where Wrong > Correct: {pos_diff_pct:.1f}%")
        print(f"[{key}] Analyzed {len(diffs)} mixed sequences:")
        print(f"      Mean Diff (Wrong - Correct): {diff_vals.mean():.4f}")
        print(f"      Median Diff:                 {np.median(diff_vals):.4f}")
        print(f"      % Seq where Wrong > Correct: {pos_diff_pct:.1f}%")
        print(f"      Mean Ratio (Wrong / Correct):{ratio_vals.mean():.4f}")
        print("-" * 40)


def _print_pass_stability_analysis(all_summaries, task_type=None, title_suffix=""):
    """Print pass stability analysis, optionally filtered by task type."""
    title = "PASS-TO-PASS STABILITY ANALYSIS (Regression vs Correction)"
    if title_suffix:
        title = f"{title} [{title_suffix}]"
    
    print("\n" + "="*80)
    print(title)
    print("="*80)
    
    # Filter summaries by task type if specified
    if task_type:
        filtered = [s for s in all_summaries if s.get("task_type") == task_type]
    else:
        filtered = all_summaries
        
    if not filtered:
        print(f"No data for analysis.")
        return
    
    transitions = {
        "stable_correct": 0, # 1 -> 1
        "stable_wrong": 0,   # 0 -> 0
        "correction": 0,     # 0 -> 1 (Fix)
        "regression": 0,     # 1 -> 0 (Break)
    }
    
    total_comparisons = 0
    
    for summary in filtered:
        pass_infos = summary.get("pass_infos", [])
        # We assume passes are sequential attempts on the same task.
        # Compare Pass i -> Pass i+1
        
        for i in range(len(pass_infos) - 1):
            p1 = pass_infos[i]
            p2 = pass_infos[i+1]
            
            # Need correctness arrays
            # We extracting them from "metrics" -> "token_metrics" -> "z2" (which has (val, correct))
            # Or reconstruct?
            
            def get_correctness(info):
                metrics = info.get("metrics", {})
                token_metrics = metrics.get("token_metrics", {})
                # Use z2 list if available, else K, etc.
                if "z2" in token_metrics:
                    return [x[1] for x in token_metrics["z2"]]
                # Try K
                if "K" in token_metrics:
                    return [x[1] for x in token_metrics["K"]]
                return []

            c1 = get_correctness(p1)
            c2 = get_correctness(p2)
            
            # Compare overlap
            length = min(len(c1), len(c2))
            if length == 0: continue
            
            for k in range(length):
                v1 = c1[k]
                v2 = c2[k]
                
                if v1 == 1 and v2 == 1:
                    transitions["stable_correct"] += 1
                elif v1 == 0 and v2 == 0:
                    transitions["stable_wrong"] += 1
                elif v1 == 0 and v2 == 1:
                    transitions["correction"] += 1
                elif v1 == 1 and v2 == 0:
                    transitions["regression"] += 1
                    
                total_comparisons += 1
                
    if total_comparisons == 0:
        print("No consecutive passes with metric data found.")
        return

    print(f"Total Token Transitions Analyzed: {total_comparisons}")
    
    sc = transitions["stable_correct"]
    sw = transitions["stable_wrong"]
    corr = transitions["correction"]
    regr = transitions["regression"]
    
    print(f"Stable Correct: {sc} ({sc/total_comparisons*100:.1f}%)")
    print(f"Stable Wrong:   {sw} ({sw/total_comparisons*100:.1f}%)")
    print(f"CORRECTION (0->1): {corr} ({corr/total_comparisons*100:.1f}%)")
    print(f"REGRESSION (1->0): {regr} ({regr/total_comparisons*100:.1f}%)")
    
    # Net Improvement
    net = corr - regr
    print(f"Net Improvement:   {net} ({net/total_comparisons*100:.1f}%)")
    
    if regr > 0:
        ratio = corr / regr
        print(f"Correction/Regression Ratio: {ratio:.2f}x (Higher is better)")
    else:
        print(f"Correction/Regression Ratio: Infinite (No Regressions)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="precision", choices=["standard", "precision"])
    parser.add_argument("--checkpoint_dir", type=str, default=str(paths.CHECKPOINT_DIR))
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--arc_tasks", type=int, default=50)
    parser.add_argument("--arc_max_grid", type=int, default=ARC2_MAX_GRID)
    parser.add_argument("--arc_seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--progressive_temp", action="store_true", help="Increase temperature after 3 passes")
    parser.add_argument("--geometric_align", action="store_true", help="Align inputs to outputs using geometric consistency")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--force_r", type=float, default=None)
    parser.add_argument("--output_csv", type=str, default=str(paths.REPORTS_DIR / "arc2" / "arc2_precision_analysis.csv"))
    parser.add_argument("--double_pass", action="store_true", help="Use draft output to agitate state and regenerate.")
    parser.add_argument("--num_passes", type=int, default=1, help="Number of iterative passes per task (precision only).")
    parser.add_argument("--retry_on_surprise", action="store_true", help="Resample a token if surprise spikes after generating it.")
    parser.add_argument("--surprise_threshold", type=float, default=2.0, help="z2 threshold to trigger token retry.")
    parser.add_argument("--max_token_retries", type=int, default=3, help="Max retries per token when surprise spikes.")
    parser.add_argument("--rumination_sweep", action="store_true", help="Run multiple rumination strategies on 1 task.")
    parser.add_argument("--use_train_data", action="store_true", help="Use arc2 train.bin from --data_dir instead of generated tasks.")
    parser.add_argument("--data_dir", type=str, default=str(paths.DATA_DIR / "arc2"))

    parser.add_argument("--view_task", action="store_true", help="Print ARC task grids and per-pass predictions.")
    parser.add_argument("--debug_task", type=int, default=None, help="Index of task to debug (runs only this task)")
    parser.add_argument("--view_task_clear", action="store_true", help="Clear screen between pass renders (Windows-friendly).")
    parser.add_argument("--view_task_no_color", action="store_true", help="Disable ANSI coloring in view mode.")
    
    # === NEW: Relational Learning System ===
    parser.add_argument("--use_disentangled", action="store_true", default=True, help="Use disentangled content/position embeddings.")
    parser.add_argument("--use_fast_weights", action="store_true", default=True, help="Use Hebbian fast weights for in-context learning.")
    parser.add_argument("--use_structural_guidance", action="store_true", default=True, help="Use position mapping M to guide generation.")
    parser.add_argument("--structural_boost", type=float, default=2.0, help="Boost strength for structurally expected tokens.")
    
    # === ENCODER-DECODER ARCHITECTURE ===
    parser.add_argument("--use_encoder_decoder", action="store_true", help="Use encoder-decoder architecture for bidirectional input processing.")
    parser.add_argument("--n_encoder_layers", type=int, default=2, help="Number of bidirectional encoder layers.")
    
    # === Z2 BRUTE FORCE SEARCH ===
    parser.add_argument("--z2_brute_force", action="store_true", help="Use z2-guided brute force: test all tokens at each position, select lowest z2.")
    parser.add_argument("--benchmark_mode", action="store_true", help="Run consistent benchmark (N tasks of each type, fixed seed)")
    parser.add_argument("--benchmark_count", type=int, default=1, help="Number of tasks to generate per type in benchmark mode")
    
    # === ROTARY POSITION EMBEDDINGS ===
    parser.add_argument("--use_rope", action="store_true", help="Use Rotary Position Embeddings for relative position attention.")
    
    # === GATING PARAMS ===
    parser.add_argument("--gate_k", type=float, default=None)
    parser.add_argument("--gate_width", type=float, default=None)
    parser.add_argument("--gate_target_z", type=float, default=None)
    parser.add_argument("--state_decay", type=float, default=1.0, help="State decay factor between passes (0=full reset, 1=no decay)")
    
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(args.arc_seed)
    np.random.seed(args.arc_seed)

    model = build_model(args, device)
    special = _arc2_special_tokens(args.vocab_size)

    if args.benchmark_mode:
        num_types = 6  # recolor, flip, translate, crop, count_line, compose
        gen = _arc2_benchmark_generator(args.vocab_size, count=args.benchmark_count)
        args.arc_tasks = num_types * args.benchmark_count  # Exact count
    else:
        gen = _arc2_task_generator(args.vocab_size, max_task_tokens=ARC2_MAX_TASK_TOKENS, return_name=True)

    train_data = None
    train_starts = None
    if args.use_train_data and not args.benchmark_mode:
        train_path = os.path.join(args.data_dir, "train.bin")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"train.bin not found at {train_path}")
        train_data = np.memmap(train_path, dtype=np.uint16, mode='r')
        special_tokens = _arc2_special_tokens(args.vocab_size)
        train_starts = np.where(np.array(train_data, copy=False) == special_tokens["TASK_START"])[0]
        if len(train_starts) == 0:
            raise RuntimeError("No ARC2 TASK_START tokens found in train.bin")

    if args.block_size < ARC2_MAX_TASK_TOKENS:
        raise ValueError(f"ARC2 requires block_size >= {ARC2_MAX_TASK_TOKENS} (got {args.block_size}).")
    rows = []
    all_summaries = []
    total = 0
    solved = 0
    pass_totals = None
    last_view_lines = 0
    if args.view_task and args.view_task_clear is False and os.name == "nt":
        # Default to clearing screen on Windows for reliable overwrite
        args.view_task_clear = True

    
    # Store per-task metrics for aggregation
    all_metrics = []
    
    for task_idx in range(args.arc_tasks):
        current_task_type = "unknown"
        if args.benchmark_mode:
            try:
                task_tokens, current_task_type = next(gen)
            except StopIteration:
                print("Benchmark complete (all task types covered).")
                break
        elif train_data is not None:
            # Sample task-aligned window starting at TASK_START
            for _ in range(50):
                start = int(np.random.choice(train_starts))
                end = start + ARC2_MAX_TASK_TOKENS
                if end >= len(train_data):
                    continue
                task_tokens = train_data[start:end]
                if special_tokens["TASK_END"] in task_tokens:
                    break
            else:
                task_tokens = train_data[start:end]
            current_task_type = "train_sample"
        else:
            task_tokens, current_task_type = next(gen)
    
        if args.debug_task is not None and task_idx != args.debug_task:
            continue

        tasks = _arc2_parse_tasks(task_tokens, args.vocab_size, args.arc_max_grid * args.arc_max_grid, max_tasks=1)
        if not tasks:
            continue
        task = tasks[0]
        task["type"] = current_task_type
        
        # Geometric Alignment
        align_transform = "none"
        if args.geometric_align:
            aligner = GeometricAligner()
            align_transform = aligner.fit(task["train"])
            if align_transform != "identity":
                task = aligner.apply(task)
        task["align_transform"] = align_transform

        if args.view_task:
            print("\n" + "=" * 60)
            print(f"[Task {task_idx + 1}] Train Pairs: {len(task['train'])} | Test Pairs: {len(task['test'])}")
            for i, (inp, out) in enumerate(task["train"], start=1):
                print(f"\nTrain Pair {i} - Input:\n{_render_grid(inp)}")
                print(f"Train Pair {i} - Output:\n{_render_grid(out)}")

        if args.rumination_sweep:
            modes = [
                {"name": "baseline", "retry": False, "recompute": True},
                {"name": "retry_on_surprise", "retry": True, "recompute": True},
                {"name": "no_recompute_prefix", "retry": False, "recompute": False},
            ]
            print(f"[RuminationSweep] Task {task_idx + 1} | passes=10 attempts=2")
            for m in modes:
                res = _run_rumination_mode(
                    model,
                    args,
                    task,
                    passes=10,
                    attempts=2,
                    retry_on_surprise=m["retry"],
                    recompute_prefix=m["recompute"],
                    surprise_threshold=args.surprise_threshold,
                    max_token_retries=args.max_token_retries,
                )
                print(
                    f"[RuminationSweep] {m['name']} | "
                    f"best_exact {res['best_exact']} | "
                    f"best_token_acc {res['best_token_acc']:.3f}"
                )
            return

        # Reset fast weights at the start of each task (crucial for stability)
        if hasattr(model, 'reset_fast_weights'):
            model.reset_fast_weights()
        
        # Set task type for task-specific gating
        if hasattr(model, 'set_task_type'):
            model.set_task_type(current_task_type)

        for pair_idx, (test_inp, gt) in enumerate(task["test"]):
            total += 1
            prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)
            matched = False
            matched_initial = False
            matched_double_pass = False
            used_attempts = 0
            pass_infos = []
            pass_count = max(1, int(args.num_passes))
            
            # Compute position mapping M for structural guidance
            position_mapping = None
            forced_dims_pred = None
            if getattr(args, 'use_structural_guidance', False) and args.model_type == "precision":
                position_mapping = _compute_arc_position_mapping(model, task, device)
                dim_predictor = DimensionPredictor()
                forced_dims_pred = dim_predictor.predict(task['train'], test_inp)
            
            # Compute constrained vocabulary (only use colors from test input if pattern holds)
            constrained_vocab = _compute_constrained_vocab(task, test_inp)
            
            if args.model_type != "precision":
                pass_count = 1

            if pass_count == 1:
                # === Z2 BRUTE FORCE MODE ===
                if getattr(args, 'z2_brute_force', False) and args.model_type == "precision":
                    # Use ground truth dimensions for fair comparison
                    gt_h, gt_w = gt.shape
                    pred, per_cell_z2s = _generate_grid_z2_bruteforce(
                        model,
                        prefix,
                        (gt_h, gt_w),
                        args,
                        device,
                        constrained_vocab=constrained_vocab,
                        special=special,
                    )
                    used_attempts = 1
                    if pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt):
                        matched = True
                        matched_initial = True
                    
                    # Print z2 brute force statistics
                    if pred is not None:
                        print(f"\\n  Z2 Brute Force Task {task_idx+1}:")
                        print(f"    Predicted: {pred.flatten().tolist()}")
                        print(f"    Ground Truth: {gt.flatten().tolist()}")
                        print(f"    Exact Match: {matched}")
                        correct_cells = np.sum(pred == gt)
                        total_cells = pred.size
                        print(f"    Cell Accuracy: {correct_cells}/{total_cells} ({100*correct_cells/total_cells:.1f}%)")
                else:
                    # Standard generation loop
                    for attempt in range(args.attempts):
                        if attempt == 0:
                            temperature = 0.0
                            top_k = 0
                        else:
                            temperature = args.temperature
                            top_k = args.top_k

                        generator = torch.Generator(device=device)
                        generator.manual_seed(args.arc_seed + task_idx * 1000 + pair_idx * 10 + attempt)

                        pred = _arc2_generate_grid(
                            model,
                            args.model_type,
                            prefix,
                            args,
                            device,
                            generator,
                            temperature,
                            top_k,
                        )
                        used_attempts = attempt + 1
                        if pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt):
                            matched = True
                            matched_initial = True
                            break

                correct_tokens, total_tokens, token_acc = _token_accuracy(pred, gt)
                pass_metrics = {"valid": 0}
                if pred is not None:
                    pred_seq = np.concatenate([prefix, np.array(_arc2_serialize_grid(pred), dtype=np.int64)])
                    pass_metrics = _compute_pass_metrics(model, args.model_type, pred_seq, args, device, gt_flat=gt.flatten())
                pass_infos.append({
                    "pass": 0,
                    "pred": pred,
                    "exact": int(matched),
                    "correct_tokens": correct_tokens,
                    "total_tokens": total_tokens,
                    "token_acc": token_acc,
                    "metrics": pass_metrics,
                })
                if args.view_task:
                    if args.view_task_clear:
                        os.system("cls")
                    elif last_view_lines > 0:
                        print(f"\x1b[{last_view_lines}F\x1b[J", end="")
                    block, line_count = _render_side_by_side(test_inp, gt, pred, use_color=not args.view_task_no_color)
                    print(f"\nTest Pair {pair_idx + 1} | Pass 0\n{block}")
                    last_view_lines = line_count + 2
                print(
                    f"[ARC2-Analysis] Task {task_idx + 1}/{args.arc_tasks} "
                    f"Pair {pair_idx + 1}/{len(task['test'])} "
                    f"Pass 0 | Exact {int(matched)} | "
                    f"TokenAcc {token_acc:.3f} | "
                    f"NLL {pass_metrics.get('nll_out', -1.0):.3f} | "
                    f"PPL {pass_metrics.get('ppl_out', -1.0):.2f} | "
                    f"H {pass_metrics.get('entropy_out', -1.0):.3f} | "
                    f"z2 {pass_metrics.get('z2_out', -1.0):.3f} | "
                    f"c {pass_metrics.get('c_out', -1.0):.3f} | "
                    f"K {pass_metrics.get('k_out', -1.0):.3f} | "
                    f"R {pass_metrics.get('r_out', -1.0):.3f} | "
                    f"Pred {pred.shape[0] if pred is not None else -1}x{pred.shape[1] if pred is not None else -1}",
                    flush=True
                )
            else:
                if args.model_type != "precision":
                    pass_count = 1
                else:
                    prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(model, prefix, args, device)
                    
                    # Snapshot fast weights learned from prefix
                    fast_weight_snapshot = None
                    if hasattr(model, 'save_fast_weights'):
                        fast_weight_snapshot = model.save_fast_weights()
                        
                    prev_state = prefix_state
                    prev_gate = prefix_gate

                    for p in range(pass_count):
                        # Restore fast weights for this pass (Independent Attempt)
                        if fast_weight_snapshot is not None and hasattr(model, 'load_fast_weights'):
                            model.load_fast_weights(fast_weight_snapshot)
                            
                        if p == 0:
                            gate_in = dict(prefix_gate)
                            state_in = prefix_state
                            cache_in = _clone_cache(prefix_cache)
                            logits_in = prefix_logits
                        else:
                            gate_in = {
                                "bar": prev_gate["bar"],
                                "prev_logp": None,
                                "t": 0,
                            }
                            # Reset fast weights if needed
                            if hasattr(model, 'reset_fast_weights'):
                                model.reset_fast_weights()
                            
                            # Recompute prefix with agitated state (single call, not double)
                            prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                                model, prefix, args, device, state_in=prev_state, gate_state=gate_in
                            )
                            
                            gate_in = dict(prefix_gate)
                            state_in = prefix_state
                            cache_in = _clone_cache(prefix_cache)
                            logits_in = prefix_logits

                        pred = None
                        state_out = state_in
                        gate_out = gate_in
                        exact = 0

                        for attempt in range(args.attempts):
                            if attempt == 0:
                                temperature = 0.0
                                top_k = 0
                            else:
                                temperature = args.temperature
                                if args.progressive_temp and p >= 3:
                                    temperature += (p - 2) * 0.1
                                top_k = args.top_k

                            generator = torch.Generator(device=device)
                            generator.manual_seed(args.arc_seed + task_idx * 1000 + pair_idx * 100 + p * 10 + attempt)

                            # Use structural guidance if available, else standard generation
                            if position_mapping is not None:
                                pred, _, state_out, gate_out = _stream_generate_grid_structural(
                                    model,
                                    _clone_cache(cache_in),
                                    state_in,
                                    gate_in,
                                    args,
                                    device,
                                    generator,
                                    temperature,
                                    top_k,
                                    initial_logits=logits_in,
                                    prefix_tokens=prefix,
                                    test_input=test_inp,
                                    position_mapping=position_mapping,
                                    structural_boost=getattr(args, 'structural_boost', 2.0),
                                    forced_dimensions=forced_dims_pred,
                                    constrained_vocab=constrained_vocab,
                                )
                            else:
                                pred, _, state_out, gate_out = _stream_generate_grid(
                                    model,
                                    _clone_cache(cache_in),
                                    state_in,
                                    gate_in,
                                    args,
                                    device,
                                    generator,
                                    temperature,
                                    top_k,
                                    initial_logits=logits_in,
                                    prefix_tokens=prefix,
                                    retry_on_surprise=args.retry_on_surprise,
                                    surprise_threshold=args.surprise_threshold,
                                    max_token_retries=args.max_token_retries,
                                )

                            exact = int(pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt))
                            if exact:
                                break

                        prev_state = state_out
                        prev_gate = gate_out
                        
                        # Apply state decay to prevent over-accumulation
                        if hasattr(args, 'state_decay') and args.state_decay < 1.0:
                            decay = args.state_decay
                            # Decay state toward initial values (only if dict with tensor values)
                            if isinstance(prev_state, dict) and isinstance(prefix_state, dict):
                                for key in list(prev_state.keys()):
                                    if key in prefix_state and isinstance(prev_state[key], torch.Tensor):
                                        init_val = prefix_state[key].clone()
                                        curr_val = prev_state[key].clone()
                                        decayed = init_val + decay * (curr_val - init_val)
                                        prev_state[key] = decayed

                        correct_tokens, total_tokens, token_acc = _token_accuracy(pred, gt)
                        pass_metrics = {"valid": 0}
                        if pred is not None:
                            pred_seq = np.concatenate([prefix, np.array(_arc2_serialize_grid(pred), dtype=np.int64)])
                            pass_metrics = _compute_pass_metrics(model, args.model_type, pred_seq, args, device, gt_flat=gt.flatten())
                        pass_infos.append({
                            "pass": p,
                            "pred": pred,
                            "exact": exact,
                            "correct_tokens": correct_tokens,
                            "total_tokens": total_tokens,
                            "token_acc": token_acc,
                            "metrics": pass_metrics,
                        })
                        if args.view_task:
                            if args.view_task_clear:
                                os.system("cls")
                            elif last_view_lines > 0:
                                print(f"\x1b[{last_view_lines}F\x1b[J", end="")
                            block, line_count = _render_side_by_side(test_inp, gt, pred, use_color=not args.view_task_no_color)
                            print(f"\nTest Pair {pair_idx + 1} | Pass {p}\n{block}")
                            last_view_lines = line_count + 2
                        print(
                            f"[ARC2-Analysis] Task {task_idx + 1}/{args.arc_tasks} "
                            f"Pair {pair_idx + 1}/{len(task['test'])} "
                            f"Pass {p} | Exact {exact} | "
                            f"TokenAcc {token_acc:.3f} | "
                            f"NLL {pass_metrics.get('nll_out', -1.0):.3f} | "
                            f"PPL {pass_metrics.get('ppl_out', -1.0):.2f} | "
                            f"H {pass_metrics.get('entropy_out', -1.0):.3f} | "
                            f"z2 {pass_metrics.get('z2_out', -1.0):.3f} | "
                            f"c {pass_metrics.get('c_out', -1.0):.3f} | "
                            f"K {pass_metrics.get('k_out', -1.0):.3f} | "
                            f"R {pass_metrics.get('r_out', -1.0):.3f} | "
                            f"Pred {pred.shape[0] if pred is not None else -1}x{pred.shape[1] if pred is not None else -1}",
                            flush=True
                        )

                        if exact and not matched:
                            matched = True
                            matched_double_pass = (p > 0)
                            # If exact match, we stop and keep this prediction
                            break 
                        
                    # After all passes (or break), if not matched, select best via heuristics if enabled
                    if not matched and len(pass_infos) > 0:
                        # Filter valid predictions
                        valid_passes = [info for info in pass_infos if info["pred"] is not None]
                        if len(valid_passes) > 0:
                            # Selection Strategy: Minimize k_out (Error Signal)
                            # User interpretation: k_out strongly correlates (+0.54) with Error. 
                            # So consistent behavior is Minimizing k_out.
                            best_pass = min(valid_passes, key=lambda x: x["metrics"].get("k_out", float('inf')))
                            
                            # Log selection
                            sel_k = best_pass["metrics"].get("k_out", -1)
                            print(f"    [Selection] No exact match. Selected based on min(k_out)={sel_k:.3f}")
                            
                            # Use this prediction for final reporting
                            pred = best_pass["pred"]
                            # Update statistics based on selected prediction?
                            # The script calculates aggregate stats later based on 'pred' variable state?
                            # Currently 'pred' holds the LAST pass result if loop finished without break.
                            # We update it to hold the SELECTED result.

            if args.double_pass and pass_count == 1 and args.model_type == "precision":
                prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(model, prefix, args, device)
                base_cache = _clone_cache(prefix_cache)
                base_state = prefix_state

                generator = torch.Generator(device=device)
                generator.manual_seed(args.arc_seed + task_idx * 1000 + pair_idx * 10 + 99)
                draft, _, draft_state, draft_gate = _stream_generate_grid(
                    model,
                    _clone_cache(prefix_cache),
                    base_state,
                    dict(prefix_gate),
                    args,
                    device,
                    generator,
                    0.0,
                    0,
                    initial_logits=prefix_logits,
                    prefix_tokens=prefix,
                    retry_on_surprise=args.retry_on_surprise,
                    surprise_threshold=args.surprise_threshold,
                    max_token_retries=args.max_token_retries,
                )

                if draft is not None:
                    reset_gate = {
                        "bar": draft_gate["bar"],
                        "prev_logp": prefix_gate["prev_logp"],
                        "t": prefix_gate["t"],
                    }
                    generator = torch.Generator(device=device)
                    generator.manual_seed(args.arc_seed + task_idx * 1000 + pair_idx * 10 + 199)
                    pred2, _, _, _ = _stream_generate_grid(
                        model,
                        base_cache,
                        draft_state,
                        reset_gate,
                        args,
                        device,
                        generator,
                        0.0,
                        0,
                        initial_logits=prefix_logits,
                        prefix_tokens=prefix,
                        retry_on_surprise=args.retry_on_surprise,
                        surprise_threshold=args.surprise_threshold,
                        max_token_retries=args.max_token_retries,
                    )
                    exact2 = int(pred2 is not None and pred2.shape == gt.shape and np.array_equal(pred2, gt))
                    correct_tokens, total_tokens, token_acc = _token_accuracy(pred2, gt)
                    pass_infos.append({
                        "pred": pred2,
                        "exact": exact2,
                        "correct_tokens": correct_tokens,
                        "total_tokens": total_tokens,
                        "token_acc": token_acc,
                    })
                    if exact2:
                        matched = True
                        matched_double_pass = True

            if matched:
                solved += 1

            # Teacher-forced signals on gold output
            full_seq = np.concatenate([prefix, np.array(_arc2_serialize_grid(gt), dtype=np.int64)])
            signal_stats, out_tokens = _teacher_forced_signals(model, full_seq, args, device)
            if signal_stats is None:
                signal_stats = {k: float("nan") for k in ["z2_out", "z2_in", "c_out", "c_in", "k_out", "k_in", "r_out", "r_in"]}
                out_tokens = 0

            gt_h, gt_w = gt.shape
            row = {
                "task_idx": task_idx,
                "pair_idx": pair_idx,
                "task_type": task.get("type", "unknown"),
                "align_transform": task.get("align_transform", "none"),
                "gt_h": int(gt_h),
                "gt_w": int(gt_w),
                "output_tokens": int(out_tokens) if out_tokens is not None else 0,
                "correct": int(matched),
                "correct_initial": int(matched_initial),
                "correct_double_pass": int(matched_double_pass),
                "attempts": int(used_attempts),
                **signal_stats,
            }

            for p_idx, info in enumerate(pass_infos):
                row[f"pass{p_idx}_exact"] = int(info["exact"])
                row[f"pass{p_idx}_correct_tokens"] = int(info["correct_tokens"])
                row[f"pass{p_idx}_total_tokens"] = int(info["total_tokens"])
                row[f"pass{p_idx}_token_acc"] = float(info["token_acc"])
                pred = info["pred"]
                ph = int(pred.shape[0]) if pred is not None else -1
                pw = int(pred.shape[1]) if pred is not None else -1
                row[f"pass{p_idx}_pred_h"] = ph
                row[f"pass{p_idx}_pred_w"] = pw
                row[f"pass{p_idx}_dim_correct"] = 1 if (ph == gt_h and pw == gt_w) else 0
                
                metrics = info.get("metrics", {})
                for key, val in metrics.items():
                    if isinstance(val, (dict, list)):
                        continue
                    if val is None:
                        row[f"pass{p_idx}_{key}"] = -1.0
                    elif isinstance(val, float) and np.isnan(val):
                        row[f"pass{p_idx}_{key}"] = -1.0
                    else:
                        row[f"pass{p_idx}_{key}"] = float(val)
                
                # Calculate delta_z2 (trajectory)
                if key == "z2_out":
                     current_z2 = float(val) if val is not None else -1.0
                     if p_idx > 0:
                         prev_key = f"pass{p_idx-1}_z2_out"
                         prev_z2 = row.get(prev_key, -1.0)
                         if prev_z2 != -1.0 and current_z2 != -1.0:
                             row[f"pass{p_idx}_delta_z2"] = current_z2 - prev_z2
                         else:
                             row[f"pass{p_idx}_delta_z2"] = 0.0
                     else:
                         row[f"pass{p_idx}_delta_z2"] = 0.0

            # Calculate Autonomous Selection (Self-Verification)
            min_z2 = float('inf')
            selected_info = None
            
            # Group predictions for Consensus
            # dict: hash(pred_bytes) -> {count, sum_z2, exact, pred, z2_vals}
            clusters = {}
            
            for info in pass_infos:
                pred = info["pred"]
                if pred is None: continue
                # Use bytes as key for numpy array
                key = pred.tobytes()
                
                metrics = info.get("metrics", {})
                z2_val = metrics.get("z2_out", float('inf'))
                if z2_val == -1.0: z2_val = float('inf')
                
                if key not in clusters:
                    clusters[key] = {
                        "count": 0,
                        "sum_z2": 0.0,
                        "min_z2": float('inf'),
                        "exact": info["exact"],
                        "token_acc": info["token_acc"],
                        "z2_vals": []
                    }
                
                clusters[key]["count"] += 1
                if z2_val != float('inf'):
                    clusters[key]["sum_z2"] += z2_val
                    clusters[key]["min_z2"] = min(clusters[key]["min_z2"], z2_val)
                    clusters[key]["z2_vals"].append(z2_val)
                    
                # Standard Min-z2 logic
                if z2_val < min_z2:
                    min_z2 = z2_val
                    selected_info = info
            

            
            # 1. Best z2 (Existing)
            selected_exact = 0
            if selected_info:
                selected_exact = int(selected_info["exact"])

            # 2. Majority Vote
            best_vote_key = None
            max_votes = -1
            min_z2_tiebreaker = float('inf')
            
            for k, v in clusters.items():
                if v["count"] > max_votes:
                    max_votes = v["count"]
                    best_vote_key = k
                    min_z2_tiebreaker = v["min_z2"]
                elif v["count"] == max_votes:
                    if v["min_z2"] < min_z2_tiebreaker:
                        best_vote_key = k
                        min_z2_tiebreaker = v["min_z2"]
                        
            vote_exact = 0
            if best_vote_key:
                vote_exact = int(clusters[best_vote_key]["exact"])
                
            row["selected_exact"] = selected_exact
            row["vote_exact"] = vote_exact
            row["unique_solutions"] = len(clusters)
            
            # Attempt Analysis
            # matched_initial is "Pass 0 Attempt 0"? No, matched_initial was "Pass 0" (any attempt?)
            # Actually, `matched` (line 1336) is cumulative.
            # I need specific attempt info.
            # `pass_infos` lists sequential passes.
            # Wait, `pass_infos` is FLATTENED across attempts?
            # Let's check loop structure again (Step 523/520).
            # No, `pass_infos` is append-only.
            # If `attempts=2` and `num_passes=10`, `pass_infos` has size 2*10? OR max 20 if failed?
            # The loop (line 1149): `for p in range(pass_count)`.
            # Inside: `for attempt in range(args.attempts)`.
            # `pass_infos.append`.
            # So `pass_infos` contains entries for (p=0,a=0), (p=0,a=1), (p=1,a=0), etc.
            # BUT wait, the loop structure:
            # For each Pass P:
            #   For attempt A:
            #     Generate. Add to pass_infos.
            #     If exact, `found_solution=True`.
            #   If found, break Pass loop.
            # So if (p=0, a=0) fails, (p=0, a=1) runs.
            # If (p=0, a=0) succeeds, `matched_pass=True`, we break attempt loop?
            # Line 1195 (Step 532): `if exact: matched_pass=True; break`.
            # So if attempt 0 succeeds, attempt 1 is SKIPPED for that pass.
            
            # This makes Attempt Analysis hard if we skip on success?
            # User wants "check how model performs running on same task twice... verify if running more than once yields higher prob".
            # My current logic running until success IS verification. If att0 fails and att1 succeeds, then "more than once" helped.
            # We can count how many times `matched_pass` happened at attempt > 0?
            # Or pass_infos length.
            # Actually, calculate "Marginal Gain" involves counting tasks where `attempt 0` failed ALL passes, but `attempt 1` solved it?
            # But "attempts" are inside Pass loop.
            # So "Attempt 1" (aka second try at current state) is a retry at SAME state.
            
            row["attempts_needed_max"] = 0 
            # We can't easily extract attempt idx from pass_infos list order unless we know it.
            # But we can calculate "Composite Score" for every entry.
            
            for info in pass_infos:
                m = info.get("metrics", {})
                z2 = m.get("z2_out", 0)
                r_val = m.get("r_out", 0)
                k_val = m.get("k_out", 0)
                if z2 != -1 and r_val != -1 and k_val != -1:
                    # Composite: R - z2 - K. (Scales might differ, but raw sum is a start)
                    # R is ~100-300. z2 is ~0.5-1.0. K is ~0.05.
                    # R dominates!
                    # We should normalize or use R alone?
                    # User said R correlates 0.77.
                    # Let's use `R / (z2 + 0.1)`. High R, Low z2.
                    # Or `R_score = R`. `z2_score = 1/z2`.
                    # Let's try `R - (z2 * 100)`.
                    info["metrics"]["composite"] = r_val - (z2 * 100.0) - (k_val * 1000.0)
            
            # Update row with composite scores
            for p_idx, info in enumerate(pass_infos):
                val = info["metrics"].get("composite", -1.0)
                row[f"pass{p_idx}_composite"] = val

            # row collection will pick up "composite" if I add it to `metric_lists`.
            # I need to add "composite" to `metric_lists` in the correlation block (later in file).


            rows.append(row)
            all_summaries.append({
                "task_idx": task_idx,
                "task_type": current_task_type,
                "pass_infos": pass_infos
            })

        print(f"[ARC2-Analysis] Task {task_idx + 1}/{args.arc_tasks} | Overall {solved}/{total}", flush=True)

    # Save CSV
    if rows:
        os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    pass_summary = {}
    if rows:
        max_pass = -1
        for k in rows[0].keys():
            if k.startswith("pass") and "_exact" in k:
                try:
                    idx = int(k.split("_")[0].replace("pass", ""))
                    max_pass = max(max_pass, idx)
                except ValueError:
                    continue
        for p in range(max_pass + 1):
            exacts = [r.get(f"pass{p}_exact", 0) for r in rows]
            token_accs = [r.get(f"pass{p}_token_acc", 0.0) for r in rows]
            dims = [r.get(f"pass{p}_dim_correct", 0) for r in rows]
            
            pass_summary[f"pass{p}_exact_rate"] = float(sum(exacts) / total)
            pass_summary[f"pass{p}_token_acc"] = float(sum(token_accs) / total)
            pass_summary[f"pass{p}_dim_acc"] = float(sum(dims) / total)

    # === Correlation Analysis ===
    correlations = {}
    if rows:
        # Collect all pass outcomes across all tasks/passes
        all_exact = []
        metric_lists = {
            "z2_out": [], "c_out": [], "k_out": [], "r_out": [], 
            "entropy_out": [], "nll_out": []
        }
        
        for r in rows:
            for k, v in r.items():
                if k.endswith("_exact"):
                    pass_idx = k.split("_")[0] # e.g. "pass0"
                    # Check if we have valid metrics for this pass
                    # Metrics keys: pass0_z2_out, etc.
                    is_valid_pass = True
                    pass_metrics = {}
                    for m_key in metric_lists.keys():
                        full_key = f"{pass_idx}_{m_key}"
                        # Ensure key exists and is not sentinel -1.0
                        if full_key in r and r[full_key] != -1.0:
                            pass_metrics[m_key] = r[full_key]
                        else:
                            is_valid_pass = False
                            break
                    
                    if is_valid_pass:
                        all_exact.append(v)
                        for m_key in metric_lists.keys():
                            metric_lists[m_key].append(pass_metrics[m_key])
                            
        # Compute correlations
        # Need variance in outcome to correlate
        unique_exact = set(all_exact)
        if len(all_exact) > 5 and len(unique_exact) > 1:
             for m_key, vals in metric_lists.items():
                 # Point-biserial correlation
                 corr = np.corrcoef(all_exact, vals)[0, 1]
                 if not np.isnan(corr):
                     correlations[m_key] = float(corr)
        elif len(unique_exact) == 1:
             correlations["note"] = f"No variance in exact match (all {list(unique_exact)[0]})"

    # Per-Pass Correlation Analysis
    per_pass_correlations = {}
    if rows:
        max_pass_idx = 0
        # Determine max pass by inspecting first row
        for k in rows[0].keys():
            if k.startswith("pass") and "_exact" in k:
                try:
                     idx = int(k.split("_")[0].replace("pass", ""))
                     max_pass_idx = max(max_pass_idx, idx)
                except:
                     pass
        
        for p in range(max_pass_idx + 1):
             exacts = []
             z2s = []
             deltas = []
             for r in rows:
                 ex = r.get(f"pass{p}_exact", -1)
                 z2 = r.get(f"pass{p}_z2_out", -1.0)
                 dz2 = r.get(f"pass{p}_delta_z2", -999.0) # check for meaningful delta
                 
                 if ex != -1 and z2 != -1.0:
                     exacts.append(ex)
                     z2s.append(z2)
                     if dz2 != -999.0:
                         deltas.append(dz2)
             
             if len(exacts) > 5 and len(set(exacts)) > 1:
                 c_z2 = np.corrcoef(exacts, z2s)[0, 1]
                 if not np.isnan(c_z2):
                    per_pass_correlations[f"pass{p}_z2_corr"] = float(c_z2)
                 
                 if deltas:
                    c_d = np.corrcoef(exacts, deltas)[0, 1]
                    if not np.isnan(c_d):
                        per_pass_correlations[f"pass{p}_delta_corr"] = float(c_d)

    # === Task Type Analysis ===
    type_stats = {}
    if rows:
        for r in rows:
            tt = r.get("task_type", "unknown")
            is_solved = r.get("selected_exact", 0) # Use selected exact (autonomous) or Vote? User wants "fails vs succeeds". Best is "Any pass exact" (oracle) which is r["correct"].
            # Let's use Oracle Correct (matches 'solved' metric in summary)
            is_solved = r.get("correct", 0)
            
            if tt not in type_stats:
                type_stats[tt] = {"count": 0, "solved": 0, "dim_correct": 0, "total_dim": 0}
            
            type_stats[tt]["count"] += 1
            type_stats[tt]["solved"] += is_solved
            type_stats[tt]["total_dim"] += 1
            if r.get("pass0_dim_correct", 0):
                type_stats[tt]["dim_correct"] += 1
    
    type_summary = {}
    for tt, stats in type_stats.items():
        type_summary[tt] = {
            "count": stats["count"],
            "accuracy": float(stats["solved"] / max(stats["count"], 1)),
            "dim_accuracy": float(stats["dim_correct"] / max(stats["total_dim"], 1))
        }
    
    # Print per-type summary for benchmark mode
    if args.benchmark_mode and type_summary:
        print("\n" + "=" * 80)
        print("PER-TASK-TYPE BENCHMARK RESULTS")
        print("=" * 80)
        for tt, stats in sorted(type_summary.items()):
            print(f"[{tt.upper():12}] Count: {stats['count']:3d} | Solved: {int(stats['accuracy'] * stats['count']):3d} | Accuracy: {stats['accuracy']*100:5.1f}% | DimAcc: {stats['dim_accuracy']*100:5.1f}%")
        print("-" * 80)
        total_count = sum(s["count"] for s in type_summary.values())
        total_solved = sum(int(s["accuracy"] * s["count"]) for s in type_summary.values())
        print(f"[{'TOTAL':12}] Count: {total_count:3d} | Solved: {total_solved:3d} | Accuracy: {100*total_solved/max(total_count,1):5.1f}%")
        print("=" * 80 + "\n")

    selected_solved = sum(r.get("selected_exact", 0) for r in rows)
    vote_solved = sum(r.get("vote_exact", 0) for r in rows)
    hybrid_solved = sum(r.get("hybrid_exact", 0) for r in rows)
    
    summary = {
        "tasks": args.arc_tasks,
        "total_pairs": total,
        "solved": solved,
        "accuracy": float(solved / max(total, 1)),
        "selected_solved": selected_solved,
        "selected_accuracy": float(selected_solved / max(total, 1)),
        "vote_accuracy": float(vote_solved / max(total, 1)),
        "hybrid_accuracy": float(hybrid_solved / max(total, 1)),
        "output_csv": args.output_csv,
        "pass_summary": pass_summary,
        "correlations": correlations,
        "per_pass_correlations": per_pass_correlations,
        "type_summary": type_summary,
    }
    
    # Run per-type analysis in benchmark mode
    if args.benchmark_mode and all_summaries:
        task_types = sorted(set(s.get("task_type", "unknown") for s in all_summaries))
        for tt in task_types:
            _print_token_correlation_analysis(all_summaries, task_type=tt, title_suffix=tt.upper())
            _print_pass_stability_analysis(all_summaries, task_type=tt, title_suffix=tt.upper())

    # === NEW: Save Token Level Metrics for Statistical Modeling ===
    if all_summaries:
        token_dump = []
        for summary in all_summaries:
            task_type = summary.get("task_type", "unknown")
            for p_info in summary.get("pass_infos", []):
                pass_idx = p_info.get("pass", 0)
                metrics = p_info.get("metrics", {})
                t_metrics = metrics.get("token_metrics", {})
                
                # We need to pivot this: from {metric: [(val, corr)...]} to rows
                # Assuming all lists are same length
                if "z2" in t_metrics:
                    length = len(t_metrics["z2"])
                    for i in range(length):
                        row = {
                            "task_type": task_type,
                            "pass": pass_idx,
                            "correct": t_metrics["z2"][i][1],
                            "z2": t_metrics["z2"][i][0],
                        }
                        if "K" in t_metrics and len(t_metrics["K"]) > i:
                            row["K"] = t_metrics["K"][i][0]
                        if "c" in t_metrics and len(t_metrics["c"]) > i:
                            row["c"] = t_metrics["c"][i][0]
                        if "z2_rank" in t_metrics and len(t_metrics["z2_rank"]) > i:
                             row["z2_rank"] = t_metrics["z2_rank"][i][0]
                        if "delta_surprise" in t_metrics and len(t_metrics["delta_surprise"]) > i:
                             row["delta_surprise"] = t_metrics["delta_surprise"][i][0]
                        
                        token_dump.append(row)
        
        import json
        token_metrics_path = paths.METRICS_DIR / "token_metrics.jsonl"
        os.makedirs(token_metrics_path.parent, exist_ok=True)
        with open(token_metrics_path, "w") as f:
            for row in token_dump:
                f.write(json.dumps(row) + "\n")
        print(f"Saved {len(token_dump)} token metrics to {token_metrics_path}")

    # Run Combined Token Correlation Analysis
    _print_token_correlation_analysis(all_summaries, title_suffix="COMBINED")
    
    # Run Combined Pass Stability Analysis
    _print_pass_stability_analysis(all_summaries, title_suffix="COMBINED")
    
    def np_encoder(obj):
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    print(json.dumps(summary, indent=2, default=np_encoder))

    # Export Debug Sequences if present
    if args.debug_task is not None:
        debug_data = []
        for task_res in all_summaries:
            for pass_info in task_res.get("pass_infos", []):
                if "metrics" in pass_info and "debug_sequence" in pass_info["metrics"]:
                    debug_data.append({
                        "task_idx": task_res["task_idx"],
                        "pass_idx": pass_info.get("pass_idx", 0), # Pass info might be list? No dict.
                        "sequence": pass_info["metrics"]["debug_sequence"]
                    })
        
        debug_metrics_path = paths.METRICS_DIR / "debug_metrics.json"
        os.makedirs(debug_metrics_path.parent, exist_ok=True)
        with open(debug_metrics_path, "w") as f:
            json.dump(debug_data, f, indent=2, default=np_encoder)
        print(f"Saved debug metrics to {debug_metrics_path}")


if __name__ == "__main__":
    main()
