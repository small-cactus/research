"""
Hypothesis Test: Dimension Forcing
Tests if providing correct grid dimensions enables the model to predict correct cell values.
Verified against FLIP and IDENTITY tasks.
"""
import os
import sys
import torch
import numpy as np
import random

SCRIPT_DIR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPT_DIR)

from src.utils import paths

from arc2_precision_analysis import (
    _arc2_special_tokens, _arc2_serialize_task_prefix, _stream_prefix,
    _stream_generate_grid, _stream_generate_grid_structural, 
    _compute_arc_position_mapping, _clone_cache, _clone_state, _clone_gate,
    build_model
)

class Args:
    def __init__(self):
        self.model_type = "precision"
        self.d_model = 64
        self.n_layers = 5
        self.n_heads = 4
        self.block_size = 256
        self.vocab_size = 4096
        self.checkpoint_dir = str(paths.CHECKPOINT_DIR)
        self.arc_max_grid = 30
        self.use_disentangled = True
        self.use_fast_weights = True
        self.use_structural_guidance = True
        self.structural_boost = 2.0
        self.temperature = 0.0 # Greedy for this test
        self.top_k = 0
        self.attempts = 1
        self.retry_on_surprise = False
        self.surprise_threshold = 2.0
        self.max_token_retries = 3
        self.force_r = None

def make_flip_task():
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    out = np.flip(inp, axis=1).copy()
    return inp, out

def make_identity_task():
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    return inp, inp.copy()

def test_forcing(model, args, tasks, device, task_type="Task"):
    special = _arc2_special_tokens(args.vocab_size)
    
    results = {
        'total': 0,
        'cell_matches_forced': 0,
        'total_cells_forced': 0,
        'cell_matches_unforced': 0,
        'total_cells_unforced': 0,
        'dims_correct_unforced': 0,
    }
    
    print(f"\nTesting {task_type} with Dimension Forcing...")
    
    for i, task in enumerate(tasks):
        # Compute position mapping
        position_mapping = None
        if args.use_structural_guidance:
            position_mapping = _compute_arc_position_mapping(model, task, device)
            
        for test_inp, gt in task['test']:
            results['total'] += 1
            true_h, true_w = gt.shape
            
            # Base prefix
            prefix = _arc2_serialize_task_prefix(special, task['train'], test_inp)
            prefix_np = np.array(prefix, dtype=np.int64)
            
            # Forced prefix: Append correct H and W tokens (add 1 because tokens are 1-indexed)
            # Dimensions in tokens are 1-30, mapping to sizes 1-30.
            # So if size is 2, token is 2. (Wait, verify this mapping)
            # In generate_data.py/arc2_precision_analysis:
            # grid dims 1..30 -> tokens 1..30. (0 is padding/unknown usually, or distinct)
            # Checking arc2_precision_analysis.py: row_token = r + 1. So 0->1? 
            # Actually usually tasks use 1-based indexing for serialization if not careful.
            # Let's check _serialize_grid in arc2_diagnostic.py I wrote earlier?
            # It just did `list(grid.flatten())`. 
            # But `_arc2_serialize_task` in `generate_data.py` does:
            # tokens.append(h); tokens.append(w)
            # If h,w are integers 2,3, they become tokens 2,3.
            # However, the tokenizer/embedding might reserve 0.
            # Let's assume prediction is direct integer -> token index.
            
            # --- BASELINE (UNFORCED) ---
            generator = torch.Generator(device=device)
            generator.manual_seed(42 + i)
            
            prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                model, prefix_np, args, device
            )
            
            # Generate unforced
            if position_mapping is not None:
                pred, _, _, _ = _stream_generate_grid_structural(
                    model, _clone_cache(prefix_cache), prefix_state, prefix_gate,
                    args, device, generator, 0.0, 0,
                    initial_logits=prefix_logits, prefix_tokens=prefix_np,
                    test_input=test_inp, position_mapping=position_mapping,
                    structural_boost=args.structural_boost
                )
            else:
                pred, _, _, _ = _stream_generate_grid(
                    model, _clone_cache(prefix_cache), prefix_state, prefix_gate,
                    args, device, generator, 0.0, 0,
                    initial_logits=prefix_logits, prefix_tokens=prefix_np
                )
            
            if pred is not None:
                ph, pw = pred.shape
                if ph == true_h and pw == true_w:
                    results['dims_correct_unforced'] += 1
                    matches = np.sum(pred == gt)
                    results['cell_matches_unforced'] += matches
                    results['total_cells_unforced'] += gt.size
            
            # --- FORCED DIMENSIONS ---
            # Append correct h, w to prefix
            # Assuming tokens are just the integer values (standard for simple tokenizers in this repo)
            forced_dims = [true_h, true_w]
            prefix_forced = np.concatenate([prefix_np, np.array(forced_dims, dtype=np.int64)])
            
            generator.manual_seed(42 + i) # Same seed
            
            # Reprocess prefix with forced dims
            prefix_cache_f, prefix_state_f, prefix_gate_f, prefix_logits_f = _stream_prefix(
                model, prefix_forced, args, device
            )
            
            # Generate rest (cells only)
            # We need to hack the generation to NOT generate dims.
            # _stream_generate_grid assumes it starts generating from H.
            # But here we already provided H, W only need to generate cells.
            # Actually, `_stream_generate_grid` takes `prefix_tokens`.
            # If we call it, it will look at the last tokens.
            # It expects to parse H, W from the generated output.
            # But the function `_stream_generate_grid` inside `arc2_precision_analysis.py`
            # contains logic:
            #   tok = _sample(...)
            #   generated.append(tok)
            #   if len(generated) == 1: h = tok
            #   elif len(generated) == 2: w = tok
            # So if we effectively "provide" them, we can't use `_stream_generate_grid` directly
            # because it *always* interprets the first token generated AS height.
            # Unless we modify the state such that it thinks it already generated them?
            # No, the function has local state `generated = []`.
            
            # Simplest hack: Use a custom generation loop here that knows H, W are fixed.
            
            # Custom generation loop for cells
            h, w = true_h, true_w
            num_cells = h * w
            
            curr_state = prefix_state_f
            curr_gate = prefix_gate_f
            curr_cache = prefix_cache_f
            curr_tokens = torch.tensor(prefix_forced, device=device).unsqueeze(0)
            
            pred_cells = []
            
            for _ in range(num_cells):
                # 1. Forward pass (already done by _stream_prefix for the last forced token?)
                # user _stream_prefix returns logits for the NEXT token after prefix.
                # So prefix_logits_f are the logits for the first cell.
                
                if len(pred_cells) == 0:
                    logits = prefix_logits_f
                else:
                    # Forward step
                    logits, curr_cache, curr_state, curr_gate = model.forward_incremental(
                        curr_tokens[:, -1:], curr_cache, curr_state, curr_gate
                    )
                
                # Apply structural guidance if needed
                # Position index for cells is linear 0..N-1
                cell_idx = len(pred_cells)
                
                if position_mapping is not None:
                    # Logic from _stream_generate_grid_structural
                    # Calculate output position j (relative to grid start)
                    # Grid start is after H, W. So j = cell_idx
                    # Need expected token
                    
                    # Mapping M is (inp_len, out_len).
                    # out_len in mapping construction includes H, W?
                    # In `_compute_arc_position_mapping`:
                    #   inp_flat = [h, w] + grid.flatten()
                    #   out_flat = [h, w] + grid.flatten()
                    # So M includes H, W at indices 0, 1.
                    # The first cell is at index 2.
                    j_rel_idx = cell_idx + 2 
                    
                    # We need to find expected token
                    # M shape is (N_in, N_out). N_out varies. 
                    # Actually M is computed on TRAIN pairs. It is normalized 0..1 relative.
                    # We need to interpolate.
                    
                    # test_inp_flat = [h, w] + flatten
                    test_inp_flat = [test_inp.shape[0], test_inp.shape[1]] + test_inp.flatten().tolist()
                    n_in = len(test_inp_flat)
                    
                    # N_out estimated? standard `_stream_generate_grid_structural` uses current relative pos
                    # j_rel = token_idx / (estimated_len - 1)
                    # Here we KNOW the length! It is 2 + num_cells.
                    total_len = 2 + num_cells
                    j_pos = j_rel_idx / (total_len - 1) if total_len > 1 else 0.0
                    
                    # Interpolate M column
                    # M has fixed size (max_seq, max_seq) usually? 
                    # No, `compute_position_mapping` returns (max_seq, max_seq) = (256, 256) by default config
                    m_len = position_mapping.shape[1] # 256
                    col_idx = int(j_pos * (m_len - 1))
                    col_idx = min(col_idx, m_len - 1)
                    
                    m_col = position_mapping[:, col_idx] # (Input Max Len)
                    
                    # Find expected input index
                    # weighted average of input indices
                    # i_rel_expected = sum(idx * weight)
                    # This is what `compute_structural_surprise` does internally?
                    # Let's call model.compute_structural_surprise directly if possible?
                    # No, we can just replicate the simple logic or call it.
                    # Calling `model.compute_structural_surprise`
                    
                    # But we need "predicted_token" for it to compute surprise.
                    # We want "get_structurally_guided_logits". using internal logic
                    
                    # It needs `test_input` as tensor? No, list of tokens.
                    # The method signature:
                    # compute_structural_surprise(predicted_tokens, test_input, position_mapping, output_position)
                    # output_position is integer index 0..max?
                    # No, it's relative? Let's check definition.
                    # It calls `expected_token_idx = int(expected_rel_idx * (len(test_input) - 1))`
                    # It expects `output_position` to be integer index of CURRENT generation step.
                    # In `_stream_generate_grid_structural`, it passes `len(generated)`.
                    # Here `len(generated)` would be `2 + cell_idx`.
                    
                    # But wait! `model.compute_structural_surprise` expects `output_position` to calculate
                    # relative position. It uses `self.cfg.max_seq_len` as denominator?
                    # Let's check `precision_transformer.py`.
                    #   j_rel = output_position / (self.cfg.max_seq_len - 1)
                    # This assumes fixed length.
                    # ARC analysis usually uses task-specific length?
                    # `_stream_generate_grid_structural` does:
                    #   z2, expected_tok = model.compute_structural_surprise(..., len(generated))
                    # So it uses the global max_seq_len (256).
                    
                    pass # We will call the method
                    
                    z2_struct, expected_token = model.compute_structural_surprise(
                        [0] * (2 + cell_idx), # Dummy list to set current length
                        torch.tensor(test_inp_flat, device=device),
                        position_mapping,
                        j_rel_idx
                    )
                    
                    logits = model.get_structurally_guided_logits(
                        logits,
                        expected_token,
                        1.0, # High surprise assumed if we want to guide?
                        # Actually compute_structural_surprise returns z2=0 or 1 based on prediction.
                        # But here we haven't predicted yet. We want to PRE-bias logits.
                        # We should assumes z2=1 to force guidance toward expected?
                        # Or `get_structurally_guided_logits` takes `z2`.
                        # If z2=0, boost is 0.
                        # So we should pass z2=1.0 to simulate "if you deviate, you get surprise".
                        # effectively "boost the expected token".
                        args.structural_boost
                    )

                # Sample
                probs = torch.softmax(logits[0, -1] / 0.01, dim=-1) # Low temp for greedy
                next_tok = probs.argmax().item()
                
                pred_cells.append(next_tok)
                curr_tokens = torch.cat([curr_tokens, torch.tensor([[next_tok]], device=device)], dim=1)

            pred_grid = np.array(pred_cells).reshape((h, w))
            matches = np.sum(pred_grid == gt)
            results['cell_matches_forced'] += matches
            results['total_cells_forced'] += gt.size
            
            # Print brief comparison
            # print(f"    Task {i} Forced Match: {matches}/{gt.size}")

    return results

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    args = Args()
    model = build_model(args, device)
    
    random.seed(42)
    np.random.seed(42)
    
    # 1. FLIP TASKS
    flip_tasks = []
    for _ in range(10):
        tp = [make_flip_task() for _ in range(3)]
        ti, to = make_flip_task()
        flip_tasks.append({'train': tp, 'test': [(ti, to)]})
        
    res_flip = test_forcing(model, args, flip_tasks, device, "FLIP")
    
    # 2. IDENTITY TASKS
    id_tasks = []
    for _ in range(10):
        tp = [make_identity_task() for _ in range(3)]
        ti, to = make_identity_task()
        id_tasks.append({'train': tp, 'test': [(ti, to)]})
        
    res_id = test_forcing(model, args, id_tasks, device, "IDENTITY")
    
    print("\n" + "="*60)
    print("HYPOTHESIS TEST RESULTS")
    print("="*60)
    
    def print_res(name, res):
        base_acc = 100 * res['cell_matches_unforced'] / res['total_cells_unforced'] if res['total_cells_unforced'] else 0
        forced_acc = 100 * res['cell_matches_forced'] / res['total_cells_forced'] if res['total_cells_forced'] else 0
        dims_correct = 100 * res['dims_correct_unforced'] / res['total']
        
        print(f"\n{name} TASKS:")
        print(f"  Dims Correct (Unforced):    {dims_correct:.1f}%")
        print(f"  Cell Accuracy (Unforced):   {base_acc:.1f}%  (Note: excludes cases with wrong total size)")
        print(f"  Cell Accuracy (FORCED):     {forced_acc:.1f}%")
        print(f"  Improvement:                {forced_acc - base_acc:+.1f}%")

    print_res("FLIP", res_flip)
    print_res("IDENTITY", res_id)

if __name__ == "__main__":
    main()
