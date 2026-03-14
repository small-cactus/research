"""
Enhanced ARC2 Diagnostic - Tracks correctness across ALL passes
Key additions:
1. Track "ever correct" (correct in any pass) vs "final correct"
2. Per-pass accuracy tracking
3. Dimension pattern analysis from train examples
4. Test inference-time fixes without retraining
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
    build_model, _sample_next_token_masked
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
        self.force_r = None
        self.use_disentangled = True
        self.use_fast_weights = True
        self.use_structural_guidance = True
        self.structural_boost = 2.0
        self.temperature = 1.0
        self.top_k = 10
        self.attempts = 2
        self.num_passes = 10
        self.retry_on_surprise = False
        self.surprise_threshold = 2.0
        self.max_token_retries = 3

def make_flip_task():
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    out = np.flip(inp, axis=1).copy()
    return inp, out

def make_identity_task():
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    return inp, inp.copy()

def infer_dimension_pattern(train_pairs):
    """Analyze train pairs to infer the dimension transformation pattern."""
    patterns = []
    for inp, out in train_pairs:
        h_in, w_in = inp.shape
        h_out, w_out = out.shape
        patterns.append({
            'h_ratio': h_out / h_in,
            'w_ratio': w_out / w_in,
            'h_diff': h_out - h_in,
            'w_diff': w_out - w_in,
            'same_dims': (h_in == h_out and w_in == w_out),
        })
    
    # Check for consistent patterns
    all_same = all(p['same_dims'] for p in patterns)
    h_ratios = [p['h_ratio'] for p in patterns]
    w_ratios = [p['w_ratio'] for p in patterns]
    
    return {
        'all_same_dims': all_same,
        'h_ratio_consistent': len(set(h_ratios)) == 1,
        'w_ratio_consistent': len(set(w_ratios)) == 1,
        'avg_h_ratio': np.mean(h_ratios),
        'avg_w_ratio': np.mean(w_ratios),
    }

def analyze_multi_pass(model, args, tasks, device, num_passes=10, attempts=2):
    """Analyze predictions across multiple passes, tracking when correct occurs."""
    special = _arc2_special_tokens(args.vocab_size)
    
    results = {
        'tasks': [],
        'ever_exact_count': 0,  # Correct in ANY pass
        'ever_dims_count': 0,   # Correct dims in ANY pass
        'final_exact_count': 0, # Correct in LAST pass
        'final_dims_count': 0,  # Correct dims in LAST pass
        'per_pass_exact': [0] * num_passes,
        'per_pass_dims': [0] * num_passes,
        'total': 0,
    }
    
    for task_idx, task in enumerate(tasks):
        # Analyze dimension pattern from train
        dim_pattern = infer_dimension_pattern(task['train'])
        
        # Compute position mapping
        position_mapping = _compute_arc_position_mapping(model, task, device)
        
        for test_inp, gt in task['test']:
            results['total'] += 1
            true_h, true_w = gt.shape
            
            prefix = _arc2_serialize_task_prefix(special, task['train'], test_inp)
            prefix_np = np.array(prefix, dtype=np.int64)
            
            task_result = {
                'task_idx': task_idx + 1,
                'true_dims': (true_h, true_w),
                'dim_pattern': dim_pattern,
                'passes': [],
                'ever_exact': False,
                'ever_dims_correct': False,
                'first_exact_pass': None,
                'first_dims_pass': None,
            }
            
            # Track state across passes
            prev_state = None
            prev_gate = None
            
            for p in range(num_passes):
                # Setup for this pass
                generator = torch.Generator(device=device)
                generator.manual_seed(42 + task_idx * 1000 + p * 10)
                
                if p == 0:
                    prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                        model, prefix_np, args, device
                    )
                else:
                    # Use state from previous pass (like rumination)
                    gate_in = {'bar': prev_gate['bar'], 'prev_logp': None, 't': 0}
                    prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                        model, prefix_np, args, device, state_in=prev_state, gate_state=gate_in
                    )
                
                best_pred = None
                best_exact = False
                
                for attempt in range(attempts):
                    temp = 0.0 if attempt == 0 else args.temperature
                    top_k = 0 if attempt == 0 else args.top_k
                    
                    if position_mapping is not None:
                        pred, _, state_out, gate_out = _stream_generate_grid_structural(
                            model, _clone_cache(prefix_cache), prefix_state, prefix_gate,
                            args, device, generator, temp, top_k,
                            initial_logits=prefix_logits, prefix_tokens=prefix_np,
                            test_input=test_inp, position_mapping=position_mapping,
                            structural_boost=args.structural_boost,
                        )
                    else:
                        pred, _, state_out, gate_out = _stream_generate_grid(
                            model, _clone_cache(prefix_cache), prefix_state, prefix_gate,
                            args, device, generator, temp, top_k,
                            initial_logits=prefix_logits, prefix_tokens=prefix_np,
                        )
                    
                    if pred is not None:
                        exact = pred.shape == gt.shape and np.array_equal(pred, gt)
                        if exact or best_pred is None:
                            best_pred = pred
                            best_exact = exact
                        if exact:
                            break
                
                prev_state = state_out
                prev_gate = gate_out
                
                if best_pred is None:
                    continue
                
                pred_h, pred_w = best_pred.shape
                dims_correct = (pred_h == true_h and pred_w == true_w)
                
                pass_result = {
                    'pass': p,
                    'pred_dims': (pred_h, pred_w),
                    'dims_correct': dims_correct,
                    'exact': best_exact,
                }
                task_result['passes'].append(pass_result)
                
                # Track per-pass stats
                if dims_correct:
                    results['per_pass_dims'][p] += 1
                if best_exact:
                    results['per_pass_exact'][p] += 1
                
                # Track "ever correct"
                if dims_correct and not task_result['ever_dims_correct']:
                    task_result['ever_dims_correct'] = True
                    task_result['first_dims_pass'] = p
                
                if best_exact and not task_result['ever_exact']:
                    task_result['ever_exact'] = True
                    task_result['first_exact_pass'] = p
                
                # Track final pass
                if p == num_passes - 1:
                    if dims_correct:
                        results['final_dims_count'] += 1
                    if best_exact:
                        results['final_exact_count'] += 1
            
            if task_result['ever_dims_correct']:
                results['ever_dims_count'] += 1
            if task_result['ever_exact']:
                results['ever_exact_count'] += 1
            
            results['tasks'].append(task_result)
    
    return results

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    args = Args()
    model = build_model(args, device)
    
    random.seed(42)
    np.random.seed(42)
    
    # Generate tasks
    print("\n" + "="*70)
    print("MULTI-PASS ANALYSIS (10 passes, 2 attempts each)")
    print("="*70)
    
    # FLIP tasks
    flip_tasks = []
    for _ in range(10):
        train_pairs = [make_flip_task() for _ in range(3)]
        test_inp, test_out = make_flip_task()
        flip_tasks.append({'train': train_pairs, 'test': [(test_inp, test_out)]})
    
    print("\n--- FLIP TASKS ---")
    flip_results = analyze_multi_pass(model, args, flip_tasks, device)
    
    print(f"\nDimension Accuracy:")
    print(f"  Ever correct (any pass):  {flip_results['ever_dims_count']}/{flip_results['total']} = {100*flip_results['ever_dims_count']/flip_results['total']:.0f}%")
    print(f"  Final pass:               {flip_results['final_dims_count']}/{flip_results['total']} = {100*flip_results['final_dims_count']/flip_results['total']:.0f}%")
    
    print(f"\nExact Match:")
    print(f"  Ever correct (any pass):  {flip_results['ever_exact_count']}/{flip_results['total']} = {100*flip_results['ever_exact_count']/flip_results['total']:.0f}%")
    print(f"  Final pass:               {flip_results['final_exact_count']}/{flip_results['total']} = {100*flip_results['final_exact_count']/flip_results['total']:.0f}%")
    
    print(f"\nPer-pass exact match: {[f'{x}' for x in flip_results['per_pass_exact']]}")
    print(f"Per-pass dims correct: {[f'{x}' for x in flip_results['per_pass_dims']]}")
    
    # Show tasks that were ever correct
    ever_correct = [t for t in flip_results['tasks'] if t['ever_exact']]
    if ever_correct:
        print(f"\nTasks correct at some point: {len(ever_correct)}")
        for t in ever_correct[:3]:
            print(f"  Task {t['task_idx']}: first exact at pass {t['first_exact_pass']}")
    
    # Analyze WHY dimensions are wrong
    print("\n--- DIMENSION PATTERN ANALYSIS ---")
    for t in flip_results['tasks'][:5]:
        pattern = t['dim_pattern']
        print(f"Task {t['task_idx']}: Train all_same_dims={pattern['all_same_dims']}, True={t['true_dims']}")
        for p in t['passes'][:3]:
            print(f"  Pass {p['pass']}: Pred={p['pred_dims']} Dims={p['dims_correct']}")
    
    # IDENTITY tasks
    identity_tasks = []
    for _ in range(10):
        train_pairs = [make_identity_task() for _ in range(3)]
        test_inp, test_out = make_identity_task()
        identity_tasks.append({'train': train_pairs, 'test': [(test_inp, test_out)]})
    
    print("\n--- IDENTITY TASKS ---")
    id_results = analyze_multi_pass(model, args, identity_tasks, device)
    
    print(f"\nDimension Accuracy:")
    print(f"  Ever correct (any pass):  {id_results['ever_dims_count']}/{id_results['total']} = {100*id_results['ever_dims_count']/id_results['total']:.0f}%")
    print(f"  Final pass:               {id_results['final_dims_count']}/{id_results['total']} = {100*id_results['final_dims_count']/id_results['total']:.0f}%")
    
    print(f"\nExact Match:")
    print(f"  Ever correct (any pass):  {id_results['ever_exact_count']}/{id_results['total']} = {100*id_results['ever_exact_count']/id_results['total']:.0f}%")
    print(f"  Final pass:               {id_results['final_exact_count']}/{id_results['total']} = {100*id_results['final_exact_count']/id_results['total']:.0f}%")
    
    print(f"\nPer-pass exact: {[f'{x}' for x in id_results['per_pass_exact']]}")
    print(f"Per-pass dims:  {[f'{x}' for x in id_results['per_pass_dims']]}")
    
    # Test hypothesis: What if we FORCE correct dimensions?
    print("\n" + "="*70)
    print("HYPOTHESIS TEST: Force correct dimensions at inference time")
    print("="*70)
    print("(If dims were correct, how much would cell accuracy improve?)")
    
    # Count how many cells are correct when dims match
    dims_match_cell_acc = []
    for t in flip_results['tasks'] + id_results['tasks']:
        for p in t['passes']:
            if p['dims_correct']:
                # Would need actual predictions here - for now estimate from earlier tests
                pass
    
    print("\nThis would require modifying generation to allow forcing dims - skipping for now")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\n{'Task Type':<15} {'Ever Exact':<15} {'Final Exact':<15} {'Ever Dims':<15} {'Final Dims':<15}")
    print("-"*70)
    print(f"{'FLIP':<15} {flip_results['ever_exact_count']}/{flip_results['total']:<15} {flip_results['final_exact_count']}/{flip_results['total']:<15} {flip_results['ever_dims_count']}/{flip_results['total']:<15} {flip_results['final_dims_count']}/{flip_results['total']:<15}")
    print(f"{'IDENTITY':<15} {id_results['ever_exact_count']}/{id_results['total']:<15} {id_results['final_exact_count']}/{id_results['total']:<15} {id_results['ever_dims_count']}/{id_results['total']:<15} {id_results['final_dims_count']}/{id_results['total']:<15}")

if __name__ == "__main__":
    main()
