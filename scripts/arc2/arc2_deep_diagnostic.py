"""
Deep ARC2 Diagnostic - Uses the same generation pipeline as arc2_precision_analysis.py
Analyzes:
1. Grid dimension accuracy (height/width separately)
2. Cell-by-cell token accuracy  
3. Pattern of errors (start, middle, end of grid)
4. What tokens the model prefers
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

# Import from the analysis script to ensure same generation
# Import from the analysis script
from arc2_precision_analysis import (
    _arc2_special_tokens, _arc2_serialize_task_prefix, _stream_prefix,
    _stream_generate_grid, _stream_generate_grid_structural, 
    _compute_arc_position_mapping, _clone_cache, _clone_state, _clone_gate,
    build_model, _sample_next_token_masked, DimensionPredictor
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
        self.temperature = 1.0  # For attempts > 1
        self.top_k = 10
        self.attempts = 2
        self.num_passes = 10
        self.retry_on_surprise = False
        self.surprise_threshold = 2.0
        self.max_token_retries = 3

def make_flip_task():
    """Create simple horizontal flip task."""
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    out = np.flip(inp, axis=1).copy()
    return inp, out

def make_identity_task():
    """Create identity (copy) task."""
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    return inp, inp.copy()

def analyze_predictions(model, args, tasks, device):
    special = _arc2_special_tokens(args.vocab_size)
    
    results = {
        'height_correct': 0,
        'width_correct': 0,
        'dims_both_correct': 0,
        'cell_accuracy': [],
        'total': 0,
        'predictions': [],
        'dimension_errors': [],
    }
    
    # Initialize predictor
    dim_predictor = DimensionPredictor()
    
    for task_idx, task in enumerate(tasks):
        # Compute position mapping for structural guidance
        position_mapping = None
        forced_dims = None
        if getattr(args, 'use_structural_guidance', False):
            position_mapping = _compute_arc_position_mapping(model, task, device)
            forced_dims = dim_predictor.predict(task['train'], task['test'][0][0])
        
        for test_inp, gt in task['test']:
            results['total'] += 1
            
            prefix = _arc2_serialize_task_prefix(special, task['train'], test_inp)
            prefix_np = np.array(prefix, dtype=np.int64)
            
            # Use the same generation pipeline
            generator = torch.Generator(device=device)
            generator.manual_seed(42 + task_idx)
            
            prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                model, prefix_np, args, device
            )
            
            # Use structural guidance if available
            if position_mapping is not None:
                pred, _, _, _ = _stream_generate_grid_structural(
                    model,
                    _clone_cache(prefix_cache),
                    prefix_state,
                    prefix_gate,
                    args,
                    device,
                    generator,
                    0.0,  # temperature for first attempt
                    0,    # top_k for first attempt
                    initial_logits=prefix_logits,
                    prefix_tokens=prefix_np,
                    test_input=test_inp,
                    position_mapping=position_mapping,
                    structural_boost=args.structural_boost,
                    forced_dimensions=forced_dims,
                )
            else:
                pred, _, _, _ = _stream_generate_grid(
                    model,
                    _clone_cache(prefix_cache),
                    prefix_state,
                    prefix_gate,
                    args,
                    device,
                    generator,
                    0.0,  # temperature
                    0,    # top_k
                    initial_logits=prefix_logits,
                    prefix_tokens=prefix_np,
                )
            
            if pred is None:
                print(f"Task {task_idx+1}: Generation failed")
                continue
            
            pred_h, pred_w = pred.shape
            true_h, true_w = gt.shape
            
            h_correct = pred_h == true_h
            w_correct = pred_w == true_w
            
            results['height_correct'] += int(h_correct)
            results['width_correct'] += int(w_correct)
            results['dims_both_correct'] += int(h_correct and w_correct)
            
            if not (h_correct and w_correct):
                results['dimension_errors'].append({
                    'task': task_idx + 1,
                    'pred': (pred_h, pred_w),
                    'true': (true_h, true_w),
                })
            
            # Cell accuracy analysis (only if dims match)
            if h_correct and w_correct:
                pred_flat = pred.flatten()
                gt_flat = gt.flatten()
                cell_matches = sum(1 for a, b in zip(pred_flat, gt_flat) if a == b)
                cell_acc = cell_matches / len(gt_flat)
                results['cell_accuracy'].append(cell_acc)
                
                # Per-position analysis
                position_correct = [int(a == b) for a, b in zip(pred_flat, gt_flat)]
                results['predictions'].append({
                    'task': task_idx + 1,
                    'input': test_inp.tolist(),
                    'target': gt.tolist(),
                    'pred': pred.tolist(),
                    'cell_acc': cell_acc,
                    'position_correct': position_correct,
                })
            else:
                results['predictions'].append({
                    'task': task_idx + 1,
                    'input': test_inp.tolist(),
                    'target': gt.tolist(),
                    'target_dims': (true_h, true_w),
                    'pred': pred.tolist() if pred is not None else None,
                    'pred_dims': (pred_h, pred_w),
                    'dim_mismatch': True,
                })
    
    return results

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    args = Args()
    model = build_model(args, device)
    
    random.seed(42)
    np.random.seed(42)
    
    # Test 1: Simple FLIP tasks
    print("\n" + "="*60)
    print("TEST 1: HORIZONTAL FLIP TASKS")
    print("="*60)
    
    flip_tasks = []
    for _ in range(10):
        train_pairs = [make_flip_task() for _ in range(3)]
        test_inp, test_out = make_flip_task()
        flip_tasks.append({
            'train': train_pairs,
            'test': [(test_inp, test_out)]
        })
    
    flip_results = analyze_predictions(model, args, flip_tasks, device)
    
    print(f"\nDimension Accuracy:")
    print(f"  Height: {flip_results['height_correct']}/{flip_results['total']} = {100*flip_results['height_correct']/flip_results['total']:.1f}%")
    print(f"  Width:  {flip_results['width_correct']}/{flip_results['total']} = {100*flip_results['width_correct']/flip_results['total']:.1f}%")
    print(f"  Both:   {flip_results['dims_both_correct']}/{flip_results['total']} = {100*flip_results['dims_both_correct']/flip_results['total']:.1f}%")
    
    if flip_results['cell_accuracy']:
        avg_cell = np.mean(flip_results['cell_accuracy'])
        print(f"\nCell Accuracy (when dims match): {100*avg_cell:.1f}%")
    
    print("\nDimension Errors:")
    for err in flip_results['dimension_errors'][:5]:
        print(f"  Task {err['task']}: Pred {err['pred']} vs True {err['true']}")
    
    print("\nDetailed Predictions (dims matched):")
    for pred in flip_results['predictions'][:3]:
        if not pred.get('dim_mismatch'):
            print(f"\n  Task {pred['task']} (cell_acc={100*pred['cell_acc']:.1f}%):")
            print(f"    Input:  {pred['input']}")
            print(f"    Target: {pred['target']}")
            print(f"    Pred:   {pred['pred']}")
    
    # Test 2: Simple IDENTITY tasks (should be easiest)
    print("\n" + "="*60)
    print("TEST 2: IDENTITY (COPY) TASKS")
    print("="*60)
    
    identity_tasks = []
    for _ in range(10):
        train_pairs = [make_identity_task() for _ in range(3)]
        test_inp, test_out = make_identity_task()
        identity_tasks.append({
            'train': train_pairs,
            'test': [(test_inp, test_out)]
        })
    
    identity_results = analyze_predictions(model, args, identity_tasks, device)
    
    print(f"\nDimension Accuracy:")
    print(f"  Height: {identity_results['height_correct']}/{identity_results['total']} = {100*identity_results['height_correct']/identity_results['total']:.1f}%")
    print(f"  Width:  {identity_results['width_correct']}/{identity_results['total']} = {100*identity_results['width_correct']/identity_results['total']:.1f}%")
    print(f"  Both:   {identity_results['dims_both_correct']}/{identity_results['total']} = {100*identity_results['dims_both_correct']/identity_results['total']:.1f}%")
    
    if identity_results['cell_accuracy']:
        avg_cell = np.mean(identity_results['cell_accuracy'])
        print(f"\nCell Accuracy (when dims match): {100*avg_cell:.1f}%")
    
    print("\nDetailed Predictions (dims matched):")
    for pred in identity_results['predictions'][:3]:
        if not pred.get('dim_mismatch'):
            print(f"\n  Task {pred['task']} (cell_acc={100*pred['cell_acc']:.1f}%):")
            print(f"    Input:  {pred['input']}")
            print(f"    Target: {pred['target']}")
            print(f"    Pred:   {pred['pred']}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    flip_both = flip_results['dims_both_correct'] / flip_results['total']
    id_both = identity_results['dims_both_correct'] / identity_results['total']
    
    print(f"FLIP tasks - dims correct: {100*flip_both:.0f}%")
    print(f"IDENTITY tasks - dims correct: {100*id_both:.0f}%")
    
    if flip_results['cell_accuracy']:
        print(f"FLIP tasks - cell acc (when dims match): {100*np.mean(flip_results['cell_accuracy']):.0f}%")
    if identity_results['cell_accuracy']:
        print(f"IDENTITY tasks - cell acc (when dims match): {100*np.mean(identity_results['cell_accuracy']):.0f}%")

if __name__ == "__main__":
    main()
