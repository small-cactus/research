"""
Diagnostic script to analyze ARC2 failure modes
"""
import os
import sys
import torch
import numpy as np
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.precision_transformer import PPTransformerLM, PPConfig
from src.data.generate_data import ARC2_MAX_GRID
from src.utils import paths
from src.utils.checkpoints import normalize_state_dict

def _arc2_special_tokens(vocab_size):
    return {
        'task': vocab_size - 6,
        'inp': vocab_size - 5,
        'out': vocab_size - 4,
        'tst': vocab_size - 3,
        'ans': vocab_size - 2,
        'end': vocab_size - 1,
    }

def _serialize_grid(grid):
    h, w = grid.shape
    return [h, w] + list(grid.flatten())

def _serialize_task_prefix(special, train_pairs, test_input):
    tokens = [special['task']]
    for inp, out in train_pairs:
        tokens.append(special['inp'])
        tokens.extend(_serialize_grid(inp))
        tokens.append(special['out'])
        tokens.extend(_serialize_grid(out))
    tokens.append(special['tst'])
    tokens.extend(_serialize_grid(test_input))
    tokens.append(special['ans'])
    return tokens

def make_simple_task():
    """Create a simple FLIP task for testing."""
    h, w = random.randint(2, 4), random.randint(2, 4)
    inp = np.random.randint(0, 10, (h, w))
    out = np.flip(inp, axis=1).copy()  # Horizontal flip
    return inp, out

def main():
    device = 'cuda'
    cfg = PPConfig(
        vocab_size=4096, max_seq_len=256, 
        d_model=64, n_layers=5, n_heads=4, dropout=0.0, 
        use_disentangled=True, use_fast_weights=True
    )
    model = PPTransformerLM(cfg)
    state = normalize_state_dict(torch.load(os.path.join(paths.CHECKPOINT_DIR, 'precision_best.pt'), map_location=device))
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    
    random.seed(42)
    np.random.seed(42)
    special = _arc2_special_tokens(4096)
    
    # Generate simple FLIP tasks
    tasks = []
    for _ in range(10):
        train_pairs = [make_simple_task() for _ in range(3)]
        test_inp, test_out = make_simple_task()
        tasks.append({
            'train': train_pairs,
            'test': [(test_inp, test_out)]
        })
    
    print('=== Grid Dimension Analysis ===\n')
    
    correct_h = 0
    correct_w = 0
    correct_both = 0
    total = 0
    
    for i, task in enumerate(tasks):
        for pair_idx, (test_inp, gt) in enumerate(task['test']):
            prefix = _serialize_task_prefix(special, task['train'], test_inp)
            prefix_tensor = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
            
            with torch.no_grad():
                logits, _ = model(prefix_tensor)
            
            # Get prediction for height (first token after prefix)
            h_logits = logits[0, -1, 1:31]  # Grid dims are 1-30 (token 1-30)
            pred_h = h_logits.argmax().item() + 1
            true_h = gt.shape[0]
            
            # Check width prediction too
            next_tok = torch.tensor([[pred_h]], device=device)
            prefix_with_h = torch.cat([prefix_tensor, next_tok], dim=1)
            
            with torch.no_grad():
                logits2, _ = model(prefix_with_h)
            
            w_logits = logits2[0, -1, 1:31]
            pred_w = w_logits.argmax().item() + 1
            true_w = gt.shape[1]
            
            h_correct = pred_h == true_h
            w_correct = pred_w == true_w
            
            correct_h += int(h_correct)
            correct_w += int(w_correct)
            correct_both += int(h_correct and w_correct)
            total += 1
            
            print(f"Task {i+1}: Pred ({pred_h}x{pred_w}) vs Truth ({true_h}x{true_w}) [H:{h_correct}, W:{w_correct}]")
            
            # Also show what the top-3 predictions were
            h_probs = torch.softmax(h_logits, dim=0)
            top3_h = torch.topk(h_probs, 3)
            top3_str = ", ".join([f"{int(idx)+1}:{float(p):.2f}" for idx, p in zip(top3_h.indices, top3_h.values)])
            print(f"  H top3: [{top3_str}]")

    print(f"\n=== Dimension Prediction Accuracy ===")
    print(f"Height correct: {correct_h}/{total} = {100*correct_h/total:.1f}%")
    print(f"Width correct:  {correct_w}/{total} = {100*correct_w/total:.1f}%")
    print(f"Both correct:   {correct_both}/{total} = {100*correct_both/total:.1f}%")
    
    # Additional analysis: what tokens does the model predict most often?
    print("\n=== Token Content Analysis ===")
    
    # For a few tasks, generate the full output and compare cell by cell
    for i, task in enumerate(tasks[:3]):
        test_inp, gt = task['test'][0]
        prefix = _serialize_task_prefix(special, task['train'], test_inp)
        prefix_tensor = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
        
        # Generate full sequence
        generated = []
        current = prefix_tensor
        
        with torch.no_grad():
            for step in range(2 + gt.size):  # h + w + cells
                logits, _ = model(current)
                
                if step < 2:  # Height or width
                    next_logits = logits[0, -1, 1:31]
                else:  # Cell value (0-9)
                    next_logits = logits[0, -1, :10]
                
                next_tok = next_logits.argmax().item()
                if step < 2:
                    next_tok += 1  # Dims are 1-indexed
                generated.append(next_tok)
                current = torch.cat([current, torch.tensor([[next_tok]], device=device)], dim=1)
        
        pred_h, pred_w = generated[0], generated[1]
        pred_cells = generated[2:]
        
        print(f"\nTask {i+1}:")
        print(f"  Input:  {test_inp.tolist()}")
        print(f"  Target: {gt.tolist()} ({gt.shape[0]}x{gt.shape[1]})")
        print(f"  Pred dims: {pred_h}x{pred_w}")
        print(f"  Pred cells: {pred_cells[:min(9, len(pred_cells))]}")
        
        # Cell by cell accuracy (if dims match)
        if pred_h == gt.shape[0] and pred_w == gt.shape[1]:
            gt_flat = gt.flatten().tolist()
            matches = sum(1 for a, b in zip(pred_cells, gt_flat) if a == b)
            print(f"  Cell accuracy: {matches}/{len(gt_flat)} = {100*matches/len(gt_flat):.1f}%")

if __name__ == "__main__":
    main()
