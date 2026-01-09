
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import random
from tqdm import tqdm
import argparse

ARC2_MIN_GRID = 2
ARC2_MAX_GRID = 5
ARC2_MAX_TASK_TOKENS = 256
ARC2_TRAIN_PAIRS = (2, 3)

def _arc2_special_tokens(vocab_size):
    names = ["TASK_START", "TASK_END", "TRAIN", "TEST", "PAIR", "INPUT", "OUTPUT"]
    if vocab_size - len(names) < 10:
        raise ValueError("vocab_size too small for arc2 encoding (need >= 17)")
    base = vocab_size - 1
    return {name: base - i for i, name in enumerate(names)}

def _arc2_make_grid(height, width, background=0):
    return np.full((height, width), background, dtype=np.uint16)

def _arc2_place_rect(grid, color, min_size=1, max_size=3):
    h, w = grid.shape
    rect_h = random.randint(min_size, min(max_size, h))
    rect_w = random.randint(min_size, min(max_size, w))
    top = random.randint(0, h - rect_h)
    left = random.randint(0, w - rect_w)
    grid[top:top+rect_h, left:left+rect_w] = color
    return (top, left, rect_h, rect_w)

def _arc2_place_cell(grid, color):
    h, w = grid.shape
    for _ in range(20):
        y = random.randint(0, h - 1)
        x = random.randint(0, w - 1)
        if grid[y, x] == 0:
            grid[y, x] = color
            return True
    grid[y, x] = color
    return True

def _arc2_bbox(grid, background=0):
    ys, xs = np.where(grid != background)
    if len(ys) == 0:
        return None
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

def _arc2_serialize_grid(grid):
    h, w = grid.shape
    return [h, w] + grid.flatten().tolist()

def _arc2_serialize_task(train_pairs, test_pair, tokens):
    seq = [tokens["TASK_START"], tokens["TRAIN"]]
    for inp, out in train_pairs:
        seq.extend([tokens["PAIR"], tokens["INPUT"]])
        seq.extend(_arc2_serialize_grid(inp))
        seq.extend([tokens["OUTPUT"]])
        seq.extend(_arc2_serialize_grid(out))
    seq.extend([tokens["TEST"], tokens["PAIR"], tokens["INPUT"]])
    seq.extend(_arc2_serialize_grid(test_pair[0]))
    seq.extend([tokens["OUTPUT"]])
    seq.extend(_arc2_serialize_grid(test_pair[1]))
    seq.append(tokens["TASK_END"])
    return seq

def _arc2_rule_recolor(object_colors, min_size, max_size):
    color_from = random.choice(object_colors)
    other_colors = [c for c in object_colors if c != color_from]
    color_to = random.choice(other_colors)

    def make_input():
        h = random.randint(min_size, max_size)
        w = random.randint(min_size, max_size)
        grid = _arc2_make_grid(h, w)
        _arc2_place_rect(grid, color_from, min_size=1, max_size=3)
        for _ in range(random.randint(0, 2)):
            _arc2_place_rect(grid, random.choice(other_colors), min_size=1, max_size=3)
        return grid

    def apply_rule(grid):
        out = grid.copy()
        out[grid == color_from] = color_to
        return out

    return make_input, apply_rule

def _arc2_rule_flip(object_colors, min_size, max_size):
    axis = random.choice(["h", "v", "rot90"])

    def make_input():
        h = random.randint(min_size, max_size)
        w = random.randint(min_size, max_size)
        grid = _arc2_make_grid(h, w)
        for _ in range(random.randint(1, 3)):
            _arc2_place_rect(grid, random.choice(object_colors), min_size=1, max_size=3)
        return grid

    def apply_rule(grid):
        if axis == "h":
            return np.flip(grid, axis=0)
        if axis == "v":
            return np.flip(grid, axis=1)
        return np.rot90(grid, k=1)

    return make_input, apply_rule

def _arc2_rule_translate(object_colors, min_size, max_size):
    color = random.choice(object_colors)
    shift_choices = [-2, -1, 1, 2]
    dx = random.choice(shift_choices)
    dy = random.choice(shift_choices)

    def make_input():
        for _ in range(50):
            h = random.randint(min_size, max_size)
            w = random.randint(min_size, max_size)
            rect_h = random.randint(1, min(3, h))
            rect_w = random.randint(1, min(3, w))
            min_top = max(0, -dy)
            max_top = min(h - rect_h, h - rect_h - dy)
            min_left = max(0, -dx)
            max_left = min(w - rect_w, w - rect_w - dx)
            if min_top <= max_top and min_left <= max_left:
                grid = _arc2_make_grid(h, w)
                top = random.randint(min_top, max_top)
                left = random.randint(min_left, max_left)
                grid[top:top+rect_h, left:left+rect_w] = color
                return grid
        grid = _arc2_make_grid(min_size, min_size)
        grid[0:1, 0:1] = color
        return grid

    def apply_rule(grid):
        ys, xs = np.where(grid == color)
        if len(ys) == 0:
            return grid.copy()
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        out = _arc2_make_grid(*grid.shape)
        out[y0+dy:y1+dy, x0+dx:x1+dx] = color
        return out

    return make_input, apply_rule

def _arc2_rule_crop(object_colors, min_size, max_size):
    def make_input():
        h = random.randint(min_size, max_size)
        w = random.randint(min_size, max_size)
        grid = _arc2_make_grid(h, w)
        rect_h = random.randint(1, min(3, h))
        rect_w = random.randint(1, min(3, w))
        if h - rect_h >= 2:
            top = random.randint(1, h - rect_h - 1)
        else:
            top = random.randint(0, h - rect_h)
        if w - rect_w >= 2:
            left = random.randint(1, w - rect_w - 1)
        else:
            left = random.randint(0, w - rect_w)
        grid[top:top+rect_h, left:left+rect_w] = random.choice(object_colors)
        if random.random() < 0.5:
            _arc2_place_rect(grid, random.choice(object_colors), min_size=1, max_size=2)
        return grid

    def apply_rule(grid):
        bbox = _arc2_bbox(grid)
        if bbox is None:
            return grid.copy()
        y0, y1, x0, x1 = bbox
        return grid[y0:y1, x0:x1].copy()

    return make_input, apply_rule

def _arc2_rule_count_line(object_colors, min_size, max_size):
    color = random.choice(object_colors)
    max_count = min(max_size, 5)
    count = random.randint(1, max_count)
    orientation = random.choice(["h", "v"])

    def make_input():
        h = random.randint(min_size, max_size)
        w = random.randint(min_size, max_size)
        grid = _arc2_make_grid(h, w)
        for _ in range(count):
            _arc2_place_cell(grid, color)
        return grid

    def apply_rule(grid):
        n = int(np.sum(grid == color))
        if n <= 0:
            n = 1
        if orientation == "h":
            out = _arc2_make_grid(1, n)
            out[0, :n] = color
        else:
            out = _arc2_make_grid(n, 1)
            out[:n, 0] = color
        return out

    return make_input, apply_rule

def _arc2_rule_compose(object_colors, min_size, max_size):
    flip_axis = random.choice(["h", "v"])
    color_from = random.choice(object_colors)
    other_colors = [c for c in object_colors if c != color_from]
    color_to = random.choice(other_colors)

    def make_input():
        h = random.randint(min_size, max_size)
        w = random.randint(min_size, max_size)
        grid = _arc2_make_grid(h, w)
        _arc2_place_rect(grid, color_from, min_size=1, max_size=3)
        for _ in range(random.randint(0, 2)):
            _arc2_place_rect(grid, random.choice(other_colors), min_size=1, max_size=3)
        return grid

    def apply_rule(grid):
        out = np.flip(grid, axis=0 if flip_axis == "h" else 1)
        out[out == color_from] = color_to
        return out

    return make_input, apply_rule

def _arc2_task_generator(vocab_size, max_task_tokens=ARC2_MAX_TASK_TOKENS, return_name=False):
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

    while True:
        rule_fn = random.choice(rule_fns)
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
            if return_name:
                rule_name = rule_fn.__name__.replace("_arc2_rule_", "")
                yield task_tokens, rule_name
            else:
                yield task_tokens

def generate_synthetic_data(vocab_size=32000, total_tokens=10_000_000, output_file="data.bin", complexity='medium', shift='normal'):
    """
    Generates a mix of patterned data and random data.
    complexity: 'easy', 'medium', 'hard'
    shift: 'normal', 'shifted' (shifted = longer patterns / OOD), 'recursive' (Dyck-k Brackets),
           'associative' (KV Pairs), 'arc2' (ARC-AGI-2 style grid tasks)
    """
    print(f"Generating {total_tokens} tokens into {output_file} with complexity={complexity}, shift={shift}...")
    
    # We will generate chunks and write them to disk to save memory
    chunk_size = 1_000_000
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    
    # Pre-allocate file
    data = np.memmap(output_file, dtype=np.uint16, mode='w+', shape=(total_tokens,))
    
    current_idx = 0
    
    pbar = tqdm(total=total_tokens)
    
    while current_idx < total_tokens:
        size = min(chunk_size, total_tokens - current_idx)
        chunk = np.zeros(size, dtype=np.uint16)
        
        if shift == 'recursive':
            # PURE Dyck-k generation with Rejection Sampling (Persistent Generator)
            # We initiate the generator once and consume it to fill chunks.
            if 'dyck_gen' not in locals():
                def dyck_generator_func(vocab_size, context_window=128):
                    n_pairs = vocab_size // 2
                    while True:
                        seq = []
                        stack = [] # Stores (pair_id, index_in_seq)
                        valid = True
                        
                        while True:
                            # Rejection check 1: Drift too far (optimization)
                            current_len = len(seq)
                            if stack and (current_len - stack[0][1] > context_window):
                                valid = False; break
                                
                            can_open = True
                            can_close = len(stack) > 0
                            
                            # Always open if stack empty
                            if not can_close:
                                action = 'open'
                            else:
                                # 45% open, 55% close -> strong negative drift to ensure completion
                                action = 'open' if random.random() < 0.45 else 'close'
                                
                            if action == 'open':
                                pair_id = random.randint(0, n_pairs - 1)
                                seq.append(pair_id)
                                stack.append((pair_id, current_len))
                            else:
                                pair_id, open_idx = stack.pop()
                                # Rejection check 2: Span too long
                                if (current_len - open_idx) > context_window:
                                    valid = False; break
                                
                                seq.append(pair_id + n_pairs)
                                
                                if len(stack) == 0:
                                    break # Sequence complete
                        
                        if valid:
                            yield seq

                # Initialize generator and buffer in the outer scope via this check
                dyck_gen = dyck_generator_func(vocab_size, context_window=128)
                recursive_buffer = []

            # Fill chunk from buffer/generator
            idx = 0
            while idx < size:
                if not recursive_buffer:
                    recursive_buffer = next(dyck_gen)
                
                take = min(len(recursive_buffer), size - idx)
                chunk[idx : idx + take] = recursive_buffer[:take]
                
                # Update state
                idx += take
                recursive_buffer = recursive_buffer[take:]
        
        elif shift == 'arc2':
            if 'arc2_gen' not in locals():
                arc2_gen = _arc2_task_generator(vocab_size)
                arc2_buffer = []

            idx = 0
            while idx < size:
                if not arc2_buffer:
                    arc2_buffer = next(arc2_gen)

                take = min(len(arc2_buffer), size - idx)
                chunk[idx : idx + take] = arc2_buffer[:take]

                idx += take
                arc2_buffer = arc2_buffer[take:]

        else:
             # Standard Mixture Logic
             i = 0
             while i < size:
                 mode = random.random()
                 remain = size - i
                 
                 # Probability params based on complexity
                 if shift == 'noise':
                     prob_random = 1.0
                     prob_repeat = 0.0
                 elif shift == 'associative':
                     # Associative: 0.5 chance to add new pair, 0.5 chance to recall old pair
                     prob_random = 0.5 
                     prob_repeat = 0.0 
                 elif complexity == 'easy':
                     prob_random = 0.1
                     prob_repeat = 0.8
                     # arithmetic is remaining 0.1
                 elif complexity == 'medium':
                     prob_random = 0.4
                     prob_repeat = 0.3
                 else: # hard
                     prob_random = 0.7
                     prob_repeat = 0.1
                 
                 if mode < prob_random: # Random tokens (Noise / Hard to predict)
                     length = min(random.randint(10, 100), remain)
                     chunk[i:i+length] = np.random.randint(0, vocab_size, size=length, dtype=np.uint16)
                     i += length
                 elif mode < prob_random + prob_repeat: # Repeating sequence
                     # Shifted logic: Longer sequences to test memory/adaptability
                     if shift == 'shifted':
                         if complexity == 'easy':
                              # Shifted Easy: Very long patterns
                             seq_len = random.randint(15, 40)
                             repeats = random.randint(5, 20)
                         else:
                             seq_len = random.randint(20, 50)
                             repeats = random.randint(2, 5)
                     else: # Normal
                         if complexity == 'easy':
                             seq_len = random.randint(3, 10)
                             repeats = random.randint(10, 50)
                         else:
                             seq_len = random.randint(5, 20)
                             repeats = random.randint(2, 5)
                         
                     seq = np.random.randint(0, vocab_size, size=seq_len, dtype=np.uint16)
                     total_len = min(seq_len * repeats, remain)
                     
                     # Fill repeats
                     expanded = np.tile(seq, repeats + 1)[:total_len]
                     chunk[i:i+total_len] = expanded
                     i += total_len
                 else: # Arithmetic progression OR Associative
                     if shift == 'associative':
                          # Key-Value Associative Recall
                          # Mode < prob_random (0.5) -> New Pair (K, V)
                          # Mode >= prob_random -> Recall Pair (K, V) from memory
                          
                          # We need persistent memory across the chunk, effectively mimicking a context
                          # Since this is chunked, we'll reset memory per chunk for simplicity or keep a small local buffer
                          if 'kv_memory' not in locals():
                              kv_memory = [] # List of (k, v)
                              
                          # Generate 1 pair (2 tokens)
                          if remain < 2:
                              # Padding
                              chunk[i:i+remain] = np.random.randint(0, vocab_size, size=remain, dtype=np.uint16)
                              i += remain
                              continue
                              
                          if mode < prob_random or len(kv_memory) == 0:
                              # New Pair
                              k = random.randint(0, vocab_size-1)
                              v = random.randint(0, vocab_size-1)
                              kv_memory.append((k, v))
                              if len(kv_memory) > 20: # Keep memory short so recall is possible
                                  kv_memory.pop(0)
                              
                              chunk[i] = k
                              chunk[i+1] = v
                              i += 2
                          else:
                              # Recall Pair
                              k, v = random.choice(kv_memory)
                              chunk[i] = k
                              chunk[i+1] = v
                              i += 2
                              
                     else:
                         # Arithmetic progression (modulo vocab)
                         start_val = random.randint(0, vocab_size-1)
                         length = min(random.randint(10, 50), remain)
                         step = random.randint(1, 5)
                         vals = (start_val + np.arange(length) * step) % vocab_size
                         chunk[i:i+length] = vals.astype(np.uint16)
                         i += length
                
        data[current_idx:current_idx+size] = chunk
        current_idx += size
        pbar.update(size)
        
    data.flush()
    pbar.close()
    print(f"Done generating {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tokens", type=int, default=50_000_000, help="Number of training tokens")
    parser.add_argument("--val_tokens", type=int, default=5_000_000, help="Number of validation tokens")
    parser.add_argument("--vocab_size", type=int, default=4096, help="Vocab size")
    parser.add_argument("--out_dir", type=str, default="data", help="Output directory")
    parser.add_argument("--complexity", type=str, default="medium", choices=["easy", "medium", "hard"], help="Difficulty of data")
    parser.add_argument("--shift", type=str, default="normal", choices=["normal", "shifted", "noise", "recursive", "associative", "arc2"], help="Distribution shift")
    
    args = parser.parse_args()
    
    # If running directly, we might interpret args differently depending on intent, 
    # but let's just expose a way to generate specific files.
    # To avoid confusion, if running as script, we'll write to explicit filenames if shift is on.
    
    if args.shift == 'shifted':
        test_path = os.path.join(args.out_dir, "test_shifted.bin")
        generate_synthetic_data(args.vocab_size, args.val_tokens, test_path, args.complexity, shift='shifted')
    elif args.shift == 'noise':
        test_path = os.path.join(args.out_dir, "test_noise.bin")
        generate_synthetic_data(args.vocab_size, args.val_tokens, test_path, args.complexity, shift='noise')
    elif args.shift == 'recursive':
        test_path = os.path.join(args.out_dir, "test_recursive.bin")
        generate_synthetic_data(args.vocab_size, args.val_tokens, test_path, args.complexity, shift='recursive')
    elif args.shift == 'associative':
        test_path = os.path.join(args.out_dir, "test_associative.bin")
        generate_synthetic_data(args.vocab_size, args.val_tokens, test_path, args.complexity, shift='associative')
    elif args.shift == 'arc2':
        test_path = os.path.join(args.out_dir, "test_arc2.bin")
        generate_synthetic_data(args.vocab_size, args.val_tokens, test_path, args.complexity, shift='arc2')
    else:
        train_path = os.path.join(args.out_dir, "train.bin")
        val_path = os.path.join(args.out_dir, "val.bin")
        generate_synthetic_data(args.vocab_size, args.train_tokens, train_path, args.complexity, shift='normal')
        generate_synthetic_data(args.vocab_size, args.val_tokens, val_path, args.complexity, shift='normal')
