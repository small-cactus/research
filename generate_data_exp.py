
import os
import numpy as np
import torch
import random
from tqdm import tqdm

def generate_markov_chain(vocab_size, seq_len, transition_matrix, start_token=0):
    """
    Generates a sequence using a Markov chain.
    transition_matrix: (vocab_size, vocab_size) - rows sum to 1
    """
    seq = np.zeros(seq_len, dtype=np.int64)
    current_token = start_token
    seq[0] = current_token
    
    # Pre-compute cumulative probabilities for faster sampling
    cum_probs = np.cumsum(transition_matrix, axis=1)
    
    for t in range(1, seq_len):
        r = random.random()
        # Find the first index where cum_probs > r
        next_token = np.searchsorted(cum_probs[current_token], r)
        # Clip just in case of numerical issues
        next_token = min(next_token, vocab_size - 1)
        
        seq[t] = next_token
        current_token = next_token
        
    return seq

def generate_stationary_markov(vocab_size=100, seq_len=10000, complexity=0.5):
    """
    Generates a stationary Markov sequence.
    Complexity 0.0 -> Deterministic (easy)
    Complexity 1.0 -> Uniform random (hard)
    """
    # Create a transition matrix
    # Initialize with random values
    mat = np.random.rand(vocab_size, vocab_size)
    
    # Adjust sparsity/peakedness based on complexity
    # If complexity is low, make it very peaked (one value is 1, others 0)
    # If high, make it uniform
    
    # We'll use softmax temperature type approach on log-random values?
    # Or just power.
    
    # Standard approach:
    # 1. Start with random
    # 2. Power it to make it spiky (low entropy)
    # 3. Add noise for high entropy
    
    if complexity < 0.1:
        # Deterministic cycle 0->1->2...
        mat = np.zeros((vocab_size, vocab_size))
        for i in range(vocab_size):
            mat[i, (i + 1) % vocab_size] = 1.0
    else:
        # Interpolate between identity-like/sparse and uniform
        # Let's just generate sparse vs dense
        # power: high power = sparse (low complexity/entropy)
        # power 1 = random
        # power 0 = uniform
        
        # Actually, let's just pick k next-tokens for each token
        k = max(1, int(loss_target_to_k(complexity, vocab_size)))
        
        # Make a matrix where each row has k non-zero entries
        mat = np.zeros((vocab_size, vocab_size))
        for i in range(vocab_size):
            destinations = np.random.choice(vocab_size, k, replace=False)
            probs = np.random.rand(k)
            probs = probs / probs.sum()
            mat[i, destinations] = probs
            
    return generate_markov_chain(vocab_size, seq_len, mat)

def loss_target_to_k(complexity, vocab_size):
    # Map complexity [0, 1] to k [1, vocab_size]
    # This is rough
    return 1 + (vocab_size - 1) * complexity

def generate_changepoint_data(vocab_size=100, seq_len=10000, n_changes=5, volatility=0.5):
    """
    Generates data with regime changes.
    Returns:
        tokens: (seq_len,)
        labels: (seq_len,) 0=steady, 1=just_changed (concept drift event)
    """
    segment_len = seq_len // (n_changes + 1)
    
    tokens = []
    labels = [] # 1 if this token starts a new regime, else 0. Actually let's mark the transition.
    
    current_mat = _random_transition_matrix(vocab_size, volatility)
    current_token = 0
    
    for i in range(n_changes + 1):
        # Generate segment
        # If not first, introduce sudden change in matrix
        if i > 0:
            current_mat = _random_transition_matrix(vocab_size, volatility)
            # Add a marker in labels
            labels.append(1) # The NEXT token is from new regime
        else:
            labels.append(0)
            
        # Generate tokens
        seg_tokens = generate_markov_chain(vocab_size, segment_len, current_mat, start_token=current_token)
        
        # The first token of seg_tokens continues from previous
        # We append all but the last one? No, just append all.
        tokens.append(seg_tokens)
        labels.extend([0] * (len(seg_tokens) - 1))
        
        current_token = seg_tokens[-1]
        
    # Flatten
    full_tokens = np.concatenate(tokens)
    full_labels = np.array(labels[:len(full_tokens)])
    
    # Fix length mismatch if any
    return full_tokens, full_labels

def _random_transition_matrix(vocab_size, volatility):
    # Volatility here affects how "hard" the distribution is, or we just keep it constant hardness but different?
    # "Concept drift" usually means the rules change.
    # We will generate a sparse matrix (low entropy) so changes are detectable.
    k = 3 # Small k makes structure easy to learn
    mat = np.zeros((vocab_size, vocab_size))
    for i in range(vocab_size):
        destinations = np.random.choice(vocab_size, k, replace=False)
        probs = np.random.rand(k)
        probs = probs / probs.sum()
        mat[i, destinations] = probs
    return mat

def generate_noisy_data(base_tokens, noise_level=0.1, vocab_size=100):
    """
    Replaces tokens with random ones with prob `noise_level`.
    Returns:
        tokens: (seq_len,)
        is_corrupted: (seq_len,) boolean mask
    """
    noisy_tokens = base_tokens.copy()
    mask = np.random.rand(len(base_tokens)) < noise_level
    
    random_tokens = np.random.randint(0, vocab_size, size=mask.sum())
    noisy_tokens[mask] = random_tokens
    
    return noisy_tokens, mask


def save_data(tokens, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    # Ensure uint16 for consistency with other data
    tokens = np.array(tokens, dtype=np.uint16)
    tokens.tofile(filename)
    print(f"Saved {len(tokens)} tokens to {filename}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--seq_len", type=int, default=128) # Short seq len for these checks
    args = parser.parse_args()
    
    # Generate Changepoint
    tokens, labels = generate_changepoint_data(vocab_size=args.vocab_size, seq_len=20000, n_changes=10)
    save_data(tokens, os.path.join(args.out_dir, "test_changepoint.bin"))
    np.save(os.path.join(args.out_dir, "test_changepoint_labels.npy"), labels)
    
    # Generate Noise
    base_tokens = generate_stationary_markov(vocab_size=args.vocab_size, seq_len=20000, complexity=0.3)
    noisy_tokens, mask = generate_noisy_data(base_tokens, noise_level=0.2, vocab_size=args.vocab_size)
    save_data(noisy_tokens, os.path.join(args.out_dir, "test_noise.bin"))
    np.save(os.path.join(args.out_dir, "test_noise_mask.npy"), mask)
    
    # Generate Stationary (for z2 correlation)
    tokens = generate_stationary_markov(vocab_size=args.vocab_size, seq_len=20000, complexity=0.7)
    save_data(tokens, os.path.join(args.out_dir, "test_stationary.bin"))

