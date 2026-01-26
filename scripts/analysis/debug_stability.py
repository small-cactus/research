
import os
import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.precision_transformer_internal import PPTransformerLM, PPConfig
from src.utils import paths

# Configuration
batch_size = 8
block_size = 128
max_iters = 200
learning_rate = 3e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_dir = str(paths.DATA_DIR)

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

def main():
    print(f"Using device: {device}")
    
    # Load data
    train_path = os.path.join(data_dir, 'train.bin')
    if not os.path.exists(train_path):
        print("Creating dummy data...")
        # Create dummy data if not exists
        data = np.random.randint(0, 100, (100000,), dtype=np.uint16)
        vocab_size = 100
    else:
        data = np.memmap(train_path, dtype=np.uint16, mode='r')
        vocab_size = 4096 # Assumed

    # Model
    config = PPConfig(
        vocab_size=vocab_size, max_seq_len=block_size,
        n_layers=2, n_heads=4, d_model=64, dropout=0.0
    )
    model = PPTransformerLM(config)
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    print(f"{'Iter':<6} | {'Loss':<8} | {'GradNorm':<10} | {'z2_mean':<10} | {'K_mean':<8} | {'R_mean':<8}")
    print("-" * 70)

    for iter_num in range(max_iters):
        x, y = get_batch(data, batch_size, block_size, device)
        
        # Forward
        logits, aux = model(x, return_aux=True, return_full_states=False)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        
        # Backward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Measure Grad Norm (Total)
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        # Step
        optimizer.step()
        
        # Metrics
        if iter_num == 0:
            print("Aux keys:", aux.keys())
        
        z2_key = 'layer0_attn_z2'
        if z2_key not in aux:
            # Try to find a valid key
            for k in aux.keys():
                if 'z2' in k:
                    z2_key = k
                    break
        
        z2 = aux.get(z2_key, torch.tensor(0.0)).mean().item()
        K = aux.get('layer0_attn_K', torch.tensor(0.0)).mean().item()
        R = aux.get('layer0_attn_R_plus', torch.tensor(0.0)).mean().item()
        
        if iter_num % 10 == 0:
            print(f"{iter_num:<6} | {loss.item():<8.4f} | {total_norm:<10.4f} | {z2:<10.4f} | {K:<8.4f} | {R:<8.4f}")

if __name__ == '__main__':
    main()
