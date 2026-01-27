
import time
import torch
import sys
import os

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer_internal import PPTransformerLM, PPConfig

def benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T = 16, 256
    vocab_size = 1000
    
    # Standard Config
    std_cfg = StandardConfig(
        vocab_size=vocab_size,
        max_seq_len=T,
        d_model=256,
        n_layers=4,
        n_heads=8,
        d_ff=1024,
        dropout=0.1
    )
    
    # PP Config
    # Assuming similar structural params
    pp_cfg = PPConfig(
        vocab_size=vocab_size,
        max_seq_len=T,
        d_model=256,
        n_layers=4,
        n_heads=8,
        d_ff=1024,
        dropout=0.1,
        # PP specific (using defaults from code info if possible, or reasonable defaults)
        R0=1.0, P0=1.0, M0=0.0, V0=0.0, E0=0.0,
        lam_E=0.9, lam_M=0.9, lam_V=0.9, eta_R=0.01,
        alpha=1.0, beta=0.0, gamma=1.0, v0=0.0,
        Q0=0.01, Q1=0.1, min_var=1e-6, max_log_var=10.0,
        detach_gates=True
    )

    std_model = StandardTransformer(std_cfg).to(device)
    pp_model = PPTransformerLM(pp_cfg).to(device)
    
    # Inputs
    x = torch.randint(0, vocab_size, (B, T)).to(device)
    
    # Warmup
    for _ in range(10):
        _ = std_model(x)
        _ = pp_model(x)
        
    # Measure Standard
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        _ = std_model(x)
    torch.cuda.synchronize()
    std_time = (time.time() - start) / 100
    
    # Measure PP
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        _ = pp_model(x)
    torch.cuda.synchronize()
    pp_time = (time.time() - start) / 100
    
    print(f"Standard Time: {std_time*1000:.2f} ms")
    print(f"Precision Time: {pp_time*1000:.2f} ms")
    print(f"Overhead: {(pp_time/std_time - 1)*100:.1f}%")
    
    # Params
    std_params = sum(p.numel() for p in std_model.parameters())
    pp_params = sum(p.numel() for p in pp_model.parameters())
    print(f"Standard Params: {std_params/1e6:.2f}M")
    print(f"Precision Params: {pp_params/1e6:.2f}M")

if __name__ == "__main__":
    benchmark()
