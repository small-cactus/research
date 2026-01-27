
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
    print(f"Device: {device}")
    B, T = 16, 256
    
    # Configs
    vocab_size = 1000
    std_cfg = StandardConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024)
    pp_cfg = PPConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024,
                      detach_gates=True) # Detach gates for speed

    std_model = StandardTransformer(std_cfg).to(device)
    pp_model = PPTransformerLM(pp_cfg).to(device)
    
    x = torch.randint(0, vocab_size, (B, T)).to(device)
    idx_seq = torch.randint(0, vocab_size, (B, T)).to(device)
    
    # Warmup
    for _ in range(5):
        _ = std_model(x)
        _ = pp_model(idx_seq)

    # Standard
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = std_model(x)
    torch.cuda.synchronize()
    t_std = (time.time() - t0) / 50
    
    # Precision Total
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = pp_model(idx_seq)
    torch.cuda.synchronize()
    t_pp = (time.time() - t0) / 50

    # Mock component breakdown for Precision
    # We can't easily profile internal functions without modifying the class, 
    # but we can estimate "Scan" time by running a dummy scan on same size tensors.
    
    # Estimate Scan Time
    # Create dummy tensors for scan
    e_seq = torch.randn(B, T, 256, device=device)
    phi_seq = torch.randn(B, T, 1, device=device)
    G_seq = torch.rand(B, T, 1, device=device)
    init_state = torch.zeros(B, 1, 1, device=device)
    
    from src.models.precision_transformer_internal import _control_scan
    
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _control_scan(e_seq, phi_seq, G_seq, init_state, init_state, init_state, init_state, init_state,
                      0.1, 0.1, 0.1, 0.01, 1.0, 1.0, 1.0, 0.1, 0.01, 0.1, 1e-6, 10.0)
    torch.cuda.synchronize()
    t_scan_single_layer = (time.time() - t0) / 50
    
    # Total scan time approx = n_layers * 2 (attn+mlp) * t_scan_single_layer
    t_scan_total = 4 * 2 * t_scan_single_layer
    t_overhead_other = t_pp - t_std - t_scan_total # Approx other overheads (prediction heads, etc)

    print(f"{'Metric':<20} | {'Standard':<10} | {'Precision':<10}")
    print("-" * 45)
    print(f"{'Time (ms/batch)':<20} | {t_std*1000:<10.2f} | {t_pp*1000:<10.2f}")
    print(f"{'Throughput (tok/s)':<20} | {B*T/t_std:<10.0f} | {B*T/t_pp:<10.0f}")
    print(f"{'Slowdown factor':<20} | {'1.0x':<10} | {t_pp/t_std:<10.1f}x")
    print("-" * 45)
    print("Estimated Breakdown (Precision):")
    print(f"  Standard Compute (Attn/MLP): {t_std*1000:.2f} ms")
    print(f"  Control Scan (Python Loop):  {t_scan_total*1000:.2f} ms ({(t_scan_total/t_pp)*100:.1f}%)")
    print(f"  Other (Pred Heads/Logic):    {t_overhead_other*1000:.2f} ms")

if __name__ == "__main__":
    benchmark()
