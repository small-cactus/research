
import time
import torch
import sys
import os

# Ensure src is in path
sys.path.append(os.getcwd())

from src.models.precision_transformer_internal import _control_scan

def test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    B, T, D = 4, 4096, 256  # Increase D to match train.py (stress test compilation)
    e_seq = torch.randn(B, T, 1, device=device)
    phi_seq = torch.randn(B, T, 1, device=device)
    G_seq = torch.rand(B, T, 1, device=device)
    
    init_R = torch.zeros(B, 1, 1, device=device)
    init_P = torch.zeros(B, 1, 1, device=device)
    init_M = torch.zeros(B, 1, 1, device=device)
    init_V = torch.zeros(B, 1, 1, device=device)
    init_E = torch.zeros(B, 1, 1, device=device)
    
    print("Starting _control_scan benchmark...")
    
    kwargs = dict(
        lam_E=0.1, lam_M=0.1, lam_V=0.1,
        eta_R=0.1, alpha=1.0, beta=0.0, gamma=1.0,
        v0=0.0, Q0=0.0, Q1=0.0, min_var=1e-8, max_log_var=4.0
    )

    # Warmup / Compilation
    print("Function is decorated with @_disable_compile but internals use torch.compile.")
    print("Triggering compilation (if any)...")
    t0 = time.time()
    out = _control_scan(e_seq, phi_seq, G_seq, init_R, init_P, init_M, init_V, init_E, **kwargs)
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"First run (Compile + Exec): {t1 - t0:.4f}s")

    # Benchmark
    print("Benchmarking warm execution...")
    t0 = time.time()
    for _ in range(100):
        out = _control_scan(e_seq, phi_seq, G_seq, init_R, init_P, init_M, init_V, init_E, **kwargs)
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"100 iter time: {t1 - t0:.4f}s")
    print(f"Avg time per iter: {(t1 - t0) / 100:.6f}s")

if __name__ == "__main__":
    test()
