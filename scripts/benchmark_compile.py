
import time
import sys
import os
import torch

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer_internal import PPTransformerLM, PPConfig

def benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    B, T = 16, 256
    vocab_size = 1000
    
    # Configs
    pp_cfg = PPConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024,
                      detach_gates=True)

    pp_model = PPTransformerLM(pp_cfg).to(device)
    
    idx_seq = torch.randint(0, vocab_size, (B, T)).to(device)
    
    # --- Baseline Precision ---
    print("\nRunning Eager Mode Precision...")
    # Warmup
    for _ in range(5):
        _ = pp_model(idx_seq)

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = pp_model(idx_seq)
    torch.cuda.synchronize()
    t_eager = (time.time() - t0) / 50
    print(f"Eager Time: {t_eager*1000:.2f} ms")

    # --- Compiled Precision ---
    print("\nCompiling Precision Model (torch.compile)...")
    torch._dynamo.reset()
    
    # Optimize standard part? Or the whole model?
    # Ideally we compile the blocks.
    # Note: Full model compile might have issues with dynamic control flow if not handled carefully, 
    # but the internal `_control_scan` is JIT scripted. 
    # Let's try compiling the model.
    
    try:
        pp_model_compiled = torch.compile(pp_model, mode="reduce-overhead")
        
        # Warmup compile
        print("Warmup compile...")
        for _ in range(5):
            _ = pp_model_compiled(idx_seq)
            
        print("Running Compiled Benchmark...")
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            _ = pp_model_compiled(idx_seq)
        torch.cuda.synchronize()
        t_compiled = (time.time() - t0) / 50
        print(f"Compiled Time: {t_compiled*1000:.2f} ms")
        print(f"Speedup: {t_eager/t_compiled:.2f}x")
        
    except Exception as e:
        print(f"Compilation failed: {e}")
        t_compiled = t_eager

    # --- Standard for Reference ---
    std_cfg = StandardConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024)
    std_model = StandardTransformer(std_cfg).to(device)
    
    for _ in range(5): _ = std_model(idx_seq) # Warmup
    
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = std_model(idx_seq)
    torch.cuda.synchronize()
    t_std = (time.time() - t0) / 50
    
    print("\nSummary")
    print("-" * 30)
    print(f"Standard:  {t_std*1000:.2f} ms")
    print(f"PP Eager:  {t_eager*1000:.2f} ms")
    print(f"PP Compile:{t_compiled*1000:.2f} ms")
    print(f"Slowdown (Eager): {t_eager/t_std:.1f}x")
    print(f"Slowdown (Comp):  {t_compiled/t_std:.1f}x")

if __name__ == "__main__":
    benchmark()
