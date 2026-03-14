
import torch
import sys
import os

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer_internal import PPTransformerLM, PPConfig


def _time_with_events(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / max(iters, 1)

def benchmark():
    if not torch.cuda.is_available():
        print("CUDA not available; aborting benchmark.")
        return
    device = torch.device("cuda")
    print(f"Device: {device}")
    B, T = 16, 256
    vocab_size = 1000
    warmup_iters = 5
    eager_iters = 20
    graph_replays = 50
    
    # Configs - ensure static shapes/paths implicitly
    pp_cfg = PPConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024,
                      detach_gates=True)
    
    # disable compiled mode if it was set in config default? No, default is false.
    
    pp_model = PPTransformerLM(pp_cfg).to(device)
    pp_model.eval()

    # Static inputs
    static_input = torch.randint(0, vocab_size, (B, T), device=device)
    
    # --- Warmup Eager ---
    print("Warmup Eager...")
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = pp_model(static_input)

    # --- Benchmark Eager ---
    print("Benchmarking Eager (CUDA events)...")
    with torch.no_grad():
        t_eager = _time_with_events(lambda: pp_model(static_input), eager_iters)
    print(f"PP Eager Time: {t_eager:.2f} ms")


    # --- Capture CUDA Graph ---
    print("\nCapturing CUDA Graph...")
    # 1. Warmup for capture (CUDA graphs require the graph to be "stable")
    # Actually simpler: just use torch.cuda.make_graphed_callables if possible, 
    # but the model has internal state init logic.
    # Let's do manual capture.
    
    g = torch.cuda.CUDAGraph()
    
    # Placeholder for output
    static_output = None
    
    # Run once to initialize any caches
    with torch.no_grad():
        pp_model(static_input)
    
    # Capture
    # Note: Transformer forward usually varies if there is dynamic alloc. 
    # We must ensure no side effects or dynamic shapes.
    # The scan loops are fixed range(T).
    
    try:
        with torch.cuda.graph(g):
            static_output = pp_model(static_input)
            
        print("Graph captured successfully.")
        
        # --- Benchmark Graph ---
        print("Benchmarking CUDA Graph (CUDA events)...")
        t_graph = _time_with_events(lambda: g.replay(), graph_replays)

        print(f"PP Graph Time: {t_graph:.2f} ms")
        print(f"PP Speedup: {t_eager/t_graph:.2f}x")
        
    except Exception as e:
        print(f"CUDA Graph Failed: {e}")
        t_graph = t_eager
        
    # --- Standard Reference ---
    std_cfg = StandardConfig(vocab_size=vocab_size, max_seq_len=T, d_model=256, n_layers=4, n_heads=8, d_ff=1024)
    std_model = StandardTransformer(std_cfg).to(device)
    std_model.eval()

    # Warmup Standard
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = std_model(static_input)

    # Benchmark Standard Eager
    print("\nBenchmarking Standard Eager (CUDA events)...")
    with torch.no_grad():
        t_std = _time_with_events(lambda: std_model(static_input), eager_iters)
    print(f"Standard Eager Time: {t_std:.2f} ms")

    # Capture Standard Graph
    std_graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        std_model(static_input)
    try:
        with torch.cuda.graph(std_graph):
            _ = std_model(static_input)
        print("Standard Graph captured successfully.")
        t_std_graph = _time_with_events(lambda: std_graph.replay(), graph_replays)
        print(f"Standard Graph Time: {t_std_graph:.2f} ms")
    except Exception as e:
        print(f"Standard CUDA Graph Failed: {e}")
        t_std_graph = t_std

    print("\nSummary")
    print("-" * 30)
    print(f"Warmup iters: {warmup_iters}, Eager iters: {eager_iters}, Graph replays: {graph_replays}")
    print(f"Standard Eager:      {t_std:.2f} ms")
    print(f"Standard CUDA Graph: {t_std_graph:.2f} ms")
    print(f"PP Eager:            {t_eager:.2f} ms")
    print(f"PP CUDA Graph:       {t_graph:.2f} ms")
    print(f"Slowdown (Eag vs Std Eag): {t_eager/t_std:.1f}x")
    print(f"Slowdown (Gr vs Std Gr):   {t_graph/t_std_graph:.1f}x")

if __name__ == "__main__":
    benchmark()
