import time
import torch
import sys
import os

# Add root to pythonpath
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.precision_transformer_hybrid_gate_memory import PPTransformerLMHybridGateMemory, PPHybridGateMemoryConfig

# Check compile availability
if not hasattr(torch, "compile"):
    print("torch.compile not available, skipping test")
    sys.exit(0)

import logging
import os
import threading
from pathlib import Path

# Fix Windows file locking: monkey-patch write_atomic to use os.replace
if os.name == 'nt':
    try:
        import torch._inductor.codecache as _codecache

        def _write_atomic_win(path_, content, make_dirs=False, encode_utf_8=False):
            assert isinstance(content, (str, bytes))
            path = Path(path_)
            if make_dirs:
                path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.parent / f".{os.getpid()}.{threading.get_ident()}.tmp"
            write_mode = "w" if isinstance(content, str) else "wb"
            with tmp_path.open(write_mode, encoding="utf-8" if encode_utf_8 else None) as f:
                f.write(content)
            try:
                os.replace(str(tmp_path), str(path))
            except OSError:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        _codecache.write_atomic = _write_atomic_win
        print("Applied Windows file-locking fix.")
    except Exception as e:
        print(f"Warning: Could not apply Windows compile fix: {e}")

# Create model
cfg = PPHybridGateMemoryConfig(
    d_model=256,   # Match train.py
    n_layers=4,    # Match train.py
    n_heads=8,
    d_ff=256,
    vocab_size=4096,  # Match train.py
    max_seq_len=128,
    td_enabled=True,
    td_variant="sticky_hmm",
)
model = PPTransformerLMHybridGateMemory(cfg).cuda()
# For hybrid TD models, full-model compile creates many graph fragments and
# very long compile times; production train/eval compile only the base core.
full_model_compile = os.environ.get("PP_FULL_MODEL_COMPILE", "0") == "1"
if full_model_compile:
    print("Compiling full model...")
    model = torch.compile(model)
else:
    try:
        print("Compiling hybrid base core (mode='max-autotune-no-cudagraphs').")
        model.base = torch.compile(model.base, mode="max-autotune-no-cudagraphs")
    except Exception as e:
        print(f"Warning: base-core compile failed, using fused scan compile only: {e}")

# Run forward pass (lazy compilation happens here)
t0 = time.time()
x = torch.randint(0, 256, (2, 128), device='cuda')
print("Running first training step (triggers compilation)...")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

try:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, aux = model(x, return_aux=True, return_td_loss=True)
        # Mock loss
        loss = logits.mean() + aux.get("td_loss", 0.0)
    
    print("Backward pass...")
    loss.backward()
    print("Optimizer step...")
    optimizer.step()
    optimizer.zero_grad()
    
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Compilation + Execution time: {t1 - t0:.2f}s")
    
    if (t1 - t0) > 60.0:
        print("FAIL: Compilation took too long (>60s)")
    else:
        print("PASS: Compilation effective (<60s)")
        
except Exception as e:
    print(f"FAIL: Error during compilation/execution: {e}")
    import traceback
    traceback.print_exc()
