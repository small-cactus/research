import os
import sys
import warnings
import hashlib
import datetime
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
from torch.nn import functional as F
import argparse
import numpy as np
import json
import inspect
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# Import models
from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.standard_transformer_plus import StandardPlusTransformer, StandardPlusConfig
from src.models.precision_transformer_internal import PPTransformerLM as PPTransformerLM_Internal, PPConfig as PPConfig_Internal
from src.models.precision_transformer_semantic import PPTransformerLMSemantic, PPSemanticConfig
from src.data.generate_data import _arc2_task_generator, ARC2_MAX_TASK_TOKENS, ARC2_MAX_GRID
from src.utils import paths
from src.utils.checkpoints import normalize_state_dict, remap_state_dict_for_model
from src.data.midi_tokenizer import MidiTokenizerConfig, build_vocab

_PRECISION_HYBRID_TYPES = ('precision_hybrid', 'precision_hybrid_memory', 'precision_hybrid_multistep')
_PRECISION_ALL_TYPES = ('precision', 'precision_semantic', 'precision_token') + _PRECISION_HYBRID_TYPES



def _arc2_special_tokens(vocab_size):
    names = ["TASK_START", "TASK_END", "TRAIN", "TEST", "PAIR", "INPUT", "OUTPUT"]
    if vocab_size - len(names) < 10:
        raise ValueError("vocab_size too small for arc2 encoding (need >= 17)")
    base = vocab_size - 1
    return {name: base - i for i, name in enumerate(names)}

def _arc2_parse_grid(tokens, idx, max_cells):
    if idx + 2 > len(tokens):
        return None, idx
    h = int(tokens[idx])
    w = int(tokens[idx + 1])
    idx += 2
    if h <= 0 or w <= 0 or h * w > max_cells or idx + h * w > len(tokens):
        return None, idx
    cells = tokens[idx:idx + h * w]
    idx += h * w
    grid = np.array(cells, dtype=np.int64).reshape(h, w)
    return grid, idx

def _arc2_serialize_grid(grid):
    h, w = grid.shape
    return [int(h), int(w)] + grid.flatten().astype(int).tolist()

def _arc2_serialize_task_prefix(special, train_pairs, test_input):
    seq = [special["TASK_START"], special["TRAIN"]]
    for inp, out in train_pairs:
        seq.extend([special["PAIR"], special["INPUT"]])
        seq.extend(_arc2_serialize_grid(inp))
        seq.extend([special["OUTPUT"]])
        seq.extend(_arc2_serialize_grid(out))
    seq.extend([special["TEST"], special["PAIR"], special["INPUT"]])
    seq.extend(_arc2_serialize_grid(test_input))
    seq.append(special["OUTPUT"])
    return np.array(seq, dtype=np.int64)

def _arc2_parse_tasks(tokens, vocab_size, max_cells, max_tasks=0):
    special = _arc2_special_tokens(vocab_size)
    tasks = []
    i = 0
    n = len(tokens)

    while i < n:
        if int(tokens[i]) != special["TASK_START"]:
            i += 1
            continue

        start = i
        i += 1
        if i >= n or int(tokens[i]) != special["TRAIN"]:
            i = start + 1
            continue
        i += 1

        ok = True
        train_pairs = []
        while i < n and int(tokens[i]) == special["PAIR"]:
            i += 1
            if i >= n or int(tokens[i]) != special["INPUT"]:
                ok = False
                break
            i += 1
            inp_grid, i = _arc2_parse_grid(tokens, i, max_cells)
            if inp_grid is None:
                ok = False
                break
            if i >= n or int(tokens[i]) != special["OUTPUT"]:
                ok = False
                break
            i += 1
            out_grid, i = _arc2_parse_grid(tokens, i, max_cells)
            if out_grid is None:
                ok = False
                break
            train_pairs.append((inp_grid, out_grid))

        if not ok or i >= n or int(tokens[i]) != special["TEST"]:
            i = start + 1
            continue
        i += 1

        test_pairs = []
        while i < n and int(tokens[i]) == special["PAIR"]:
            i += 1
            if i >= n or int(tokens[i]) != special["INPUT"]:
                ok = False
                break
            i += 1
            test_inp, i = _arc2_parse_grid(tokens, i, max_cells)
            if test_inp is None:
                ok = False
                break
            if i >= n or int(tokens[i]) != special["OUTPUT"]:
                ok = False
                break
            i += 1
            test_out, i = _arc2_parse_grid(tokens, i, max_cells)
            if test_out is None:
                ok = False
                break
            test_pairs.append((test_inp, test_out))

        if not ok or i >= n or int(tokens[i]) != special["TASK_END"]:
            i = start + 1
            continue

        end = i
        tasks.append({"train": train_pairs, "test": test_pairs})

        if max_tasks and len(tasks) >= max_tasks:
            break
        i = end + 1

    return tasks

def _sample_next_token(logits, temperature, top_k, generator):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    logits = logits / temperature
    if top_k and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, top_k)
        kth = v[..., -1, None]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

def _print_progress(prefix, current, total):
    if total <= 0:
        return
    width = 30
    frac = min(max(current / total, 0.0), 1.0)
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    pct = int(frac * 100)
    sys.stderr.write(f"\r{prefix} [{bar}] {pct:3d}% ({current}/{total})")
    sys.stderr.flush()

def _maybe_build_eval_cudagraph(
    model,
    model_type,
    device,
    block_size,
    batch_size=1,
    precision_fast=False,
    allow_semantic_cudagraph=False,
):
    if device != "cuda":
        return None
    if model_type == "precision_semantic" and not allow_semantic_cudagraph:
        # Semantic model runs a two-pass control signal path; CUDA graph warmup
        # is not used by its fast-eval branch and can trigger expensive tracing.
        return None
    if model_type in _PRECISION_ALL_TYPES and not precision_fast:
        return None
    try:
        static_idx = torch.zeros((batch_size, block_size), device=device, dtype=torch.long)

        def _forward():
            if model_type in _PRECISION_ALL_TYPES:
                logits, _ = model(static_idx, return_aux=False, return_full_states=False)
            else:
                logits, _ = model(static_idx)
            return logits

        for _ in range(3):
            _forward()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_logits = _forward()

        def _graph_logits(idx_tensor):
            static_idx.copy_(idx_tensor)
            graph.replay()
            return static_logits

        print("[Eval] Using CUDA graphs for eval forward.", file=sys.stderr)
        return _graph_logits
    except Exception as exc:
        print(f"[Eval] CUDA graph init failed, falling back: {exc}", file=sys.stderr)
        return None

def _maestro_is_dataset(args):
    if args.dataset in ("maestro_val", "maestro_test"):
        return True
    data_dir = os.path.basename(os.path.normpath(args.data_dir))
    return data_dir.lower() == "maestro_tokens"

def _safe_spearmanr(x, y):
    try:
        from scipy.stats import spearmanr  # type: ignore
        return spearmanr(x, y)
    except Exception:
        return float("nan"), None

def _safe_roc_auc_score(labels, scores):
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore
        return float(roc_auc_score(labels, scores))
    except Exception:
        return float("nan")

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _parse_thresholds(raw: str) -> list[float]:
    if not raw:
        return []
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(float(item))
    return out

def _label_dataset_alias(args) -> str:
    if args.dataset == "test_shifted":
        return "paper_synthetic_shifted"
    if args.dataset in ("synthetic_shifted_val", "synthetic_shifted_test"):
        return "synthetic_shifted_tokens"
    if args.dataset is not None:
        return args.dataset
    data_dir_label = os.path.basename(os.path.normpath(args.data_dir))
    return f"{data_dir_label}:{args.data_file}"


def _maestro_bin_to_velocity(bin_idx, bins):
    if bins <= 1:
        return 64
    v = int((bin_idx + 0.5) * (128.0 / bins))
    return max(1, min(v, 127))

def _maestro_tokens_to_midi(tokens, cfg, vocab):
    try:
        import pretty_midi  # type: ignore
    except Exception as exc:
        raise ImportError("pretty_midi is required to write MIDI samples.") from exc

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, is_drum=False, name="Model")

    current_time = 0.0
    current_velocity = 64
    active = {}  # pitch -> (start_time, velocity)

    for tok in tokens:
        t = int(tok)
        if t == vocab.eos_token:
            continue
        if vocab.time_shift_base <= t < vocab.time_shift_base + vocab.max_time_shift_steps:
            shift = (t - vocab.time_shift_base + 1) * cfg.time_step
            current_time += float(shift)
            continue
        if vocab.velocity_base <= t < vocab.velocity_base + cfg.velocity_bins:
            bin_idx = t - vocab.velocity_base
            current_velocity = _maestro_bin_to_velocity(bin_idx, cfg.velocity_bins)
            continue
        if vocab.note_on_base <= t < vocab.note_on_base + 128:
            pitch = t - vocab.note_on_base
            if pitch in active:
                start, vel = active[pitch]
                end = max(current_time, start + cfg.time_step)
                inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
            active[pitch] = (current_time, current_velocity)
            continue
        if vocab.note_off_base <= t < vocab.note_off_base + 128:
            pitch = t - vocab.note_off_base
            if pitch in active:
                start, vel = active.pop(pitch)
                end = max(current_time, start + cfg.time_step)
                inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
            continue

    # Close any lingering notes
    for pitch, (start, vel) in active.items():
        end = start + max(cfg.time_step, 0.1)
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))

    pm.instruments.append(inst)
    return pm

def _maestro_write_visuals(pm, out_base_path, cfg):
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        raise ImportError("matplotlib is required for Maestro plots.") from exc

    if not pm.instruments or not pm.instruments[0].notes:
        return None

    end_time = pm.get_end_time()
    max_time = min(end_time, 60.0)
    fs = max(1, int(round(1.0 / cfg.time_step)))
    max_frames = max(1, int(max_time * fs))

    roll = pm.get_piano_roll(fs=fs)
    roll = roll[:, :max_frames]

    pitch_min = 21
    pitch_max = 108
    roll = roll[pitch_min : pitch_max + 1]

    times = np.linspace(0, max_time, roll.shape[1], endpoint=False)
    density = roll.sum(axis=0)

    pitches = []
    for inst in pm.instruments:
        for note in inst.notes:
            if note.start <= max_time:
                pitches.append(note.pitch)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1, 1]})

    axes[0].imshow(
        roll,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0, max_time, pitch_min, pitch_max + 1],
    )
    axes[0].set_ylabel("MIDI pitch")
    axes[0].set_title("Piano roll (velocities)")

    axes[1].plot(times, density)
    axes[1].set_ylabel("Velocity sum")
    axes[1].set_title("Note density")

    axes[2].hist(pitches, bins=range(0, 129), color="#4c78a8")
    axes[2].set_xlabel("MIDI pitch")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Pitch histogram")

    fig.tight_layout()
    out_path = f"{out_base_path}_plot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def _maestro_generate_sample(model, model_type, data, args, device):
    cfg = MidiTokenizerConfig()
    vocab = build_vocab(cfg)

    if len(data) < 10:
        return None

    use_cudagraphs = device == "cuda"
    prompt_len = min(128, args.block_size)
    if use_cudagraphs:
        if len(data) < args.block_size + 1:
            use_cudagraphs = False
        else:
            prompt_len = args.block_size
    rng = np.random.default_rng(0)
    max_start = max(1, len(data) - prompt_len - 1)
    start_idx = int(rng.integers(0, max_start))
    prompt = data[start_idx : start_idx + prompt_len].astype(np.int64).tolist()

    max_gen_tokens = 2048
    temperature = 1.0
    top_k = 50
    generator = torch.Generator(device=device)
    generator.manual_seed(0)

    logits_fn = None
    if use_cudagraphs:
        try:
            static_idx = torch.zeros((1, args.block_size), device=device, dtype=torch.long)

            def _forward():
                if model_type == "precision":
                    logits, _ = model(static_idx, return_aux=False, return_full_states=False)
                else:
                    logits, _ = model(static_idx)
                return logits

            # Warmup
            for _ in range(3):
                _forward()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_logits = _forward()

            def _graph_logits(idx_tensor):
                static_idx.copy_(idx_tensor)
                graph.replay()
                return static_logits[:, -1, :]

            logits_fn = _graph_logits
            print("[Maestro] Using CUDA graphs for generation.", file=sys.stderr)
        except Exception as exc:
            logits_fn = None
            use_cudagraphs = False
            print(f"[Maestro] CUDA graph init failed, falling back: {exc}", file=sys.stderr)

    seq = list(prompt)
    eos_logged = False
    for i in range(max_gen_tokens):
        ctx = seq[-args.block_size:]
        idx = torch.tensor(ctx, dtype=torch.long, device=device).unsqueeze(0)
        if logits_fn is not None:
            logits = logits_fn(idx)
        else:
            logits = _model_next_logits(model, model_type, idx, args.block_size, args.force_r)
        next_tok = _sample_next_token(logits, temperature, top_k, generator)
        seq.append(int(next_tok))
        if i == 0 or (i + 1) % 25 == 0 or next_tok == vocab.eos_token:
            _print_progress("[Maestro] Generating MIDI", i + 1, max_gen_tokens)
        if next_tok == vocab.eos_token and not eos_logged:
            eos_logged = True
            print(f"\n[Maestro] EOS emitted at token {i + 1}; continuing generation.", file=sys.stderr)
    sys.stderr.write("\n")

    generated = seq[prompt_len:]
    if not generated:
        generated = seq

    pm = _maestro_tokens_to_midi(generated, cfg, vocab)
    out_dir = paths.OUTPUT_DIR / "maestro_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = out_dir / f"{args.model_type}_{args.dataset}_sample_{ts}.mid"
    pm.write(str(out_path))
    plot_path = None
    try:
        plot_path = _maestro_write_visuals(pm, str(out_path).rsplit(".", 1)[0], cfg)
    except Exception as exc:
        print(f"[Maestro] Plot generation failed: {exc}", file=sys.stderr)
    return str(out_path), plot_path

def _model_next_logits(model, model_type, idx, max_seq_len, force_r):
    if idx.size(1) > max_seq_len:
        idx = idx[:, -max_seq_len:]
    if model_type == "precision":
        logits, _ = model(idx, return_aux=False, return_full_states=False)
    else:
        logits, _ = model(idx)
    return logits[:, -1, :]

def _arc2_generate_grid(model, model_type, prefix_tokens, args, device, generator, temperature, top_k):
    context = torch.tensor(prefix_tokens, dtype=torch.long, device=device).unsqueeze(0)

    logits = _model_next_logits(model, model_type, context, args.block_size, args.force_r)
    h = _sample_next_token(logits, temperature, top_k, generator)
    if h <= 0 or h > args.arc_max_grid:
        return None
    context = torch.cat([context, torch.tensor([[h]], device=device)], dim=1)

    logits = _model_next_logits(model, model_type, context, args.block_size, args.force_r)
    w = _sample_next_token(logits, temperature, top_k, generator)
    if w <= 0 or w > args.arc_max_grid:
        return None
    context = torch.cat([context, torch.tensor([[w]], device=device)], dim=1)

    cells = []
    total = h * w
    for _ in range(total):
        logits = _model_next_logits(model, model_type, context, args.block_size, args.force_r)
        tok = _sample_next_token(logits, temperature, top_k, generator)
        if tok < 0 or tok > 9:
            return None
        cells.append(tok)
        context = torch.cat([context, torch.tensor([[tok]], device=device)], dim=1)

    return np.array(cells, dtype=np.int64).reshape(h, w)

def _arc2_evaluate_from_tasks(model, model_type, tasks, args, device):
    if not tasks:
        return {
            "arc_score": 0.0,
            "arc_solved": 0,
            "arc_total": 0,
            "error": "No ARC2 tasks parsed",
        }

    solved = 0
    total = 0

    special = _arc2_special_tokens(args.vocab_size)

    for task_idx, task in enumerate(tasks):
        task_total = 0
        task_solved = 0
        for pair_idx, pair in enumerate(task["test"]):
            total += 1
            task_total += 1
            test_inp, gt = pair
            prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)

            matched = False
            for attempt in range(args.arc_attempts):
                if attempt == 0:
                    temperature = 0.0
                    top_k = 0
                else:
                    temperature = args.arc_temperature
                    top_k = args.arc_topk

                generator = torch.Generator(device=device)
                generator.manual_seed(args.arc_seed + task_idx * 1000 + pair_idx * 10 + attempt)

                pred = _arc2_generate_grid(
                    model,
                    model_type,
                    prefix,
                    args,
                    device,
                    generator,
                    temperature,
                    top_k,
                )
                if pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt):
                    matched = True
                    break

            if matched:
                solved += 1
                task_solved += 1

        print(
            f"[ARC-Eval] Task {task_idx + 1}/{len(tasks)} | "
            f"TaskSolved {task_solved}/{task_total} | "
            f"Overall {solved}/{total}",
            file=sys.stderr
        )

    return {
        "arc_score": float(solved / max(total, 1)),
        "arc_solved": int(solved),
        "arc_total": int(total),
    }

def _arc2_evaluate(model, model_type, data, args, device):
    tasks = _arc2_parse_tasks(
        data,
        vocab_size=args.vocab_size,
        max_cells=args.arc_max_grid * args.arc_max_grid,
        max_tasks=args.arc_max_tasks,
    )
    return _arc2_evaluate_from_tasks(model, model_type, tasks, args, device)

def evaluate(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    eval_total_start = time.perf_counter()
    
    # Load Model
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model_type}_best.pt")
    if not os.path.exists(ckpt_path):
        print(json.dumps({"error": f"Checkpoint not found: {ckpt_path}"}))
        return
    ckpt_sha256 = _sha256_file(ckpt_path)
    baseline_hash_match = None
    baseline_hash_expected = None
    if args.baseline_manifest is not None and os.path.exists(args.baseline_manifest):
        try:
            with open(args.baseline_manifest, "r", encoding="utf-8-sig") as f:
                manifest = json.load(f)
            entry = manifest.get("checkpoints", {}).get(ckpt_path)
            if isinstance(entry, dict):
                baseline_hash_expected = entry.get("sha256")
            elif isinstance(entry, str):
                baseline_hash_expected = entry
            if baseline_hash_expected is not None:
                baseline_hash_match = (baseline_hash_expected == ckpt_sha256)
                if not baseline_hash_match:
                    print(f"[Eval] Warning: checkpoint hash mismatch for {ckpt_path}.", file=sys.stderr)
        except Exception as exc:
            print(f"[Eval] Warning: failed to read baseline manifest ({exc}).", file=sys.stderr)
    raw_state = torch.load(ckpt_path, map_location="cpu")
    state = normalize_state_dict(raw_state)
    if not getattr(args, "_vocab_size_user", False):
        ckpt_vocab = None
        for key in ("transformer.wte.weight", "tok_emb.weight"):
            if key in state:
                ckpt_vocab = int(state[key].shape[0])
                break
        if ckpt_vocab is not None and ckpt_vocab != args.vocab_size:
            print(f"[Eval] Overriding vocab_size={args.vocab_size} with checkpoint vocab_size={ckpt_vocab}.", file=sys.stderr)
            args.vocab_size = ckpt_vocab
    if args.model_type in _PRECISION_HYBRID_TYPES:
        has_td = any(k.startswith("td_module.") for k in state.keys())
        has_router = any(k.startswith("router.") for k in state.keys())
        if has_td and not args.td_enabled:
            args.td_enabled = True
            print("[Eval] Auto-enabled --td_enabled from checkpoint state.", file=sys.stderr)
        if has_router and not args.td_router_on:
            args.td_router_on = True
            print("[Eval] Auto-enabled --td_router_on from checkpoint state.", file=sys.stderr)

    def _apply_pp_overrides(cfg, run_args):
        # Apply tuned defaults for Opportunity if requested
        if run_args.pp_opportunity_tuned and run_args.dataset in (
            "opportunity_val",
            "opportunity_test",
            "opportunity_shifted_val",
            "opportunity_shifted_test",
        ):
            if run_args.pp_beta is None: run_args.pp_beta = 1.05
            if run_args.pp_v0 is None: run_args.pp_v0 = 0.02
            if run_args.pp_alpha is None: run_args.pp_alpha = 8.0
            if run_args.pp_gamma is None: run_args.pp_gamma = 6.0
            if run_args.pp_k_g is None: run_args.pp_k_g = 1.0
            if run_args.pp_lam_M is None: run_args.pp_lam_M = 0.10
            if run_args.pp_lam_V is None: run_args.pp_lam_V = 0.10

        if run_args.pp_alpha is not None: cfg.alpha = run_args.pp_alpha
        if run_args.pp_beta is not None: cfg.beta = run_args.pp_beta
        if run_args.pp_gamma is not None: cfg.gamma = run_args.pp_gamma
        if run_args.pp_v0 is not None: cfg.v0 = run_args.pp_v0
        if run_args.pp_k_g is not None: cfg.k_g = run_args.pp_k_g
        if run_args.pp_lam_M is not None: cfg.lam_M = run_args.pp_lam_M
        if run_args.pp_lam_V is not None: cfg.lam_V = run_args.pp_lam_V
        if run_args.pp_lam_E is not None: cfg.lam_E = run_args.pp_lam_E
        if run_args.pp_eta_R is not None: cfg.eta_R = run_args.pp_eta_R
        if run_args.pp_gate_mode is not None: cfg.gate_mode = run_args.pp_gate_mode
        if run_args.pp_use_delta_e: cfg.use_delta_e = True
        if run_args.pp_delta_e_mode is not None: cfg.delta_e_mode = run_args.pp_delta_e_mode
        if run_args.pp_delta_e_scale is not None: cfg.delta_e_scale = run_args.pp_delta_e_scale

    def _apply_pp_gate_overrides(cfg, run_args):
        if hasattr(cfg, "nll_lam") and run_args.pp_nll_lam is not None:
            cfg.nll_lam = run_args.pp_nll_lam
        if hasattr(cfg, "nll_k_g") and run_args.pp_nll_k_g is not None:
            cfg.nll_k_g = run_args.pp_nll_k_g
        if hasattr(cfg, "nll_delta_e_scale") and run_args.pp_nll_delta_e_scale is not None:
            cfg.nll_delta_e_scale = run_args.pp_nll_delta_e_scale
        if hasattr(cfg, "w_internal") and run_args.pp_hybrid_w_internal is not None:
            cfg.w_internal = run_args.pp_hybrid_w_internal
        if hasattr(cfg, "w_token") and run_args.pp_hybrid_w_token is not None:
            cfg.w_token = run_args.pp_hybrid_w_token
        if hasattr(cfg, "use_true_internal_e") and run_args.pp_hybrid_true_internal:
            cfg.use_true_internal_e = True
        if hasattr(cfg, "per_layer_internal_e") and run_args.pp_hybrid_per_layer_internal:
            cfg.per_layer_internal_e = True
        if hasattr(cfg, "per_sublayer_hybrid_e") and run_args.pp_hybrid_per_sublayer:
            cfg.per_sublayer_hybrid_e = True
        if hasattr(cfg, "decouple_gate_energy") and run_args.pp_hybrid_decouple_gate_energy:
            cfg.decouple_gate_energy = True
        if hasattr(cfg, "hybrid_norm_mode") and run_args.pp_hybrid_norm_mode is not None:
            cfg.hybrid_norm_mode = run_args.pp_hybrid_norm_mode
        if hasattr(cfg, "hybrid_norm_lam") and run_args.pp_hybrid_norm_lam is not None:
            cfg.hybrid_norm_lam = run_args.pp_hybrid_norm_lam
        if hasattr(cfg, "hybrid_norm_eps") and run_args.pp_hybrid_norm_eps is not None:
            cfg.hybrid_norm_eps = run_args.pp_hybrid_norm_eps
        if hasattr(cfg, "one_pass_token_proxy") and run_args.pp_hybrid_one_pass_proxy:
            cfg.one_pass_token_proxy = True
        if hasattr(cfg, "two_pass_nll_alignment") and run_args.pp_hybrid_two_pass_align:
            cfg.two_pass_nll_alignment = True
        if hasattr(cfg, "gate_fuse_mode") and run_args.pp_gate_fuse_mode is not None:
            cfg.gate_fuse_mode = run_args.pp_gate_fuse_mode
        if hasattr(cfg, "td_enabled") and (run_args.td_enabled or run_args.td_router_on):
            cfg.td_enabled = True
        if hasattr(cfg, "td_variant") and run_args.td_variant is not None:
            cfg.td_variant = run_args.td_variant
        if hasattr(cfg, "td_router_on") and run_args.td_router_on:
            cfg.td_router_on = True
        if hasattr(cfg, "w_high") and run_args.pp_hybrid_w_high is not None:
            cfg.w_high = run_args.pp_hybrid_w_high
        if hasattr(cfg, "td_proj_dim") and run_args.td_proj_dim is not None:
            cfg.td_proj_dim = run_args.td_proj_dim
        if hasattr(cfg, "td_event_dim") and run_args.td_event_dim is not None:
            cfg.td_event_dim = run_args.td_event_dim
        if hasattr(cfg, "td_k_step") and run_args.td_k_step is not None:
            cfg.td_k_step = run_args.td_k_step
        if hasattr(cfg, "td_tau_s") and run_args.td_tau_s is not None:
            cfg.td_tau_s = run_args.td_tau_s
        if hasattr(cfg, "td_tau_td") and run_args.td_tau_td is not None:
            cfg.td_tau_td = run_args.td_tau_td
        if hasattr(cfg, "td_baseline_lam") and run_args.td_baseline_lam is not None:
            cfg.td_baseline_lam = run_args.td_baseline_lam
        if hasattr(cfg, "td_a") and run_args.td_a is not None:
            cfg.td_a = run_args.td_a
        if hasattr(cfg, "td_b") and run_args.td_b is not None:
            cfg.td_b = run_args.td_b
        if hasattr(cfg, "td_w1") and run_args.td_w1 is not None:
            cfg.td_w1 = run_args.td_w1
        if hasattr(cfg, "td_w2") and run_args.td_w2 is not None:
            cfg.td_w2 = run_args.td_w2
        if hasattr(cfg, "td_w4") and run_args.td_w4 is not None:
            cfg.td_w4 = run_args.td_w4
        if hasattr(cfg, "td_mlp_hidden") and run_args.td_mlp_hidden is not None:
            cfg.td_mlp_hidden = run_args.td_mlp_hidden
        if hasattr(cfg, "td_regime_temp") and run_args.td_regime_temp is not None:
            cfg.td_regime_temp = run_args.td_regime_temp
        if hasattr(cfg, "td_cp_target_rate") and run_args.td_cp_target_rate is not None:
            cfg.td_cp_target_rate = run_args.td_cp_target_rate
        if hasattr(cfg, "td_loss_w_usage") and run_args.td_loss_w_usage is not None:
            cfg.td_loss_w_usage = run_args.td_loss_w_usage
        if hasattr(cfg, "td_loss_w_conf") and run_args.td_loss_w_conf is not None:
            cfg.td_loss_w_conf = run_args.td_loss_w_conf
        if hasattr(cfg, "td_loss_w_skill") and run_args.td_loss_w_skill is not None:
            cfg.td_loss_w_skill = run_args.td_loss_w_skill
        if hasattr(cfg, "td_loss_w_cp") and run_args.td_loss_w_cp is not None:
            cfg.td_loss_w_cp = run_args.td_loss_w_cp
        if hasattr(cfg, "td_skill_margin") and run_args.td_skill_margin is not None:
            cfg.td_skill_margin = run_args.td_skill_margin
        if hasattr(cfg, "td_skill_gamma") and run_args.td_skill_gamma is not None:
            cfg.td_skill_gamma = run_args.td_skill_gamma
        if hasattr(cfg, "td_w_cp") and run_args.td_w_cp is not None:
            cfg.td_w_cp = run_args.td_w_cp
        if hasattr(cfg, "td_detach_h") and run_args.td_no_detach_h:
            cfg.td_detach_h = False
        if hasattr(cfg, "td_loss_w_pred"):
            if run_args.td_loss_w_pred is not None:
                cfg.td_loss_w_pred = run_args.td_loss_w_pred
            elif run_args.td_loss_w_mhp is not None:
                cfg.td_loss_w_pred = run_args.td_loss_w_mhp
        if hasattr(cfg, "td_loss_w_mhp") and run_args.td_loss_w_mhp is not None:
            cfg.td_loss_w_mhp = run_args.td_loss_w_mhp
        if hasattr(cfg, "td_loss_w_stability") and run_args.td_loss_w_stability is not None:
            cfg.td_loss_w_stability = run_args.td_loss_w_stability
        if hasattr(cfg, "td_loss_w_ebs") and run_args.td_loss_w_ebs is not None:
            cfg.td_loss_w_ebs = run_args.td_loss_w_ebs
        if hasattr(cfg, "td_loss_min_events") and run_args.td_loss_min_events is not None:
            cfg.td_loss_min_events = run_args.td_loss_min_events
        if hasattr(cfg, "td_pred_logvar_min") and run_args.td_pred_logvar_min is not None:
            cfg.td_pred_logvar_min = run_args.td_pred_logvar_min
        if hasattr(cfg, "td_pred_logvar_max") and run_args.td_pred_logvar_max is not None:
            cfg.td_pred_logvar_max = run_args.td_pred_logvar_max
        if hasattr(cfg, "td_scale") and run_args.td_scale is not None:
            cfg.td_scale = run_args.td_scale
        if hasattr(cfg, "td_norm_mode") and run_args.td_norm_mode is not None:
            cfg.td_norm_mode = run_args.td_norm_mode
        if hasattr(cfg, "td_norm_lam") and run_args.td_norm_lam is not None:
            cfg.td_norm_lam = run_args.td_norm_lam
        if hasattr(cfg, "td_norm_eps") and run_args.td_norm_eps is not None:
            cfg.td_norm_eps = run_args.td_norm_eps
        if hasattr(cfg, "td_router_hidden") and run_args.td_router_hidden is not None:
            cfg.td_router_hidden = run_args.td_router_hidden
        if hasattr(cfg, "td_router_temperature") and run_args.router_temperature is not None:
            cfg.td_router_temperature = run_args.router_temperature
        if hasattr(cfg, "router_token_guard_on") and run_args.router_token_guard_on:
            cfg.router_token_guard_on = True
        if hasattr(cfg, "router_token_guard_lam") and run_args.router_token_guard_lam is not None:
            cfg.router_token_guard_lam = run_args.router_token_guard_lam
        if hasattr(cfg, "router_token_guard_k") and run_args.router_token_guard_k is not None:
            cfg.router_token_guard_k = run_args.router_token_guard_k
        if hasattr(cfg, "router_token_guard_offset") and run_args.router_token_guard_offset is not None:
            cfg.router_token_guard_offset = run_args.router_token_guard_offset
        if hasattr(cfg, "router_token_guard_internal_w") and run_args.router_token_guard_internal_w is not None:
            cfg.router_token_guard_internal_w = run_args.router_token_guard_internal_w
        if hasattr(cfg, "router_token_guard_cp_w") and run_args.router_token_guard_cp_w is not None:
            cfg.router_token_guard_cp_w = run_args.router_token_guard_cp_w
        if hasattr(cfg, "router_token_guard_td_w") and run_args.router_token_guard_td_w is not None:
            cfg.router_token_guard_td_w = run_args.router_token_guard_td_w

    def _apply_energy_overrides(cfg, run_args):
        if run_args.energy_cross_layer_disagree or run_args.energy_state_transition_pred or run_args.energy_attention_retrieval_anomaly:
            raise ValueError("Requested energy source not implemented yet.")
        if run_args.energy_internal_mismatch and run_args.energy_token_nll_dev:
            raise ValueError("energy_internal_mismatch and energy_token_nll_dev are mutually exclusive.")
        if run_args.energy_token_nll_dev:
            cfg.use_delta_e = True
            cfg.delta_e_mode = "nll_diff"
        if run_args.energy_internal_mismatch:
            cfg.use_delta_e = False
        if run_args.energy_norm is not None:
            cfg.energy_norm = run_args.energy_norm
            cfg.energy_norm_lam = run_args.energy_norm_lam
            cfg.energy_norm_eps = run_args.energy_norm_eps
        if run_args.energy_clip is not None:
            cfg.energy_clip = run_args.energy_clip
        if run_args.energy_context_baseline != "off":
            raise ValueError("energy_context_baseline not implemented yet.")
        if run_args.energy_persistence_filters != "off":
            cfg.energy_persistence_filters = run_args.energy_persistence_filters
            cfg.energy_persistence_lam = run_args.energy_persistence_lam
        if run_args.energy_mix not in ("none", "linear", "router_softmax"):
            raise ValueError("energy_mix mode not implemented yet.")
        if run_args.energy_mix == "router_softmax" and hasattr(cfg, "td_router_on"):
            cfg.td_router_on = True
            cfg.td_enabled = True
        if run_args.router_inputs:
            raise ValueError("router_inputs not implemented yet.")
        if run_args.router_hysteresis != "off" or run_args.router_min_dwell_steps != 0:
            raise ValueError("router_hysteresis/min_dwell not implemented yet.")
        if run_args.ctrl_target != "K_only" or run_args.ctrl_policy != "single_mode":
            raise ValueError("Control target/policy options not implemented yet.")
        if run_args.ctrl_gate_injection != "indirect_R_only":
            if hasattr(cfg, "gate_fuse_mode"):
                if run_args.ctrl_gate_injection == "direct_K":
                    cfg.gate_fuse_mode = "k"
                elif run_args.ctrl_gate_injection == "both":
                    cfg.gate_fuse_mode = "fusion"
        if run_args.ctrl_sublayer_select != "off":
            if run_args.ctrl_sublayer_select == "per_sublayer" and hasattr(cfg, "per_sublayer_hybrid_e"):
                cfg.per_sublayer_hybrid_e = True
            else:
                raise ValueError("ctrl_sublayer_select option not implemented for this model.")
        if run_args.ctrl_update_saturation != "off":
            raise ValueError("ctrl_update_saturation not implemented yet.")
        if run_args.ctrl_K_slew_limit is not None:
            cfg.ctrl_K_slew_limit = run_args.ctrl_K_slew_limit
        if run_args.ctrl_K_bounds is not None:
            parts = [p.strip() for p in run_args.ctrl_K_bounds.split(",")]
            if len(parts) != 2:
                raise ValueError("ctrl_K_bounds must be 'min,max'")
            cfg.ctrl_K_min = float(parts[0])
            cfg.ctrl_K_max = float(parts[1])
        if run_args.ctrl_warmup_steps:
            cfg.ctrl_warmup_steps = int(run_args.ctrl_warmup_steps)
        if hasattr(cfg, "control_scan_block_size") and run_args.pp_control_scan_block_size is not None:
            cfg.control_scan_block_size = max(4, int(run_args.pp_control_scan_block_size))

    def _apply_semantic_overrides(cfg, run_args):
        if not hasattr(cfg, "semantic_probe_enable"):
            return
        if run_args.sem_basis_rank is not None:
            cfg.semantic_basis_rank = int(run_args.sem_basis_rank)
        if run_args.sem_k_alpha is not None:
            cfg.semantic_k_alpha = float(run_args.sem_k_alpha)
        if run_args.sem_probe_layers is not None:
            cfg.semantic_probe_layers = str(run_args.sem_probe_layers)
        if run_args.sem_probe_delta is not None:
            cfg.semantic_probe_delta = float(run_args.sem_probe_delta)
        if run_args.sem_probe_interval is not None:
            cfg.semantic_probe_interval = max(1, int(run_args.sem_probe_interval))
        if run_args.sem_probe_leverage_q is not None:
            cfg.semantic_probe_leverage_q = float(run_args.sem_probe_leverage_q)
        if run_args.sem_probe_batch_size is not None:
            cfg.semantic_probe_batch_size = max(0, int(run_args.sem_probe_batch_size))
        if run_args.sem_slope_tau is not None:
            cfg.semantic_slope_tau = float(run_args.sem_slope_tau)
        if run_args.sem_slope_step_clip is not None:
            cfg.semantic_slope_step_clip = float(run_args.sem_slope_step_clip)
        if run_args.sem_objective_mode is not None:
            cfg.semantic_objective_mode = str(run_args.sem_objective_mode)
        if run_args.sem_probe_kl_lam is not None:
            cfg.semantic_probe_kl_lam = float(run_args.sem_probe_kl_lam)
        if run_args.sem_probe_disable:
            cfg.semantic_probe_enable = False
        if run_args.sem_component_only:
            cfg.semantic_component_only = True
        if run_args.sem_component_all:
            cfg.semantic_component_only = False
        if run_args.sem_rest_enable:
            cfg.semantic_rest_enable = True
        if run_args.sem_rest_disable:
            cfg.semantic_rest_enable = False
        if run_args.sem_rest_k_alpha is not None:
            cfg.semantic_rest_k_alpha = float(run_args.sem_rest_k_alpha)
        if run_args.sem_rest_band is not None:
            cfg.semantic_rest_band = float(run_args.sem_rest_band)

    # Helper to load correct config
    def get_model(model_type, vocab_size, max_seq_len, n_layers, n_heads, d_model, use_normal_precision, run_args):
        if model_type == 'standard':
            config = StandardConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model
            )
            return StandardTransformer(config)
        elif model_type == 'standard_plus':
            config = StandardPlusConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model
            )
            return StandardPlusTransformer(config)
        elif model_type == 'precision':
            if use_normal_precision:
                from src.models.precision_transformer import PPTransformerLM, PPConfig
            else:
                PPTransformerLM, PPConfig = PPTransformerLM_Internal, PPConfig_Internal
            # Enable plasticity if TTT is on (rank 4 default for TTT)
            config = PPConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
            )
            _apply_pp_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            return PPTransformerLM(config)
        elif model_type == 'precision_semantic':
            config = PPSemanticConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
            )
            _apply_pp_overrides(config, run_args)
            _apply_pp_gate_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            _apply_semantic_overrides(config, run_args)
            return PPTransformerLMSemantic(config)
        elif model_type == 'precision_token':
            from src.models.precision_transformer_token_gate import PPTransformerLMTokenGate, PPTokenGateConfig
            config = PPTokenGateConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
            )
            _apply_pp_overrides(config, run_args)
            _apply_pp_gate_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            return PPTransformerLMTokenGate(config)
        elif model_type == 'precision_hybrid':
            from src.models.precision_transformer_hybrid_gate import PPTransformerLMHybridGate, PPHybridGateConfig
            config = PPHybridGateConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
            )
            _apply_pp_overrides(config, run_args)
            _apply_pp_gate_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            return PPTransformerLMHybridGate(config)
        elif model_type == 'precision_hybrid_memory':
            from src.models.precision_transformer_hybrid_gate_memory import PPTransformerLMHybridGateMemory, PPHybridGateMemoryConfig
            n_mem = int(getattr(run_args, 'n_memory_tokens', 4))
            config = PPHybridGateMemoryConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
                n_memory_tokens=n_mem,
            )
            _apply_pp_overrides(config, run_args)
            _apply_pp_gate_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            return PPTransformerLMHybridGateMemory(config)
        elif model_type == 'precision_hybrid_multistep':
            from src.models.precision_transformer_hybrid_gate_multistep import PPTransformerLMHybridGateMultistep, PPHybridGateMultistepConfig
            ms_w = float(getattr(run_args, 'multistep_aux_weight', 0.1))
            config = PPHybridGateMultistepConfig(
                vocab_size=vocab_size, max_seq_len=max_seq_len,
                n_layers=n_layers, n_heads=n_heads, d_model=d_model,
                multistep_aux_weight=ms_w,
            )
            _apply_pp_overrides(config, run_args)
            _apply_pp_gate_overrides(config, run_args)
            _apply_energy_overrides(config, run_args)
            return PPTransformerLMHybridGateMultistep(config)
        return None

    model = get_model(args.model_type, args.vocab_size, args.block_size, args.n_layers, args.n_heads, args.d_model, args.use_normal_precision, args)

    # Detect precision-model forward capabilities (stateful vs stateless)
    supports_state_in = False
    supports_return_state = False
    supports_force_r = False
    if args.model_type == 'precision':
        try:
            sig = inspect.signature(model.forward)
            supports_state_in = "state_in" in sig.parameters
            supports_return_state = "return_state" in sig.parameters
            supports_force_r = "force_r_value" in sig.parameters
        except (TypeError, ValueError):
            pass

    def _detach_state(obj):
        if torch.is_tensor(obj):
            return obj.detach()
        if isinstance(obj, tuple):
            return tuple(_detach_state(v) for v in obj)
        if isinstance(obj, list):
            return [_detach_state(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _detach_state(v) for k, v in obj.items()}
        return obj
    state = remap_state_dict_for_model(state, model)
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        print(f"Warning: strict loading failed ({str(e)}). Loading with strict=False.")
        model.load_state_dict(state, strict=False)

    model.to(device)
    if args.compile:
        if hasattr(torch, "compile"):
            if os.name == 'nt':
                try:
                    import torch._inductor.codecache as _codecache
                    import threading
                    from pathlib import Path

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
                            os.replace(str(tmp_path), str(path))  # atomic on Windows
                        except OSError:
                            try:
                                tmp_path.unlink(missing_ok=True)
                            except OSError:
                                pass

                    _codecache.write_atomic = _write_atomic_win
                    print("Applied Windows file-locking fix for torch.compile.")
                except Exception as e:
                    print(f"Warning: Could not apply Windows compile fix: {e}")
            if args.model_type in _PRECISION_HYBRID_TYPES:
                if hasattr(model, "base"):
                    try:
                        print(
                            "Compiling hybrid base core with torch.compile(mode='max-autotune-no-cudagraphs'). "
                            "Skipping wrapper/TD compile to avoid graph-fragment stalls."
                        )
                        model.base = torch.compile(model.base, mode="max-autotune-no-cudagraphs")
                    except Exception as e:
                        print(
                            "Warning: hybrid base-core compile failed; falling back to fused control-scan only. "
                            f"Reason: {e}"
                        )
                else:
                    print(
                        "Skipping full-model torch.compile for hybrid TD variants. "
                        "Using fused control-scan kernel only to avoid multi-graph recompilation stalls."
                    )
            elif args.model_type == "precision_semantic":
                if hasattr(model, "base"):
                    try:
                        print(
                            "Compiling semantic base core with torch.compile(mode='max-autotune-no-cudagraphs'). "
                            "Keeping semantic controller wrapper eager to avoid graph-fragment/recompile stalls."
                        )
                        model.base = torch.compile(model.base, mode="max-autotune-no-cudagraphs")
                    except Exception as e:
                        print(
                            "Warning: semantic base-core compile failed; running eager wrapper+base. "
                            f"Reason: {e}"
                        )
                else:
                    print(
                        "Skipping full-model torch.compile for precision_semantic wrapper. "
                        "Using eager semantic controller path."
                    )
            else:
                print("Compiling model with torch.compile (control scan is compiler-disabled).")
                model = torch.compile(model)
        else:
            print("torch.compile not available; running without compilation.")
    model.eval()
    
    if (args.arc_eval or args.dataset == "arc2") and args.block_size < ARC2_MAX_TASK_TOKENS:
        raise ValueError(f"ARC2 requires block_size >= {ARC2_MAX_TASK_TOKENS} (got {args.block_size}).")

    if args.arc_eval or args.dataset == "arc2":
        if args.arc_eval_from_data:
            data_path = os.path.join(args.data_dir, args.data_file)
            if not os.path.exists(data_path):
                print(json.dumps({"error": f"Data file not found: {data_path}"}))
                return
            data = np.memmap(data_path, dtype=np.uint16, mode='r')
            arc_results = _arc2_evaluate(model, args.model_type, data, args, device)
        else:
            max_tasks = args.arc_max_tasks if args.arc_max_tasks > 0 else 100
            tasks = []
            import random as _arc_rand
            _arc_rand.seed(args.arc_seed)
            np.random.seed(args.arc_seed)
            gen = _arc2_task_generator(args.vocab_size, max_task_tokens=ARC2_MAX_TASK_TOKENS)
            for _ in range(max_tasks):
                task_tokens = next(gen)
                parsed = _arc2_parse_tasks(task_tokens, args.vocab_size, args.arc_max_grid * args.arc_max_grid, max_tasks=1)
                if parsed:
                    tasks.extend(parsed)
            if tasks:
                arc_results = _arc2_evaluate_from_tasks(model, args.model_type, tasks, args, device)
            else:
                arc_results = {"arc_score": 0.0, "arc_solved": 0, "arc_total": 0, "error": "No ARC2 tasks generated"}
        arc_results.update({
            "model_type": args.model_type,
            "dataset": args.data_file,
        })
        print("JSON_START")
        print(json.dumps(arc_results))
        print("JSON_END")
        return

    # Load Data
    data_path = os.path.join(args.data_dir, args.data_file)
    if not os.path.exists(data_path):
        print(json.dumps({"error": f"Data file not found: {data_path}"}))
        return
    dataset_alias = _label_dataset_alias(args)
    if dataset_alias in ("paper_synthetic_shifted", "synthetic_shifted_tokens"):
        print(f"[Eval] Dataset alias pinned: {dataset_alias} ({data_path})", file=sys.stderr)
        
    data = np.memmap(data_path, dtype=np.uint16, mode='r')

    # Load Labels if present
    labels = None
    mask = None
    
    # Try to find corresponding labels
    label_path = data_path.replace('.bin', '_labels.npy')
    mask_path = data_path.replace('.bin', '_mask.npy')
    
    if os.path.exists(label_path):
        labels = np.load(label_path)
    if os.path.exists(mask_path):
        mask = np.load(mask_path)
    
    if args.fast_eval:
        # Fast mode is for throughput/loss only; disable label/mask-derived diagnostics.
        labels = None
        mask = None

    # Metrics Storage
    total_loss = 0.0
    steps = 0
    max_steps = max(1, int(args.max_steps))
    batch_size = max(1, int(args.eval_batch_size)) if args.fast_eval else 1
    step_time_total_sec = 0.0
    step_time_last_sec = float("nan")
    
    # Analysis Storage
    all_nll = []
    
    # Uncertainty/Change signals
    # Precision: z2, c, R
    # Standard: Entropy (H)
    all_signal_uncertainty = [] # z2 or H
    all_signal_change = [] # c or H
    all_R = [] # R (Precision only)
    all_P = [] # P (Precision only)
    all_K = [] # K (Precision only)
    all_G = [] # Gate (Precision only, if available)
    all_mode = [] # Router mode timeline if present
    all_td = []
    all_ebs = []
    all_mhp = []
    all_pred_h1 = []
    all_pred_h2 = []
    all_pred_h4 = []
    all_qent = []
    all_td_cp = []
    all_w_low = []
    all_w_high = []
    all_w_tok = []
    all_semantic_meaning = []
    semantic_scalar_series = {}
    
    all_labels = []
    all_mask = []
    
    # Position-wise loss accumulator
    pos_loss_acc = torch.zeros(args.block_size, device=device)
    pos_counts = torch.zeros(args.block_size, device=device)
    
    # Initialize separate plasticity for TTT if enabled


    state = None # Initialize state for stateful models
    graph_logits = _maybe_build_eval_cudagraph(
        model,
        args.model_type,
        device,
        args.block_size,
        batch_size=batch_size,
        precision_fast=args.fast_eval,
        allow_semantic_cudagraph=(
            args.model_type == "precision_semantic"
            and args.fast_eval
            and bool(args.sem_probe_disable)
        ),
    )
    
    # Optional: NLL-based gate for precision
    use_nll_gate = (not args.fast_eval) and args.model_type == "precision" and args.pp_delta_e_mode == "nll_diff"

    if use_nll_gate:
        from src.models.pp_gate_nll import NLLGateConfig, build_nll_gate
        nll_gate_cfg = NLLGateConfig(lam_delta=0.05, k_g=1.0, delta_e_scale=1.0)

    def _collect_semantic_scalars(aux_dict):
        if args.model_type != "precision_semantic":
            return
        for k, v in aux_dict.items():
            if not str(k).startswith("semantic_"):
                continue
            val = None
            if torch.is_tensor(v):
                if v.numel() == 1:
                    val = float(v.detach().item())
            else:
                try:
                    val = float(v)
                except Exception:
                    val = None
            if val is None:
                continue
            semantic_scalar_series.setdefault(str(k), []).append(val)

    for i in range(max_steps):
        step_start_time = time.perf_counter()
        # Sequential chunks. In fast mode, process several blocks per step.
        start_idx = i * batch_size * args.block_size
        if start_idx + ((batch_size + 1) * args.block_size) >= len(data):
            break
        starts = list(range(start_idx, start_idx + batch_size * args.block_size, args.block_size))

        x = torch.stack(
            [torch.from_numpy((data[s:s+args.block_size]).astype(np.int64)) for s in starts]
        ).to(device)
        y = torch.stack(
            [torch.from_numpy((data[s+1:s+1+args.block_size]).astype(np.int64)) for s in starts]
        ).to(device)
        
        aux = {}
        
        # Inference (No Gradients)
        with torch.no_grad():
            if args.model_type in _PRECISION_ALL_TYPES:
                if args.fast_eval:
                    if graph_logits is not None and (
                        args.model_type != "precision_semantic"
                        or bool(args.sem_probe_disable)
                    ):
                        logits = graph_logits(x)
                        aux = {}
                    else:
                        if args.model_type in _PRECISION_HYBRID_TYPES:
                            logits, _ = model(
                                x,
                                return_aux=False,
                                return_full_states=False,
                                return_td_loss=False,
                            )
                            aux = {}
                        elif args.model_type == "precision_semantic":
                            logits, aux = model(x, return_aux=True, return_full_states=False)
                        else:
                            logits, _ = model(x, return_aux=False, return_full_states=False)
                            aux = {}
                elif use_nll_gate:
                    # First pass: get logits for NLL-based gate
                    out = model(x, return_aux=True, return_full_states=True)
                    if isinstance(out, tuple) and len(out) == 3:
                        logits_first, aux_first, _ = out
                    else:
                        logits_first, aux_first = out
                    # Build NLL sequence for gate
                    logp = F.log_softmax(logits_first, dim=-1)
                    nll = -logp.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)  # [B,T]
                    nll_seq = nll.unsqueeze(-1)
                    G_seq, delta_e_seq = build_nll_gate(nll_seq, nll_gate_cfg)
                    # Second pass: use NLL gate + delta_e_seq
                    logits, aux_out = model(
                        x,
                        return_aux=True,
                        return_full_states=True,
                        gate_override=G_seq,
                        delta_e_override=delta_e_seq,
                    )
                    aux = aux_out
                else:
                    forward_kwargs = {"return_aux": True, "return_full_states": True}
                    if supports_state_in:
                        forward_kwargs["state_in"] = state
                    if supports_force_r and args.force_r is not None:
                        forward_kwargs["force_r_value"] = args.force_r
                    if supports_return_state:
                        forward_kwargs["return_state"] = True

                    out = model(x, **forward_kwargs)
                    if supports_return_state:
                        logits, aux_out, state_out = out
                    else:
                        logits, aux_out = out
                        state_out = None

                    aux = aux_out
                    state = _detach_state(state_out) if state_out is not None else None
            else:
                if graph_logits is not None:
                    logits = graph_logits(x)
                else:
                    logits, _ = model(x)
                # Compute Entropy for Standard as baseline signal
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                entropy = -(probs * log_probs).sum(dim=-1) # (B, T)
                aux['entropy'] = entropy
            
            # Compute loss per token (B, T)
            B, T, V = logits.shape
            
            # Efficient per-token loss
            loss_flat = F.cross_entropy(logits.view(-1, V), y.view(-1), reduction='none') # (B*T)
            loss_t = loss_flat.view(B, T)
            step_loss = loss_t.mean().item()
            
            # Accumulate
            pos_loss_acc += loss_t.sum(dim=0)
            pos_counts += B
            
            total_loss += step_loss
            steps += 1

            
            # Analysis Collection
            # NLL
            all_nll.append(loss_t.cpu().numpy().flatten())

            if args.fast_eval:
                if args.model_type == "precision_semantic":
                    sem_score = aux.get("semantic_meaning_score")
                    if sem_score is not None:
                        if torch.is_tensor(sem_score):
                            all_semantic_meaning.append(float(sem_score.detach().mean().item()))
                        else:
                            all_semantic_meaning.append(float(sem_score))
                    _collect_semantic_scalars(aux)
            elif args.model_type in _PRECISION_ALL_TYPES:
                # Precision Signals
                z2 = aux.get('layer0_attn_z2', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                c_val = aux.get('layer0_attn_c', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                # Correct key for R is 'layer0_attn_R_minus' (or R_plus). Using R_minus (prior) is safer.
                R_val = aux.get('layer0_attn_R_minus', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                
                # Get P and K (needed for UEC and Gain Ratio)
                P_val = aux.get('layer0_attn_P', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                K_val = aux.get('layer0_attn_K', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                G_val = aux.get('layer0_G', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                
                all_signal_uncertainty.append(z2)
                all_signal_change.append(c_val)
                all_R.append(R_val)
                all_P.append(P_val)
                all_K.append(K_val)
                all_G.append(G_val)
                sem_score = aux.get("semantic_meaning_score")
                if sem_score is not None:
                    if torch.is_tensor(sem_score):
                        all_semantic_meaning.append(float(sem_score.detach().mean().item()))
                    else:
                        all_semantic_meaning.append(float(sem_score))
                if args.model_type == "precision_semantic":
                    _collect_semantic_scalars(aux)
                td_val = aux.get('td')
                ebs_val = aux.get('td_ebs')
                mhp_val = aux.get('td_mhp')
                pred_h1_val = aux.get('td_pred_nll_h1')
                pred_h2_val = aux.get('td_pred_nll_h2')
                pred_h4_val = aux.get('td_pred_nll_h4')
                qent_val = aux.get('td_q_entropy')
                cp_val = aux.get('td_cp_prob')
                if td_val is not None:
                    all_td.append(td_val.detach().cpu().numpy().flatten())
                if ebs_val is not None:
                    all_ebs.append(ebs_val.detach().cpu().numpy().flatten())
                if mhp_val is not None:
                    all_mhp.append(mhp_val.detach().cpu().numpy().flatten())
                if pred_h1_val is not None:
                    all_pred_h1.append(pred_h1_val.detach().cpu().numpy().flatten())
                if pred_h2_val is not None:
                    all_pred_h2.append(pred_h2_val.detach().cpu().numpy().flatten())
                if pred_h4_val is not None:
                    all_pred_h4.append(pred_h4_val.detach().cpu().numpy().flatten())
                if qent_val is not None:
                    all_qent.append(qent_val.detach().cpu().numpy().flatten())
                if cp_val is not None:
                    all_td_cp.append(cp_val.detach().cpu().numpy().flatten())
                w_low = aux.get('router_w_low')
                w_high = aux.get('router_w_high')
                w_tok = aux.get('router_w_tok')
                if w_low is not None:
                    all_w_low.append(w_low.detach().cpu().numpy().flatten())
                if w_high is not None:
                    all_w_high.append(w_high.detach().cpu().numpy().flatten())
                if w_tok is not None:
                    all_w_tok.append(w_tok.detach().cpu().numpy().flatten())
                mode_val = aux.get('layer0_router_mode', aux.get('router_mode', aux.get('layer0_mode')))
                if mode_val is not None:
                    if torch.is_tensor(mode_val):
                        all_mode.append(mode_val.detach().cpu().numpy().flatten())
                    else:
                        try:
                            all_mode.append(np.array(mode_val).flatten())
                        except Exception:
                            pass
            else:
                # Standard Signals (Entropy baseline)
                ent = aux.get('entropy', torch.zeros_like(loss_t)).cpu().numpy().flatten()
                
                all_signal_uncertainty.append(ent)
                all_signal_change.append(ent) # Entropy spikes at change points too
        
        # Labels/Mask alignment (slow-diagnostics path)
        if batch_size == 1:
            curr_start = starts[0]
            if labels is not None:
                batch_labels = labels[curr_start+1 : curr_start+1+args.block_size]
                all_labels.append(batch_labels)
            if mask is not None:
                batch_mask = mask[curr_start+1 : curr_start+1+args.block_size]
                all_mask.append(batch_mask)
        
        step_elapsed = time.perf_counter() - step_start_time
        step_time_total_sec += step_elapsed
        step_time_last_sec = step_elapsed
        if steps % 20 == 0:
            ttt_info = ""
            data_label = args.data_file
            data_dir_label = os.path.basename(os.path.normpath(args.data_dir))
            avg_step_time = step_time_total_sec / max(steps, 1)
            print(
                f"[Eval] {data_label} ({data_dir_label}) | Step {steps}/{max_steps} "
                f"| Loss: {step_loss:.4f} | Avg: {total_loss/steps:.4f} "
                f"| StepTime: {step_elapsed:.4f}s | AvgStep: {avg_step_time:.4f}s{ttt_info}",
                file=sys.stderr
            )

    executed_steps = steps
    if steps == 0: steps = 1
    avg_loss = total_loss / steps
    perplexity = np.exp(avg_loss)
    eval_loop_time_sec = step_time_total_sec
    avg_step_time_sec = (step_time_total_sec / executed_steps) if executed_steps > 0 else float("nan")
    eval_total_time_sec = time.perf_counter() - eval_total_start
    eval_tokens_processed = int(executed_steps * batch_size * args.block_size)
    eval_tokens_per_sec = (eval_tokens_processed / eval_loop_time_sec) if eval_loop_time_sec > 0 else float("nan")
    eval_steps_per_sec = (executed_steps / eval_loop_time_sec) if eval_loop_time_sec > 0 else float("nan")
    
    # Position-wise analysis
    avg_pos_loss = (pos_loss_acc / max(pos_counts.min().item(), 1)).cpu().numpy()
    
    # Adaptation Score
    start_idx = int(args.block_size * 0.1)
    end_idx = int(args.block_size * 0.9)
    if start_idx == 0: start_idx = 1
    
    loss_start = avg_pos_loss[:start_idx].mean()
    loss_end = avg_pos_loss[end_idx:].mean()
    adaptation_delta = loss_start - loss_end
    
    # Advanced Metrics Calculation
    auc_c = 0.0
    auc_td = 0.0
    auc_td_cp = 0.0
    spearman_rho = 0.0
    uec = 0.0
    acf = 0.0
    mean_k = 0.0
    r_noise_ratio = -1.0 # Default -1.0 implies not computed (missing mask or model support)
    if args.model_type == 'standard': r_noise_ratio = 0.0 # Mark as N/A effectively (or 0)
    
    full_nll = np.concatenate(all_nll) if all_nll else np.array([])
    full_unc = np.concatenate(all_signal_uncertainty) if all_signal_uncertainty else np.array([])
    full_chg = np.concatenate(all_signal_change) if all_signal_change else np.array([])
    full_R = np.concatenate(all_R) if all_R else np.array([])
    full_P = np.concatenate(all_P) if all_P else np.array([])
    full_K = np.concatenate(all_K) if all_K else np.array([])
    full_G = np.concatenate(all_G) if all_G else np.array([])
    full_mode = np.concatenate(all_mode) if all_mode else np.array([])
    full_td = np.concatenate(all_td) if all_td else np.array([])
    full_ebs = np.concatenate(all_ebs) if all_ebs else np.array([])
    full_mhp = np.concatenate(all_mhp) if all_mhp else np.array([])
    full_pred_h1 = np.concatenate(all_pred_h1) if all_pred_h1 else np.array([])
    full_pred_h2 = np.concatenate(all_pred_h2) if all_pred_h2 else np.array([])
    full_pred_h4 = np.concatenate(all_pred_h4) if all_pred_h4 else np.array([])
    full_qent = np.concatenate(all_qent) if all_qent else np.array([])
    full_td_cp = np.concatenate(all_td_cp) if all_td_cp else np.array([])
    full_w_low = np.concatenate(all_w_low) if all_w_low else np.array([])
    full_w_high = np.concatenate(all_w_high) if all_w_high else np.array([])
    full_w_tok = np.concatenate(all_w_tok) if all_w_tok else np.array([])
    full_semantic_meaning = np.array(all_semantic_meaning, dtype=np.float64) if all_semantic_meaning else np.array([])
    full_labels_all = np.concatenate(all_labels) if all_labels else np.array([])
    semantic_diag = {}
    if semantic_scalar_series:
        for k, vals in semantic_scalar_series.items():
            arr = np.array(vals, dtype=np.float64)
            if arr.size == 0:
                continue
            semantic_diag[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
    
    if len(full_K) > 0:
        mean_k = float(full_K.mean())
        
    mean_R = 0.0
    if len(full_R) > 0:
        mean_R = float(full_R.mean())

    # Uncertainty Correlation (Rho z2 vs Loss)
    if len(full_nll) > 10 and len(full_unc) > 10:
            # Filter NaNs
            valid = ~np.isnan(full_nll) & ~np.isnan(full_unc)
            if valid.sum() > 10:
                spearman_rho, _ = _safe_spearmanr(full_unc[valid], full_nll[valid])
    
    # UEC (Uncertainty-Error Correlation: P vs Loss)
    if len(full_nll) > 10 and len(full_P) > 10:
            valid = ~np.isnan(full_nll) & ~np.isnan(full_P)
            if valid.sum() > 10:
                uec, _ = _safe_spearmanr(full_P[valid], full_nll[valid])

    # Residual Autocorrelation (ACF of z2)
    if len(full_unc) > 10:
        # z2 is in full_unc
        valid_z2 = full_unc[~np.isnan(full_unc)]
        if len(valid_z2) > 1:
            acf = np.corrcoef(valid_z2[:-1], valid_z2[1:])[0,1]
            if np.isnan(acf): acf = 0.0

    # Change-point AUC
    if labels is not None and len(all_labels) > 0:
        full_labels = np.concatenate(all_labels)
        # Ensure lengths match (sometimes partial batch at end)
        min_len = min(len(full_labels), len(full_chg))
        full_labels = full_labels[:min_len]
        full_chg = full_chg[:min_len]
        
        if len(np.unique(full_labels)) > 1:
            try:
                auc_c = _safe_roc_auc_score(full_labels, full_chg)
            except:
                auc_c = 0.5
            if full_td.size > 0:
                min_len_td = min(len(full_labels), len(full_td))
                auc_td = _safe_roc_auc_score(full_labels[:min_len_td], full_td[:min_len_td])
            if full_td_cp.size > 0:
                min_len_cp = min(len(full_labels), len(full_td_cp))
                auc_td_cp = _safe_roc_auc_score(full_labels[:min_len_cp], full_td_cp[:min_len_cp])

    # Change-point diagnostics (print around 0->1 boundaries)
    change_stats = None
    if labels is not None and len(all_labels) > 0:
        full_labels = np.concatenate(all_labels)
        full_nll = np.concatenate(all_nll) if all_nll else np.array([])
        min_len = len(full_labels)
        if len(full_chg) > 0:
            min_len = min(min_len, len(full_chg))
        if len(full_nll) > 0:
            min_len = min(min_len, len(full_nll))
        full_labels = full_labels[:min_len]
        if len(full_chg) > 0:
            full_chg = full_chg[:min_len]
        if len(full_nll) > 0:
            full_nll = full_nll[:min_len]

        # boundary indices where label changes 0 -> 1
        change_idx = np.where((full_labels[1:] == 1) & (full_labels[:-1] == 0))[0] + 1
        if change_idx.size > 0:
            win = 5
            def _window_mean(arr, center, offset):
                if arr.size == 0:
                    return float("nan")
                start = max(0, center + offset - win)
                end = min(arr.size, center + offset + win + 1)
                if end <= start:
                    return float("nan")
                return float(arr[start:end].mean())

            # Aggregate means around change points
            pre = []
            at = []
            post = []
            for idx in change_idx:
                pre.append(_window_mean(full_nll, idx, -win))
                at.append(_window_mean(full_nll, idx, 0))
                post.append(_window_mean(full_nll, idx, win))
            nll_pre = float(np.nanmean(pre))
            nll_at = float(np.nanmean(at))
            nll_post = float(np.nanmean(post))
            change_stats = {
                "count": int(change_idx.size),
                "window": int(win),
                "nll_pre": float(nll_pre),
                "nll_at": float(nll_at),
                "nll_post": float(nll_post),
            }

            if args.model_type in _PRECISION_ALL_TYPES:
                z2 = np.concatenate(all_signal_uncertainty) if all_signal_uncertainty else np.array([])
                c_val = np.concatenate(all_signal_change) if all_signal_change else np.array([])
                K_val = np.concatenate(all_K) if all_K else np.array([])
                R_val = np.concatenate(all_R) if all_R else np.array([])
                td_sig = np.concatenate(all_td) if all_td else np.array([])
                cp_sig = np.concatenate(all_td_cp) if all_td_cp else np.array([])

                min_len2 = min_len
                for arr in (z2, c_val, K_val, R_val, td_sig, cp_sig):
                    if arr.size > 0:
                        min_len2 = min(min_len2, arr.size)
                z2 = z2[:min_len2] if z2.size > 0 else z2
                c_val = c_val[:min_len2] if c_val.size > 0 else c_val
                K_val = K_val[:min_len2] if K_val.size > 0 else K_val
                R_val = R_val[:min_len2] if R_val.size > 0 else R_val
                td_sig = td_sig[:min_len2] if td_sig.size > 0 else td_sig
                cp_sig = cp_sig[:min_len2] if cp_sig.size > 0 else cp_sig
                change_idx2 = change_idx[change_idx < min_len2]

                def _agg(arr):
                    pre = []
                    at = []
                    post = []
                    for idx in change_idx2:
                        pre.append(_window_mean(arr, idx, -win))
                        at.append(_window_mean(arr, idx, 0))
                        post.append(_window_mean(arr, idx, win))
                    return float(np.nanmean(pre)), float(np.nanmean(at)), float(np.nanmean(post))

                z2_pre, z2_at, z2_post = _agg(z2) if z2.size > 0 else (float("nan"),) * 3
                c_pre, c_at, c_post = _agg(c_val) if c_val.size > 0 else (float("nan"),) * 3
                K_pre, K_at, K_post = _agg(K_val) if K_val.size > 0 else (float("nan"),) * 3
                R_pre, R_at, R_post = _agg(R_val) if R_val.size > 0 else (float("nan"),) * 3
                td_pre, td_at, td_post = _agg(td_sig) if td_sig.size > 0 else (float("nan"),) * 3
                cp_pre, cp_at, cp_post = _agg(cp_sig) if cp_sig.size > 0 else (float("nan"),) * 3
                if change_stats is not None:
                    change_stats.update({
                        "z2_pre": float(z2_pre),
                        "z2_at": float(z2_at),
                        "z2_post": float(z2_post),
                        "c_pre": float(c_pre),
                        "c_at": float(c_at),
                        "c_post": float(c_post),
                        "K_pre": float(K_pre),
                        "K_at": float(K_at),
                        "K_post": float(K_post),
                        "R_pre": float(R_pre),
                        "R_at": float(R_at),
                        "R_post": float(R_post),
                        "td_pre": float(td_pre),
                        "td_at": float(td_at),
                        "td_post": float(td_post),
                        "td_cp_pre": float(cp_pre),
                        "td_cp_at": float(cp_at),
                        "td_cp_post": float(cp_post),
                    })

                print(
                    f"[ChangePts] N={len(change_idx2)} win={win} | "
                    f"NLL pre/at/post {nll_pre:.4f}/{nll_at:.4f}/{nll_post:.4f} | "
                    f"z2 {z2_pre:.3f}/{z2_at:.3f}/{z2_post:.3f} | "
                    f"c {c_pre:.3f}/{c_at:.3f}/{c_post:.3f} | "
                    f"K {K_pre:.3f}/{K_at:.3f}/{K_post:.3f} | "
                    f"R {R_pre:.3f}/{R_at:.3f}/{R_post:.3f} | "
                    f"TD {td_pre:.3f}/{td_at:.3f}/{td_post:.3f} | "
                    f"CP {cp_pre:.3f}/{cp_at:.3f}/{cp_post:.3f}",
                    file=sys.stderr
                )
            else:
                ent = np.concatenate(all_signal_uncertainty) if all_signal_uncertainty else np.array([])
                ent = ent[:min_len] if ent.size > 0 else ent
                ent_pre, ent_at, ent_post = (float("nan"),) * 3
                if ent.size > 0:
                    pre = []
                    at = []
                    post = []
                    for idx in change_idx:
                        pre.append(_window_mean(ent, idx, -win))
                        at.append(_window_mean(ent, idx, 0))
                        post.append(_window_mean(ent, idx, win))
                    ent_pre = float(np.nanmean(pre))
                    ent_at = float(np.nanmean(at))
                    ent_post = float(np.nanmean(post))
                if change_stats is not None:
                    change_stats.update({
                        "entropy_pre": float(ent_pre),
                        "entropy_at": float(ent_at),
                        "entropy_post": float(ent_post),
                    })
                print(
                    f"[ChangePts] N={len(change_idx)} win={win} | "
                    f"NLL pre/at/post {nll_pre:.4f}/{nll_at:.4f}/{nll_post:.4f} | "
                    f"entropy {ent_pre:.3f}/{ent_at:.3f}/{ent_post:.3f}",
                    file=sys.stderr
                )
                
    # Noise Ratio
    if mask is not None and len(full_R) > 0 and args.model_type in _PRECISION_ALL_TYPES:
        full_mask = np.concatenate(all_mask)
        min_len = min(len(full_mask), len(full_R))
        full_mask = full_mask[:min_len]
        full_R = full_R[:min_len]
        
        if full_mask.sum() > 0 and (~full_mask).sum() > 0:
            r_clean = full_R[~full_mask].mean()
            r_noisy = full_R[full_mask].mean()
            
            # Additional check: if R is all zeros (failed extraction), don't report ratio 0
            if r_clean == 0 and r_noisy == 0:
                 r_noise_ratio = -2.0 # Error code for "extraction failed"
            else:
                 r_noise_ratio = r_noisy / max(r_clean, 1e-6)
    
    # If force_r is on, R is constant, so ratio is conceptually 1.0 (no variance between conditions)
    if args.force_r is not None:
        r_noise_ratio = 1.0

    trigger_thresholds = _parse_thresholds(args.trigger_thresholds)
    trigger_rates = {}
    if full_K.size > 0 and trigger_thresholds:
        for thr in trigger_thresholds:
            trigger_rates[str(thr)] = float((full_K > thr).mean())

    def _lead_lag_corr(x, y, lag_max):
        if x.size == 0 or y.size == 0:
            return {"best_lag": None, "best_corr": float("nan")}
        best_corr = float("nan")
        best_lag = None
        for lag in range(-lag_max, lag_max + 1):
            if lag < 0:
                xs = x[-lag:]
                ys = y[:xs.shape[0]]
            elif lag > 0:
                xs = x[:-lag]
                ys = y[lag:]
            else:
                xs = x
                ys = y
            if xs.shape[0] < 3:
                continue
            corr = float(np.corrcoef(xs, ys)[0, 1])
            if best_lag is None or (not np.isnan(corr) and (np.isnan(best_corr) or corr > best_corr)):
                best_corr = corr
                best_lag = lag
        return {"best_lag": best_lag, "best_corr": best_corr}

    alignment = {}
    if args.log_alignment:
        for name, arr in {
            "z2_or_entropy": full_unc,
            "c_or_entropy": full_chg,
            "K": full_K,
            "G": full_G,
            "TD": full_td,
            "EBS": full_ebs,
            "MHP": full_mhp,
            "pred_nll_h1": full_pred_h1,
            "pred_nll_h2": full_pred_h2,
            "pred_nll_h4": full_pred_h4,
            "q_entropy": full_qent,
            "td_cp_prob": full_td_cp,
            "router_w_low": full_w_low,
            "router_w_high": full_w_high,
            "router_w_tok": full_w_tok,
        }.items():
            if arr.size == 0:
                continue
            rho, _ = _safe_spearmanr(arr, full_nll) if full_nll.size > 0 else (float("nan"), None)
            alignment[name] = {
                "spearman": float(rho) if rho is not None else float("nan"),
            }
            alignment[name].update(_lead_lag_corr(arr, full_nll, args.lag_max))

    histograms = {}
    if args.log_energy_hist:
        def _hist(arr):
            if arr.size == 0:
                return None
            counts, edges = np.histogram(arr, bins=50)
            return {"edges": edges.tolist(), "counts": counts.tolist()}
        histograms["nll"] = _hist(full_nll)
        histograms["z2_or_entropy"] = _hist(full_unc)
        histograms["c_or_entropy"] = _hist(full_chg)
        histograms["K"] = _hist(full_K)
        histograms["R"] = _hist(full_R)
        histograms["TD"] = _hist(full_td)
        histograms["EBS"] = _hist(full_ebs)
        histograms["MHP"] = _hist(full_mhp)
        histograms["pred_nll_h1"] = _hist(full_pred_h1)
        histograms["pred_nll_h2"] = _hist(full_pred_h2)
        histograms["pred_nll_h4"] = _hist(full_pred_h4)
        histograms["q_entropy"] = _hist(full_qent)
        histograms["td_cp_prob"] = _hist(full_td_cp)
        histograms["router_w_low"] = _hist(full_w_low)
        histograms["router_w_high"] = _hist(full_w_high)
        histograms["router_w_tok"] = _hist(full_w_tok)
        histograms["G"] = _hist(full_G)

    trace_snippets = {}
    if args.log_traces:
        def _slice(arr):
            if arr.size == 0:
                return []
            stride = max(1, int(args.trace_stride))
            max_len = max(1, int(args.trace_max))
            return arr[::stride][:max_len].tolist()
        trace_snippets = {
            "nll": _slice(full_nll),
            "z2_or_entropy": _slice(full_unc),
            "c_or_entropy": _slice(full_chg),
            "K": _slice(full_K),
            "G": _slice(full_G),
            "TD": _slice(full_td),
            "EBS": _slice(full_ebs),
            "MHP": _slice(full_mhp),
            "pred_nll_h1": _slice(full_pred_h1),
            "pred_nll_h2": _slice(full_pred_h2),
            "pred_nll_h4": _slice(full_pred_h4),
            "q_entropy": _slice(full_qent),
            "td_cp_prob": _slice(full_td_cp),
            "router_w_low": _slice(full_w_low),
            "router_w_high": _slice(full_w_high),
            "router_w_tok": _slice(full_w_tok),
        }
        if full_labels_all.size > 0:
            trace_snippets["labels"] = _slice(full_labels_all)

    mode_timeline = None
    if args.log_mode and full_mode.size > 0:
        mode_timeline = full_mode[:max(1, args.trace_max)].tolist()

    # JSON Output for the runner to capture
    results = {
        "model_type": args.model_type,
        "dataset": args.data_file,
        "dataset_alias": dataset_alias,
        "data_path": data_path,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha256,
        "baseline_hash_expected": baseline_hash_expected,
        "baseline_hash_match": baseline_hash_match,
        "loss": avg_loss,
        "perplexity": perplexity,
        "loss_start": float(loss_start),
        "loss_end": float(loss_end),
        "adaptation_delta": float(adaptation_delta),
        "auc_c": float(auc_c),
        "auc_td": float(auc_td),
        "auc_td_cp": float(auc_td_cp),
        "spearman_z2": float(spearman_rho),
        "uec": float(uec),
        "acf_z2": float(acf),
        "mean_k": float(mean_k),
        "mean_R": float(mean_R),
        "r_noise_ratio": float(r_noise_ratio),
        "trigger_rates": trigger_rates if trigger_rates else None,
        "td_mean": float(full_td.mean()) if full_td.size > 0 else float("nan"),
        "td_max": float(full_td.max()) if full_td.size > 0 else float("nan"),
        "ebs_mean": float(full_ebs.mean()) if full_ebs.size > 0 else float("nan"),
        "mhp_mean": float(full_mhp.mean()) if full_mhp.size > 0 else float("nan"),
        "pred_nll_h1_mean": float(full_pred_h1.mean()) if full_pred_h1.size > 0 else float("nan"),
        "pred_nll_h2_mean": float(full_pred_h2.mean()) if full_pred_h2.size > 0 else float("nan"),
        "pred_nll_h4_mean": float(full_pred_h4.mean()) if full_pred_h4.size > 0 else float("nan"),
        "q_entropy_mean": float(full_qent.mean()) if full_qent.size > 0 else float("nan"),
        "td_cp_mean": float(full_td_cp.mean()) if full_td_cp.size > 0 else float("nan"),
        "td_cp_max": float(full_td_cp.max()) if full_td_cp.size > 0 else float("nan"),
        "router_w_low_mean": float(full_w_low.mean()) if full_w_low.size > 0 else float("nan"),
        "router_w_high_mean": float(full_w_high.mean()) if full_w_high.size > 0 else float("nan"),
        "router_w_tok_mean": float(full_w_tok.mean()) if full_w_tok.size > 0 else float("nan"),
        "semantic_meaning_score": float(full_semantic_meaning.mean()) if full_semantic_meaning.size > 0 else float("nan"),
        "eval_steps": int(executed_steps),
        "eval_block_size": int(args.block_size),
        "eval_batch_size": int(batch_size),
        "eval_tokens_processed": int(eval_tokens_processed),
        "eval_step_time_last_sec": float(step_time_last_sec),
        "eval_step_time_mean_sec": float(avg_step_time_sec),
        "eval_loop_time_sec": float(eval_loop_time_sec),
        "eval_total_time_sec": float(eval_total_time_sec),
        "eval_tokens_per_sec": float(eval_tokens_per_sec),
        "eval_steps_per_sec": float(eval_steps_per_sec),
    }
    if semantic_diag:
        results["semantic_diag"] = semantic_diag
    if change_stats is not None:
        results["change_stats"] = change_stats

    if _maestro_is_dataset(args):
        try:
            sample_path, plot_path = _maestro_generate_sample(model, args.model_type, data, args, device)
            if sample_path:
                results["maestro_sample_path"] = sample_path
                print(f"[Maestro] Wrote sample to {sample_path}", file=sys.stderr)
            if plot_path:
                results["maestro_plot_path"] = plot_path
                print(f"[Maestro] Wrote plot to {plot_path}", file=sys.stderr)
        except Exception as exc:
            print(f"[Maestro] Sample generation failed: {exc}", file=sys.stderr)

    if args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        run_tag = args.run_tag or datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        diag_name = f"diag_{run_tag}_{args.model_type}_{dataset_alias}.json"
        diag_path = os.path.join(args.log_dir, diag_name)
        diag = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "model_type": args.model_type,
            "dataset_alias": dataset_alias,
            "data_path": data_path,
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "baseline_hash_expected": baseline_hash_expected,
            "baseline_hash_match": baseline_hash_match,
            "metrics": results,
            "trigger_rates": trigger_rates,
            "alignment": alignment if alignment else None,
            "histograms": histograms if histograms else None,
            "trace_snippets": trace_snippets if trace_snippets else None,
            "mode_timeline": mode_timeline,
            "args": vars(args),
        }
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2)
        results["diagnostics_path"] = diag_path
    
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal', action='store_true', help="Run the full 'normal' evaluation suite (Standard vs Precision on Val/Shifted/Random).")
    parser.add_argument('--model_type', type=str, default=None, choices=['standard', 'standard_plus', 'precision', 'precision_semantic', 'precision_token', 'precision_hybrid', 'precision_hybrid_memory', 'precision_hybrid_multistep'], help="Model type (required unless --normal).")
    parser.add_argument('--use_normal_precision', action='store_true', help="Use the full precision_transformer.py implementation (not internal).")
    parser.add_argument('--d_model', type=int, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default=str(paths.CHECKPOINT_DIR))
    parser.add_argument('--data_dir', type=str, default=str(paths.DATA_DIR))
    parser.add_argument('--data_file', type=str, default='val.bin', help="Filename to evaluate on")
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--block_size', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=None)
    parser.add_argument('--n_heads', type=int, default=None)
    # analysis_mode removed, always on
    
    parser.add_argument('--dataset', type=str, choices=['val', 'test_shifted', 'test_noise', 'test_recursive', 'test_associative', 'arc2', 'maestro_val', 'maestro_test', 'wikitext_val', 'wikitext_test', 'ptb_val', 'ptb_test', 'wikitext_sp_val', 'wikitext_sp_test', 'ptb_sp_val', 'ptb_sp_test', 'shiftmix_val', 'shiftmix_test', 'opportunity_val', 'opportunity_test', 'opportunity_shifted_val', 'opportunity_shifted_test', 'synthetic_shifted_val', 'synthetic_shifted_test', 'regime_hsmm_val', 'regime_hsmm_test', 'instruct_val', 'instruct_test'], help="Short name for dataset")
    parser.add_argument('--force_r', type=float, default=None, help="Manually override R (expected noise) to a fixed value, disabling updates.")
    parser.add_argument('--grad_updates', action='store_true', help="Enable gradient updates during inference (Test-Time Training).")
    parser.add_argument('--ttt_lr', type=float, default=0.05, help="Learning rate for test-time updates.")
    parser.add_argument('--arc_eval', action='store_true', help="Use ARC Prize style exact-match scoring on ARC2 tasks.")
    parser.add_argument('--arc_attempts', type=int, default=2, help="Number of attempts per ARC test output (ARC Prize uses 2).")
    parser.add_argument('--arc_temperature', type=float, default=1.0, help="Sampling temperature for ARC attempt > 1.")
    parser.add_argument('--arc_topk', type=int, default=10, help="Top-k sampling for ARC attempt > 1.")
    parser.add_argument('--arc_max_grid', type=int, default=ARC2_MAX_GRID, help="Max grid size (height/width) for ARC parsing/generation.")
    parser.add_argument('--arc_max_tasks', type=int, default=100, help="Max ARC tasks to score (0 = all).")
    parser.add_argument('--arc_seed', type=int, default=0, help="Random seed for ARC sampling.")
    parser.add_argument('--arc_eval_from_data', action='store_true', help="Evaluate ARC2 from data file instead of generating new tasks.")
    parser.add_argument('--compile', action='store_true', help="Use torch.compile for model (precision recommended).")
    parser.add_argument('--fast_eval', action='store_true', help="Speed-focused eval: skip heavy precision aux/full-state diagnostics; report core loss/perplexity quickly.")
    parser.add_argument('--max_steps', type=int, default=200, help="Number of eval blocks to run (default 200).")
    parser.add_argument('--eval_batch_size', type=int, default=1, help="Eval batch size used in --fast_eval mode (default 1).")
    parser.add_argument('--pp_control_scan_block_size', type=int, default=None, help="PP: control-scan fused block size (smaller compiles faster; larger may run faster).")
    parser.add_argument('--pp_opportunity_tuned', action='store_true', help="Use tuned PP thresholds for Opportunity datasets.")
    parser.add_argument('--pp_alpha', type=float, default=None)
    parser.add_argument('--pp_beta', type=float, default=None)
    parser.add_argument('--pp_gamma', type=float, default=None)
    parser.add_argument('--pp_v0', type=float, default=None)
    parser.add_argument('--pp_k_g', type=float, default=None)
    parser.add_argument('--pp_lam_M', type=float, default=None)
    parser.add_argument('--pp_lam_V', type=float, default=None)
    parser.add_argument('--pp_lam_E', type=float, default=None)
    parser.add_argument('--pp_eta_R', type=float, default=None)
    parser.add_argument('--pp_gate_mode', type=str, default=None, choices=['anchored', 'always_on', 'always_off'])
    parser.add_argument('--pp_use_delta_e', action='store_true', help="Use token surprise (delta) as error energy for control.")
    parser.add_argument('--pp_delta_e_mode', type=str, default=None, choices=['raw', 'abs_diff', 'sq_diff', 'entropy', 'nll_diff'])
    parser.add_argument('--pp_delta_e_scale', type=float, default=None)
    parser.add_argument('--pp_nll_lam', type=float, default=None, help="Token-gate EMA rate for precision_token/precision_hybrid.")
    parser.add_argument('--pp_nll_k_g', type=float, default=None, help="Token-gate slope for precision_token/precision_hybrid.")
    parser.add_argument('--pp_nll_delta_e_scale', type=float, default=None, help="Token-gate delta-e scale for precision_token/precision_hybrid.")
    parser.add_argument('--sem_basis_rank', type=int, default=None, help="Semantic: local PCA rank.")
    parser.add_argument('--sem_k_alpha', type=float, default=None, help="Semantic: K_sem step size eta.")
    parser.add_argument('--sem_probe_layers', type=str, default=None, help="Semantic: comma-separated layer list for probing.")
    parser.add_argument('--sem_probe_delta', type=float, default=None, help="Semantic: finite-difference delta for slope.")
    parser.add_argument('--sem_probe_interval', type=int, default=None, help="Semantic: run probe/control every N forwards (N>=1).")
    parser.add_argument('--sem_probe_leverage_q', type=float, default=None, help="Semantic: leverage quantile in [0,1].")
    parser.add_argument('--sem_slope_tau', type=float, default=None, help="Semantic: trust threshold on |dL/dK|.")
    parser.add_argument('--sem_slope_step_clip', type=float, default=None, help="Semantic: clip magnitude for K_sem step.")
    parser.add_argument('--sem_objective_mode', type=str, choices=['nll', 'pseudo', 'mi_kl'], default=None, help="Semantic: objective for slope probe.")
    parser.add_argument('--sem_probe_kl_lam', type=float, default=None, help="Semantic: KL weight for pseudo objective.")
    parser.add_argument('--sem_probe_batch_size', type=int, default=None, help="Semantic: probe pass batch size (0 uses full batch).")
    parser.add_argument('--sem_probe_disable', action='store_true', help="Semantic: disable slope probing.")
    parser.add_argument('--sem_component_only', action='store_true', help="Semantic: control projected component only.")
    parser.add_argument('--sem_component_all', action='store_true', help="Semantic: control full innovation.")
    parser.add_argument('--sem_rest_enable', action='store_true', help="Semantic: enable constrained K_rest control.")
    parser.add_argument('--sem_rest_disable', action='store_true', help="Semantic: disable K_rest control.")
    parser.add_argument('--sem_rest_k_alpha', type=float, default=None, help="Semantic: K_rest step size eta.")
    parser.add_argument('--sem_rest_band', type=float, default=None, help="Semantic: max |K_rest-K0| band.")
    parser.add_argument('--pp_hybrid_w_internal', type=float, default=None, help="Hybrid gate weight for internal error.")
    parser.add_argument('--pp_hybrid_w_token', type=float, default=None, help="Hybrid gate weight for token error.")
    parser.add_argument('--pp_hybrid_true_internal', action='store_true', help="Hybrid: use true internal mismatch energy (e_int) for internal channel.")
    parser.add_argument('--pp_hybrid_per_layer_internal', action='store_true', help="Hybrid: use per-layer internal energy instead of layer0 reuse.")
    parser.add_argument('--pp_hybrid_per_sublayer', action='store_true', help="Hybrid: use per-sublayer internal energy (attn vs mlp).")
    parser.add_argument('--pp_hybrid_decouple_gate_energy', action='store_true', help="Hybrid: use token surprise only for gate (no token energy).")
    parser.add_argument('--pp_hybrid_norm_mode', type=str, default=None, choices=['none', 'mean', 'median', 'ema'], help="Hybrid: normalization mode for internal/token channels.")
    parser.add_argument('--pp_hybrid_norm_lam', type=float, default=None, help="Hybrid: EMA rate for normalization (if mode=ema).")
    parser.add_argument('--pp_hybrid_norm_eps', type=float, default=None, help="Hybrid: epsilon for normalization.")
    parser.add_argument('--pp_hybrid_one_pass_proxy', action='store_true', help="Hybrid: one-pass token proxy (anchored head).")
    parser.add_argument('--pp_hybrid_two_pass_align', action='store_true', help="Hybrid: align NLL proxy with controlled pass (extra pass).")
    parser.add_argument('--pp_hybrid_w_high', type=float, default=None, help="Hybrid: weight for high-level TD channel.")
    parser.add_argument('--td_enabled', action='store_true', help="Enable trajectory doubt channel (hybrid only).")
    parser.add_argument('--td_variant', type=str, default=None, choices=['legacy', 'regime_v2', 'sticky_hmm'], help="TD variant (legacy, regime_v2, or sticky_hmm).")
    parser.add_argument('--td_router_on', action='store_true', help="Enable router over internal/token/TD (hybrid only).")
    parser.add_argument('--td_proj_dim', type=int, default=None, help="TD: projection dimension.")
    parser.add_argument('--td_event_dim', type=int, default=None, help="TD: event belief size.")
    parser.add_argument('--td_k_step', type=int, default=None, help="TD: update every k tokens.")
    parser.add_argument('--td_tau_s', type=float, default=None, help="TD: slow state EMA.")
    parser.add_argument('--td_tau_td', type=float, default=None, help="TD: TD EMA.")
    parser.add_argument('--td_baseline_lam', type=float, default=None, help="TD: baseline EMA.")
    parser.add_argument('--td_a', type=float, default=None, help="TD: EBS weight.")
    parser.add_argument('--td_b', type=float, default=None, help="TD: MHP weight.")
    parser.add_argument('--td_w1', type=float, default=None, help="TD: horizon-1 weight.")
    parser.add_argument('--td_w2', type=float, default=None, help="TD: horizon-2 weight.")
    parser.add_argument('--td_w4', type=float, default=None, help="TD: horizon-4 weight.")
    parser.add_argument('--td_mlp_hidden', type=int, default=None, help="TD: predictor hidden size.")
    parser.add_argument('--td_regime_temp', type=float, default=None, help="TD(v2): regime softmax temperature.")
    parser.add_argument('--td_cp_target_rate', type=float, default=None, help="TD(v2): target boundary/change rate.")
    parser.add_argument('--td_loss_w_usage', type=float, default=None, help="TD(v2): usage/diversity loss weight.")
    parser.add_argument('--td_loss_w_conf', type=float, default=None, help="TD(v2): confidence/entropy loss weight.")
    parser.add_argument('--td_loss_w_skill', type=float, default=None, help="TD(v2): predictor-vs-naive skill loss weight.")
    parser.add_argument('--td_loss_w_cp', type=float, default=None, help="TD(v2): boundary-rate regularization weight.")
    parser.add_argument('--td_skill_margin', type=float, default=None, help="TD(v2): skill hinge margin.")
    parser.add_argument('--td_skill_gamma', type=float, default=None, help="TD(v2): naive baseline scale in skill loss.")
    parser.add_argument('--td_w_cp', type=float, default=None, help="TD(v2): boundary term weight in TD score.")
    parser.add_argument('--td_no_detach_h', action='store_true', help="TD: do not detach residual stream.")
    parser.add_argument('--td_loss_w_pred', type=float, default=None, help="TD: loss weight for causal predictive latent error.")
    parser.add_argument('--td_loss_w_mhp', type=float, default=None, help="TD: deprecated alias for --td_loss_w_pred.")
    parser.add_argument('--td_loss_w_stability', type=float, default=None, help="TD: loss weight for stability.")
    parser.add_argument('--td_loss_w_ebs', type=float, default=None, help="TD: loss weight for event-belief predictability (EBS).")
    parser.add_argument('--td_loss_min_events', type=int, default=None, help="TD: minimum events before loss.")
    parser.add_argument('--td_pred_logvar_min', type=float, default=None, help="TD: minimum log-variance clamp for predictive loss.")
    parser.add_argument('--td_pred_logvar_max', type=float, default=None, help="TD: maximum log-variance clamp for predictive loss.")
    parser.add_argument('--td_scale', type=float, default=None, help="TD: scale before mixing.")
    parser.add_argument('--td_norm_mode', type=str, default=None, choices=['none', 'mean', 'median', 'ema'], help="TD: normalization mode.")
    parser.add_argument('--td_norm_lam', type=float, default=None, help="TD: normalization EMA lambda.")
    parser.add_argument('--td_norm_eps', type=float, default=None, help="TD: normalization epsilon.")
    parser.add_argument('--td_router_hidden', type=int, default=None, help="TD: router hidden size.")
    parser.add_argument('--router_token_guard_on', action='store_true', help="Router: suppress token channel on unsupported token shocks.")
    parser.add_argument('--router_token_guard_lam', type=float, default=None, help="Router guard: EMA lambda for token-shock baseline.")
    parser.add_argument('--router_token_guard_k', type=float, default=None, help="Router guard: sigmoid slope.")
    parser.add_argument('--router_token_guard_offset', type=float, default=None, help="Router guard: support margin before suppressing token channel.")
    parser.add_argument('--router_token_guard_internal_w', type=float, default=None, help="Router guard: internal-support weight.")
    parser.add_argument('--router_token_guard_cp_w', type=float, default=None, help="Router guard: change-probability support weight.")
    parser.add_argument('--router_token_guard_td_w', type=float, default=None, help="Router guard: TD-support weight.")
    parser.add_argument('--pp_gate_fuse_mode', type=str, default=None, choices=['none', 'k', 'fusion'], help="PP: apply gate directly to K/fusion (default none).")
    parser.add_argument('--energy_internal_mismatch', action='store_true', help="Energy source: internal mismatch (default).")
    parser.add_argument('--energy_token_nll_dev', action='store_true', help="Energy source: token NLL deviation.")
    parser.add_argument('--energy_cross_layer_disagree', action='store_true', help="Energy source: cross-layer disagreement (not implemented).")
    parser.add_argument('--energy_state_transition_pred', action='store_true', help="Energy source: state-transition prediction error (not implemented).")
    parser.add_argument('--energy_attention_retrieval_anomaly', action='store_true', help="Energy source: attention retrieval anomaly (not implemented).")
    parser.add_argument('--energy_norm', type=str, default='none', choices=['none', 'ema_zscore', 'robust_mad'], help="Energy normalization mode.")
    parser.add_argument('--energy_norm_lam', type=float, default=0.05, help="EMA lambda for energy normalization.")
    parser.add_argument('--energy_norm_eps', type=float, default=1e-6, help="Epsilon for energy normalization.")
    parser.add_argument('--energy_clip', type=float, default=None, help="Energy clip (<=1 percentile, >1 absolute).")
    parser.add_argument('--energy_context_baseline', type=str, default='off', choices=['off', 'token_type_bucket', 'position_bucket', 'local_entropy_bucket'], help="Energy context baseline (not implemented).")
    parser.add_argument('--energy_persistence_filters', type=str, default='off', choices=['off', 'fast_slow'], help="Energy persistence filters.")
    parser.add_argument('--energy_persistence_lam', type=float, default=0.05, help="EMA lambda for persistence filters.")
    parser.add_argument('--energy_mix', type=str, default='none', choices=['none', 'linear', 'gated', 'router_softmax'], help="Energy mixing mode (hybrid only, partial).")
    parser.add_argument('--router_inputs', type=str, default=None, help="Router inputs list (not implemented).")
    parser.add_argument('--router_temperature', type=float, default=1.0, help="Router temperature (not implemented).")
    parser.add_argument('--router_hysteresis', type=str, default='off', choices=['off', 'on'], help="Router hysteresis (not implemented).")
    parser.add_argument('--router_min_dwell_steps', type=int, default=0, help="Router min dwell steps (not implemented).")
    parser.add_argument('--ctrl_target', type=str, default='K_only', choices=['K_only', 'R_only', 'K_and_R'], help="Control target (not implemented).")
    parser.add_argument('--ctrl_policy', type=str, default='single_mode', choices=['single_mode', 'noise_vs_volatility'], help="Control policy (not implemented).")
    parser.add_argument('--ctrl_gate_injection', type=str, default='indirect_R_only', choices=['indirect_R_only', 'direct_K', 'both'], help="Control gate injection.")
    parser.add_argument('--ctrl_sublayer_select', type=str, default='off', choices=['off', 'attn_only', 'mlp_only', 'per_sublayer'], help="Control sublayer select (hybrid only, partial).")
    parser.add_argument('--ctrl_K_slew_limit', type=float, default=None, help="Max per-token change in K.")
    parser.add_argument('--ctrl_K_bounds', type=str, default=None, help="Clamp K to min,max.")
    parser.add_argument('--ctrl_update_saturation', type=str, default='off', choices=['off', 'on'], help="Control update saturation (not implemented).")
    parser.add_argument('--ctrl_warmup_steps', type=int, default=0, help="Warmup steps before adaptation.")
    parser.add_argument('--log_dir', type=str, default=None, help="Optional directory to write diagnostics JSON.")
    parser.add_argument('--run_tag', type=str, default=None, help="Tag for diagnostics filenames.")
    parser.add_argument('--log_traces', action='store_true', help="Log trace snippets (z2, c, K, NLL, G).")
    parser.add_argument('--log_energy_hist', action='store_true', help="Log histogram stats for energy proxies.")
    parser.add_argument('--log_alignment', action='store_true', help="Log proxy-to-NLL alignment and lead/lag stats.")
    parser.add_argument('--log_mode', action='store_true', help="Log router mode timeline if present in aux.")
    parser.add_argument('--trigger_thresholds', type=str, default="0.1,0.3,0.5,0.7,0.9", help="Comma list of K thresholds for trigger rates.")
    parser.add_argument('--lag_max', type=int, default=5, help="Max lag for lead/lag correlation diagnostics.")
    parser.add_argument('--trace_max', type=int, default=2048, help="Max tokens to store for trace snippets.")
    parser.add_argument('--trace_stride', type=int, default=1, help="Stride for trace snippets.")
    parser.add_argument('--baseline_manifest', type=str, default=None, help="Optional baseline manifest JSON to verify checkpoint hashes.")
    
    # === NEW: Relational Learning System ===
    
    args = parser.parse_args()
    argv = sys.argv[1:]
    def _arg_provided(name):
        return any(a == name or a.startswith(name + "=") for a in argv)
    args._vocab_size_user = _arg_provided("--vocab_size")

    def _load_vocab_from_meta(data_dir):
        meta_path = os.path.join(data_dir, "dataset_meta.json")
        if not os.path.exists(meta_path):
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            vocab = meta.get("vocab_size")
            if isinstance(vocab, int):
                return vocab
        except Exception:
            return None
        return None

    def _apply_dataset_map(run_args):
        dataset_map = {
            "val": ("val.bin", None, None),
            "test_shifted": ("test_shifted.bin", None, None),
            "test_noise": ("test_noise.bin", None, None),
            "test_recursive": ("test_recursive.bin", None, None),
            "test_associative": ("test_associative.bin", None, None),
            "arc2": ("val.bin", str(paths.DATA_DIR / "arc2"), None),
            "maestro_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "maestro_tokens"), None),
            "maestro_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "maestro_tokens"), None),
            "wikitext_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "wikitext2_tokens"), None),
            "wikitext_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "wikitext2_tokens"), None),
            "ptb_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "ptb_shift_tokens"), None),
            "ptb_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "ptb_shift_tokens"), None),
            "wikitext_sp_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "wikitext2_sp_tokens"), None),
            "wikitext_sp_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "wikitext2_sp_tokens"), None),
            "ptb_sp_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "ptb_sp_tokens"), None),
            "ptb_sp_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "ptb_sp_tokens"), None),
            "shiftmix_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "shiftmix_wt2_ptb"), None),
            "shiftmix_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "shiftmix_wt2_ptb"), None),
            "opportunity_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "opportunity_tokens"), None),
            "opportunity_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "opportunity_tokens"), None),
            "opportunity_shifted_val": ("val.bin", str(paths.DATA_DIR / "realworld" / "opportunity_shifted_tokens"), None),
            "opportunity_shifted_test": ("test.bin", str(paths.DATA_DIR / "realworld" / "opportunity_shifted_tokens"), None),
            "synthetic_shifted_val": ("val.bin", str(paths.DATA_DIR / "synthetic_shifted_tokens"), None),
            "synthetic_shifted_test": ("test.bin", str(paths.DATA_DIR / "synthetic_shifted_tokens"), None),
            "regime_hsmm_val": ("val.bin", str(paths.DATA_DIR / "synthetic_regime_hsmm_tokens"), None),
            "regime_hsmm_test": ("test.bin", str(paths.DATA_DIR / "synthetic_regime_hsmm_tokens"), None),
            "instruct_val": ("val.bin", str(paths.DATA_DIR / "Instruct"), None),
            "instruct_test": ("test.bin", str(paths.DATA_DIR / "Instruct"), None),
        }

        if run_args.dataset and run_args.dataset in dataset_map:
            data_file, data_dir, vocab_size = dataset_map[run_args.dataset]
            run_args.data_file = data_file
            if data_dir is not None:
                run_args.data_dir = data_dir
            if not _arg_provided("--vocab_size"):
                if vocab_size is not None:
                    run_args.vocab_size = vocab_size
                else:
                    meta_vocab = _load_vocab_from_meta(run_args.data_dir)
                    if meta_vocab is not None:
                        run_args.vocab_size = meta_vocab

            if run_args.dataset in ("maestro_val", "maestro_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[Maestro] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
            if run_args.dataset in ("wikitext_val", "wikitext_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[WikiText2] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
            if run_args.dataset in ("ptb_val", "ptb_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[PTB] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
            if run_args.dataset in ("wikitext_sp_val", "wikitext_sp_test", "ptb_sp_val", "ptb_sp_test", "shiftmix_val", "shiftmix_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[Shift] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
            if run_args.dataset in ("instruct_val", "instruct_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[Instruct] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
            if run_args.dataset in ("opportunity_val", "opportunity_test", "opportunity_shifted_val", "opportunity_shifted_test", "synthetic_shifted_val", "synthetic_shifted_test", "regime_hsmm_val", "regime_hsmm_test"):
                if run_args.d_model is None: run_args.d_model = 256
                if run_args.n_layers is None: run_args.n_layers = 4
                if run_args.n_heads is None: run_args.n_heads = 8
                print("[Shifted] Using --normal model defaults for eval (d_model=256, n_layers=4, n_heads=8).", file=sys.stderr)
    
    suite_mode = bool(args.normal and args.model_type is None)

    if suite_mode:
        # Suite Mode
        if args.d_model is None: args.d_model = 256
        if args.n_layers is None: args.n_layers = 4
        if args.n_heads is None: args.n_heads = 8
        if args.block_size is None: args.block_size = 128
        
        models = ['standard', 'precision', 'precision_semantic']
        # (filename, friendly_name, data_dir_override or None)
        if args.dataset in ("instruct_val", "instruct_test"):
            datasets = [
                (args.dataset, None, None, "Instruct")
            ]
        elif args.dataset in ("opportunity_val", "opportunity_test", "opportunity_shifted_val", "opportunity_shifted_test", "synthetic_shifted_val", "synthetic_shifted_test"):
            datasets = [
                (args.dataset, None, None, "Shifted")
            ]
        else:
            datasets = [
                ('val', 'val.bin', None, 'Normal'),
                ('test_shifted', 'test_shifted.bin', None, 'Shifted'),
                ('test_random_injected', 'test_random_injected.bin', None, 'Random Injected')
            ]
        
        results = []
        import copy
        
        print(f"{'='*60}")
        print(f"RUNNING NORMAL EVAL SUITE (d_model={args.d_model})")
        print(f"{'='*60}")

        for model_type in models:
            for ds_key, ds_file, ds_dir, ds_name in datasets:
                # Resolve path
                if ds_dir is None:
                    # Default: args.data_dir
                    pass
                
                # Create run args
                run_args = copy.deepcopy(args)
                run_args.model_type = model_type
                run_args.dataset = ds_key
                # Resolving logic handles file/dir setting usually done in a block above evaluate call?
                # Actually evaluate() does resolve logic inside main? No, it was in main.
                # We need to replicate the resolve logic or move it into evaluate() or setup run_args correctly.
                
                # The resolve logic was:
                # if args.dataset: ... map to data_file/data_dir
                # So we just set run_args.dataset = ds_key and let evaluate reuse logic if we move it?
                # OR we manually set data_file/data_dir here.
                
                if ds_file is not None:
                    run_args.data_file = ds_file
                if ds_dir is not None:
                    run_args.data_dir = ds_dir
                _apply_dataset_map(run_args)
                
                # Call evaluate
                print(f"evaluating {model_type} on {ds_name}...")
                try:
                    res = evaluate(run_args)
                    if res:
                        res['dataset_name'] = ds_name
                        results.append(res)
                except Exception as e:
                    print(f"Failed: {e}")

        # Print Table
        print("\n\n" + "="*60)
        print("FINAL RESULTS TABLE")
        print("="*60)
        
        print(f"{'Model':<12} | {'Dataset':<15} | {'Loss':<8} | {'PPL':<8} | {'Delta':<8} | {'AUC(c)':<8} | {'Rho(z2)':<8} | {'R_Ratio':<8}")
        print("-" * 100)
        
        results.sort(key=lambda x: (x['dataset_name'], x['model_type']))
        
        for r in results:
            auc = f"{r.get('auc_c', 0.0):.4f}" if r.get('auc_c', 0.0) != 0 else "-"
            rho = f"{r.get('spearman_z2', 0.0):.4f}" if r.get('spearman_z2', 0.0) != 0 else "-"
            r_rat = f"{r.get('r_noise_ratio', 0.0):.4f}" if r.get('r_noise_ratio', -1.0) != -1.0 else "-"
            
            print(f"{r['model_type']:<12} | {r['dataset_name']:<15} | {r['loss']:.4f}   | {r['perplexity']:.1f}    | {r['adaptation_delta']:.4f}   | {auc:<8} | {rho:<8} | {r_rat:<8}")

        print("-" * 100)

    else:
        # Single Mode
        if args.model_type is None:
            parser.error("--model_type is required unless running --normal suite mode (omit --model_type).")
        
        # Original resolve logic (it was outside evaluate, so we must keep it here for single run)
        if args.dataset:
            _apply_dataset_map(args)

        if args.model_type == 'standard':
            if args.d_model is None:
                args.d_model = StandardConfig.d_model
            if args.n_layers is None:
                args.n_layers = StandardConfig.n_layers
            if args.n_heads is None:
                args.n_heads = StandardConfig.n_heads
        elif args.model_type == 'standard_plus':
            if args.d_model is None:
                args.d_model = StandardPlusConfig.d_model
            if args.n_layers is None:
                args.n_layers = StandardPlusConfig.n_layers
            if args.n_heads is None:
                args.n_heads = StandardPlusConfig.n_heads
        elif args.model_type in _PRECISION_ALL_TYPES:
            if args.d_model is None:
                args.d_model = PPConfig_Internal.d_model
            if args.n_layers is None:
                args.n_layers = PPConfig_Internal.n_layers
            if args.n_heads is None:
                args.n_heads = PPConfig_Internal.n_heads

        res = evaluate(args)
        
        # Original JSON Output
        print("JSON_START")
        print(json.dumps(res))
        print("JSON_END")
