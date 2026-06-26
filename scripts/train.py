
import os
import sys
import warnings
warnings.filterwarnings("ignore")
import time
import math
import argparse
import numpy as np
import random
import torch
import torch.nn as nn
import torch._dynamo  # Ensure dynamo is loaded for Windows fix
import json
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import autocast
from torch.nn.utils.rnn import pad_sequence

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# Import models
from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.standard_transformer_plus import StandardPlusTransformer, StandardPlusConfig
from src.models.precision_transformer_internal import PPTransformerLM as PPTransformerLM_Internal, PPConfig as PPConfig_Internal
from src.models.precision_transformer_semantic import PPTransformerLMSemantic, PPSemanticConfig
from src.models.precision_transformer_token_gate import PPTransformerLMTokenGate, PPTokenGateConfig
from src.models.precision_transformer_hybrid_gate import PPTransformerLMHybridGate, PPHybridGateConfig
from src.models.precision_transformer_hybrid_gate_memory import PPTransformerLMHybridGateMemory, PPHybridGateMemoryConfig
from src.models.precision_transformer_hybrid_gate_multistep import PPTransformerLMHybridGateMultistep, PPHybridGateMultistepConfig

_PRECISION_HYBRID_TYPES = ('precision_hybrid', 'precision_hybrid_memory', 'precision_hybrid_multistep')
_PRECISION_ALL_TYPES = ('precision', 'precision_semantic', 'precision_token') + _PRECISION_HYBRID_TYPES
from src.data.generate_data import ARC2_MAX_TASK_TOKENS, ARC2_MAX_GRID
from src.utils import paths
from src.utils.checkpoints import unwrap_model, normalize_state_dict, remap_state_dict_for_model

def _arc2_special_tokens(vocab_size):
    names = ["TASK_START", "TASK_END", "TRAIN", "TEST", "PAIR", "INPUT", "OUTPUT"]
    if vocab_size - len(names) < 10:
        raise ValueError("vocab_size too small for arc2 encoding (need >= 17)")
    base = vocab_size - 1
    return {name: base - i for i, name in enumerate(names)}


def _arc2_loss_mask(seq, special, max_grid):
    mask = np.zeros(len(seq), dtype=np.float32)
    in_task = False
    in_test = False
    i = 0
    n = len(seq)

    while i < n:
        tok = int(seq[i])
        if tok == special["TASK_START"]:
            in_task = True
            in_test = False
            i += 1
            continue
        if not in_task:
            i += 1
            continue
        if tok == special["TRAIN"]:
            in_test = False
            i += 1
            continue
        if tok == special["TEST"]:
            in_test = True
            i += 1
            continue
        if tok == special["TASK_END"]:
            in_task = False
            in_test = False
            i += 1
            continue
        if tok == special["INPUT"]:
            i += 1
            if i + 1 >= n:
                break
            h = int(seq[i])
            w = int(seq[i + 1])
            if h <= 0 or w <= 0 or h > max_grid or w > max_grid:
                i += 1
                continue
            i += 2 + h * w
            continue
        if tok == special["OUTPUT"]:
            i += 1
            if i + 1 >= n:
                break
            h = int(seq[i])
            w = int(seq[i + 1])
            if h <= 0 or w <= 0 or h > max_grid or w > max_grid:
                i += 1
                continue
            end = min(i + 2 + h * w, n)
            if in_test:
                mask[i:end] = 1.0
            i = i + 2 + h * w
            continue
        i += 1

    return mask

def _masked_corr(a, b):
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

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

def _arc2_parse_tasks(tokens, vocab_size, max_cells):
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

        tasks.append({"train": train_pairs, "test": test_pairs})
        i = i + 1

    return tasks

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

def _sample_next_token_masked(logits, allowed_ids, temperature, top_k, generator):
    vocab = logits.size(-1)
    mask = torch.full((vocab,), float("-inf"), device=logits.device, dtype=logits.dtype)
    mask[allowed_ids] = 0.0
    masked_logits = logits + mask
    if torch.isneginf(masked_logits).all():
        probs = torch.zeros_like(mask)
        probs[allowed_ids] = 1.0 / max(len(allowed_ids), 1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    if temperature <= 0:
        return int(torch.argmax(masked_logits, dim=-1).item())
    masked_logits = masked_logits / temperature
    if top_k and top_k > 0:
        top_k = min(top_k, masked_logits.size(-1))
        v, _ = torch.topk(masked_logits, top_k)
        kth = v[..., -1, None]
        masked_logits = torch.where(masked_logits < kth, torch.full_like(masked_logits, float("-inf")), masked_logits)
    probs = F.softmax(masked_logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

def _arc2_generate_grid(model, model_type, prefix_tokens, args, device, generator, temperature, top_k, state_in=None, encoder_out=None, encoder_mask=None):
    context = torch.tensor(prefix_tokens, dtype=torch.long, device=device).unsqueeze(0)
    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
        if model_type == "precision":
            logits, _, _ = model(context, return_aux=False, return_full_states=False, encoder_out=encoder_out, encoder_mask=encoder_mask)
        else:
            logits, _ = model(context)
    h = _sample_next_token_masked(logits[:, -1, :], list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator)
    context = torch.cat([context, torch.tensor([[h]], device=device)], dim=1)

    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
        if model_type == "precision":
            logits, _, _ = model(context, return_aux=False, return_full_states=False, encoder_out=encoder_out, encoder_mask=encoder_mask)
        else:
            logits, _ = model(context)
    w = _sample_next_token_masked(logits[:, -1, :], list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator)
    context = torch.cat([context, torch.tensor([[w]], device=device)], dim=1)

    cells = []
    total = h * w
    for _ in range(total):
        with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
            if model_type == "precision":
                logits, _, _ = model(context, return_aux=False, return_full_states=False, encoder_out=encoder_out, encoder_mask=encoder_mask)
            else:
                logits, _ = model(context)
        tok = _sample_next_token_masked(logits[:, -1, :], list(range(0, 10)), temperature, top_k, generator)
        cells.append(tok)
        context = torch.cat([context, torch.tensor([[tok]], device=device)], dim=1)

    return np.array(cells, dtype=np.int64).reshape(h, w)

def _clone_cache(cache):
    out = []
    for layer in cache:
        cloned = {}
        for k, v in layer.items():
            if isinstance(v, torch.Tensor):
                cloned[k] = v.clone()
            else:
                cloned[k] = v
        out.append(cloned)
    return tuple(out)

def _stream_prefix(model, prefix, args, device, state_in=None, gate_state=None, encoder_out=None, encoder_mask=None):
    if len(prefix) > args.block_size:
        prefix = prefix[-args.block_size:]
    x = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
        logits, cache, state_out, gate_state = model.forward_incremental(
            x,
            cache=None,
            state_in=state_in,
            gate_state=gate_state,
            encoder_out=encoder_out,
            encoder_mask=encoder_mask
        )
    last_logits = logits[:, -1, :]
    return cache, state_out, gate_state, last_logits

def _stream_generate_grid(model, prefix_cache, state_in, gate_state, args, device, generator, temperature, top_k, initial_logits=None, encoder_out=None, encoder_mask=None):
    if initial_logits is None:
        return None, prefix_cache, state_in, gate_state
    last_logits = initial_logits
    h = _sample_next_token_masked(last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator)
    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
        logits, prefix_cache, state_in, gate_state = model.forward_incremental(
            torch.tensor([[h]], device=device),
            cache=prefix_cache,
            state_in=state_in,
            gate_state=gate_state,
            encoder_out=encoder_out,
            encoder_mask=encoder_mask
        )
    last_logits = logits[:, -1, :]
    w = _sample_next_token_masked(last_logits, list(range(1, args.arc_max_grid + 1)), temperature, top_k, generator)
    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
        logits, prefix_cache, state_in, gate_state = model.forward_incremental(
            torch.tensor([[w]], device=device),
            cache=prefix_cache,
            state_in=state_in,
            gate_state=gate_state,
            encoder_out=encoder_out,
            encoder_mask=encoder_mask
        )

    cells = []
    total = h * w
    for _ in range(total):
        last_logits = logits[:, -1, :]
        tok = _sample_next_token_masked(last_logits, list(range(0, 10)), temperature, top_k, generator)
        with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
            logits, prefix_cache, state_in, gate_state = model.forward_incremental(
                torch.tensor([[tok]], device=device),
                cache=prefix_cache,
                state_in=state_in,
                gate_state=gate_state,
                encoder_out=encoder_out,
                encoder_mask=encoder_mask
            )
        cells.append(tok)

    return np.array(cells, dtype=np.int64).reshape(h, w), prefix_cache, state_in, gate_state

def _arc2_eval_from_data(model, model_type, data, args, device, max_tasks):
    special = _arc2_special_tokens(args.vocab_size)
    starts = _arc2_task_start_indices(data, special)
    if len(starts) == 0:
        return 0.0
    total = 0
    solved = 0
    for _ in range(max_tasks):
        for _ in range(50):
            s = int(np.random.choice(starts))
            if s + ARC2_MAX_TASK_TOKENS >= len(data):
                continue
            task_tokens = np.array(data[s:s + ARC2_MAX_TASK_TOKENS], copy=False)
            if special["TASK_END"] not in task_tokens:
                continue
            tasks = _arc2_parse_tasks(task_tokens, args.vocab_size, args.arc_max_grid * args.arc_max_grid)
            if tasks:
                break
        else:
            continue
        task = tasks[0]
        for test_inp, gt in task["test"]:
            total += 1
            prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)
            
            # Encoder-Decoder: compute encoder_out and use minimal decoder prompt
            encoder_out = None
            encoder_mask = None
            dec_prefix = prefix  # Default: full prefix for standard model
            if getattr(args, 'use_encoder_decoder', False) and model_type == "precision":
                enc_t = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
                    encoder_out = model.encode(enc_t)
                dec_prefix = np.array([special["OUTPUT"]], dtype=np.int64)  # Decoder starts with OUTPUT
            
            if model_type == "precision" and args.arc2_eval_passes > 1:
                prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(model, dec_prefix, args, device, encoder_out=encoder_out, encoder_mask=encoder_mask)
                prev_state = prefix_state
                prev_gate = prefix_gate
                exact = 0
                for p in range(args.arc2_eval_passes):
                    if p == 0:
                        gate_in = dict(prefix_gate)
                        state_in = prefix_state
                        cache_in = _clone_cache(prefix_cache)
                        logits_in = prefix_logits
                    else:
                        gate_in = {"bar": prev_gate["bar"], "prev_logp": None, "t": 0}
                        prefix_cache, prefix_state, prefix_gate, prefix_logits = _stream_prefix(
                            model, dec_prefix, args, device, state_in=prev_state, gate_state=gate_in,
                            encoder_out=encoder_out, encoder_mask=encoder_mask
                        )
                        gate_in = dict(prefix_gate)
                        state_in = prefix_state
                        cache_in = _clone_cache(prefix_cache)
                        logits_in = prefix_logits

                    for attempt in range(args.arc2_eval_attempts):
                        if attempt == 0:
                            temperature = 0.0
                            top_k = 0
                        else:
                            temperature = args.arc2_eval_temperature
                            top_k = args.arc2_eval_top_k
                        generator = torch.Generator(device=device)
                        generator.manual_seed(args.arc2_eval_seed + p * 10 + attempt)
                        pred, _, state_out, gate_out = _stream_generate_grid(
                            model,
                            cache_in,
                            state_in,
                            gate_in,
                            args,
                            device,
                            generator,
                            temperature,
                            top_k,
                            initial_logits=logits_in,
                            encoder_out=encoder_out,
                            encoder_mask=encoder_mask
                        )
                        exact = int(pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt))
                        if exact:
                            break
                    prev_state = state_out
                    prev_gate = gate_out
                    if exact:
                        break
            else:
                exact = 0
                for attempt in range(args.arc2_eval_attempts):
                    if attempt == 0:
                        temperature = 0.0
                        top_k = 0
                    else:
                        temperature = args.arc2_eval_temperature
                        top_k = args.arc2_eval_top_k
                    generator = torch.Generator(device=device)
                    generator.manual_seed(args.arc2_eval_seed + attempt)
                    pred = _arc2_generate_grid(model, model_type, dec_prefix, args, device, generator, temperature, top_k, encoder_out=encoder_out, encoder_mask=encoder_mask)
                    exact = int(pred is not None and pred.shape == gt.shape and np.array_equal(pred, gt))
                    if exact:
                        break

            if exact:
                solved += 1
    return float(solved / max(total, 1))

def _arc2_calib_metrics_from_data(model, data, args, device, max_tasks):
    special = _arc2_special_tokens(args.vocab_size)
    starts = _arc2_task_start_indices(data, special)
    if len(starts) == 0:
        return {"auc": float("nan"), "corr": float("nan"), "z2_correct": float("nan"), "z2_wrong": float("nan")}

    errs = []
    z2s = []
    correct_z2 = []
    wrong_z2 = []

    for _ in range(max_tasks):
        for _ in range(50):
            s = int(np.random.choice(starts))
            if s + ARC2_MAX_TASK_TOKENS >= len(data):
                continue
            task_tokens = np.array(data[s:s + ARC2_MAX_TASK_TOKENS], copy=False)
            if special["TASK_END"] not in task_tokens:
                continue
            tasks = _arc2_parse_tasks(task_tokens, args.vocab_size, args.arc_max_grid * args.arc_max_grid)
            if tasks:
                break
        else:
            continue
        task = tasks[0]
        for test_inp, gt in task["test"]:
            prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)
            gt_tokens = np.array(_arc2_serialize_grid(gt), dtype=np.int64)
            
            use_enc_dec = getattr(args, 'use_encoder_decoder', False)
            if use_enc_dec:
                # Encoder-Decoder: split into encoder input and decoder input/target
                enc_t = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                # Decoder input: [OUTPUT] + gt[:-1] (teacher forcing)
                dec_inp = np.concatenate([[special["OUTPUT"]], gt_tokens[:-1]])
                dec_t = torch.tensor(dec_inp, dtype=torch.long, device=device).unsqueeze(0)
                # Decoder target: gt_tokens
                targets = torch.tensor(gt_tokens, dtype=torch.long, device=device).unsqueeze(0)
                
                with torch.no_grad():
                    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
                        encoder_out = model.encode(enc_t)
                        logits, aux = model(dec_t, encoder_out=encoder_out, return_aux=True, return_full_states=True)
                
                # Create mask for output tokens only (all of decoder output)
                mask = torch.ones(1, len(gt_tokens), dtype=torch.bool, device=device)
                x = dec_t  # For z2 alignment
            else:
                # Standard autoregressive
                full_seq = np.concatenate([prefix, gt_tokens])
                if len(full_seq) > args.block_size:
                    full_seq = full_seq[-args.block_size:]
                x = torch.tensor(full_seq, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
                        logits, aux = model(x, return_aux=True, return_full_states=True)
                
                # Build output mask
                mask = _arc2_loss_mask(full_seq, special, args.arc_max_grid)
                mask = torch.tensor(mask, device=device).view(1, -1)[:, 1:].bool()
                targets = x[:, 1:]

            z2 = aux.get("layer0_attn_z2")
            if z2 is None:
                continue
            
            if use_enc_dec:
                z2 = z2.squeeze(-1)  # [B, T_dec, 1] -> [B, T_dec]
                preds = torch.argmax(logits, dim=-1)  # [B, T_dec]
            else:
                z2 = z2[:, 1:, :].squeeze(-1)  # align with prediction positions
                preds = torch.argmax(logits[:, :-1, :], dim=-1)

            err = (preds != targets).float()[mask].detach().cpu().numpy().flatten()
            z2_vals = z2[mask].detach().cpu().numpy().flatten()
            errs.extend(err.tolist())
            z2s.extend(z2_vals.tolist())
            for e, z in zip(err, z2_vals):
                if e > 0.5:
                    wrong_z2.append(z)
                else:
                    correct_z2.append(z)

    if len(errs) < 3:
        return {"auc": float("nan"), "corr": float("nan"), "z2_correct": float("nan"), "z2_wrong": float("nan")}

    try:
        auc = float(roc_auc_score(errs, z2s))
    except Exception:
        auc = float("nan")
    corr = _masked_corr(np.array(errs), np.array(z2s))
    z2_correct = float(np.mean(correct_z2)) if correct_z2 else float("nan")
    z2_wrong = float(np.mean(wrong_z2)) if wrong_z2 else float("nan")

    return {"auc": auc, "corr": corr, "z2_correct": z2_correct, "z2_wrong": z2_wrong}

def _arc2_proxy_metrics_from_data(model, data, args, device, max_tasks):
    """
    Proxy metrics that avoid hard correct/incorrect labels:
    - output NLL (teacher-forced)
    - correlation between z2 and output NLL
    """
    special = _arc2_special_tokens(args.vocab_size)
    starts = _arc2_task_start_indices(data, special)
    if len(starts) == 0:
        return {"nll_out": float("nan"), "z2_nll_corr": float("nan"), "z2_mean": float("nan")}

    nll_vals = []
    z2_vals = []

    for _ in range(max_tasks):
        for _ in range(50):
            s = int(np.random.choice(starts))
            if s + ARC2_MAX_TASK_TOKENS >= len(data):
                continue
            task_tokens = np.array(data[s:s + ARC2_MAX_TASK_TOKENS], copy=False)
            if special["TASK_END"] not in task_tokens:
                continue
            tasks = _arc2_parse_tasks(task_tokens, args.vocab_size, args.arc_max_grid * args.arc_max_grid)
            if tasks:
                break
        else:
            continue
        task = tasks[0]
        for test_inp, gt in task["test"]:
            prefix = _arc2_serialize_task_prefix(special, task["train"], test_inp)
            gt_tokens = np.array(_arc2_serialize_grid(gt), dtype=np.int64)
            
            use_enc_dec = getattr(args, 'use_encoder_decoder', False)
            if use_enc_dec:
                # Encoder-Decoder: split into encoder input and decoder input/target
                enc_t = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                dec_inp = np.concatenate([[special["OUTPUT"]], gt_tokens[:-1]])
                dec_t = torch.tensor(dec_inp, dtype=torch.long, device=device).unsqueeze(0)
                targets = torch.tensor(gt_tokens, dtype=torch.long, device=device).unsqueeze(0)
                
                with torch.no_grad():
                    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
                        encoder_out = model.encode(enc_t)
                        logits, aux = model(dec_t, encoder_out=encoder_out, return_aux=True, return_full_states=True)
                
                mask = torch.ones(1, len(gt_tokens), dtype=torch.bool, device=device)
                logits_t = logits
            else:
                # Standard autoregressive
                full_seq = np.concatenate([prefix, gt_tokens])
                if len(full_seq) > args.block_size:
                    full_seq = full_seq[-args.block_size:]
                x = torch.tensor(full_seq, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    with autocast(dtype=torch.bfloat16, enabled=args.bf16 and device == 'cuda'):
                        logits, aux = model(x, return_aux=True, return_full_states=True)
                
                mask = _arc2_loss_mask(full_seq, special, args.arc_max_grid)
                mask = torch.tensor(mask, device=device).view(1, -1)[:, 1:].bool()
                targets = x[:, 1:]
                logits_t = logits[:, :-1, :]

            z2 = aux.get("layer0_attn_z2")
            if z2 is None:
                continue
            
            if use_enc_dec:
                z2 = z2.squeeze(-1)
            else:
                z2 = z2[:, 1:, :].squeeze(-1)
            loss_t = F.cross_entropy(logits_t.view(-1, logits_t.size(-1)), targets.view(-1), reduction='none').view(1, -1)
            nll = loss_t[mask].detach().cpu().numpy().flatten()
            z2_m = z2[mask].detach().cpu().numpy().flatten()
            nll_vals.extend(nll.tolist())
            z2_vals.extend(z2_m.tolist())

    if len(nll_vals) < 3:
        return {"nll_out": float("nan"), "z2_nll_corr": float("nan"), "z2_mean": float("nan")}

    nll_out = float(np.mean(nll_vals))
    z2_mean = float(np.mean(z2_vals))
    corr = _masked_corr(np.array(nll_vals), np.array(z2_vals))
    return {"nll_out": nll_out, "z2_nll_corr": corr, "z2_mean": z2_mean}

_ARC2_START_CACHE = {}

def _arc2_task_start_indices(data, special):
    data_id = id(data)
    if data_id in _ARC2_START_CACHE:
        return _ARC2_START_CACHE[data_id]
    # Find TASK_START positions once (costly but amortized)
    starts = np.where(np.array(data, copy=False) == special["TASK_START"])[0]
    _ARC2_START_CACHE[data_id] = starts
    return starts

def get_batch(data, batch_size, block_size, device, labels=None):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    lbl = None
    if labels is not None:
        lbl = torch.stack([torch.from_numpy((labels[i+1:i+1+block_size]).astype(np.float32)) for i in ix]).unsqueeze(-1)
    if device == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        if lbl is not None:
            lbl = lbl.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
        if lbl is not None:
            lbl = lbl.to(device)
    if lbl is not None:
        return x, y, lbl
    return x, y

def get_batch_arc2(data, batch_size, block_size, device, special, max_grid, max_resample):
    last_x = None
    last_y = None
    last_mask = None
    starts = _arc2_task_start_indices(data, special)
    if len(starts) == 0:
        return None, None, None

    for _ in range(max_resample):
        # Sample task-aligned windows starting at TASK_START
        batch_ix = np.random.choice(starts, size=batch_size)
        xs = []
        ys = []
        for s in batch_ix:
            if s + block_size + 1 >= len(data):
                continue
            seq = np.array(data[s:s + block_size + 1], copy=False)
            # Ensure TASK_END appears inside window for a full task
            if special["TASK_END"] not in seq:
                continue
            xs.append(torch.from_numpy(seq[:-1].astype(np.int64)))
            ys.append(torch.from_numpy(seq[1:].astype(np.int64)))
        if not xs:
            continue
        x = torch.stack(xs)
        y = torch.stack(ys)
        if device == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        seq = torch.cat([x, y[:, -1:].to(x.device)], dim=1).cpu().numpy()
        masks = []
        for b in range(seq.shape[0]):
            mask_seq = _arc2_loss_mask(seq[b], special, max_grid)
            masks.append(mask_seq[1:])  # align to y positions
        mask = torch.tensor(np.stack(masks, axis=0), device=device, dtype=torch.float32)
        last_x, last_y, last_mask = x, y, mask
        if mask.sum().item() > 0:
            return x, y, mask

    return last_x, last_y, last_mask

def get_batch_arc2_enc_dec(data, batch_size, block_size, device, special, max_grid, max_resample):
    # Returns (enc_input, enc_mask, dec_input, dec_target)
    # enc_input: [B, T_enc]
    # dec_input: [B, T_dec]
    # dec_target: [B, T_dec]
    
    starts = _arc2_task_start_indices(data, special)
    if len(starts) == 0:
        return None, None, None, None

    enc_seqs = []
    dec_inps = []
    dec_tgts = []
    
    # Use a safe padding value (vocab_size - 10, assuming roughly safe below special tokens)
    # special["PROMPT"] etc are at vocab-1...
    # Let's use special["OUTPUT"] - 1 as padding
    pad_val = special["OUTPUT"] - 1
    
    for _ in range(max_resample):
        if len(enc_seqs) >= batch_size:
             break
        
        s = int(np.random.choice(starts))
        if s + ARC2_MAX_TASK_TOKENS >= len(data):
            continue
        
        # Extract chunk
        # Max reasonable length is block_size * 2 (context + target)
        chunk = np.array(data[s : s + ARC2_MAX_TASK_TOKENS], copy=False)
        
        # Find TASK_END to clip
        end_locs = np.where(chunk == special["TASK_END"])[0]
        if len(end_locs) == 0: continue
        task_end = end_locs[0]
        chunk = chunk[:task_end+1]
        
        # Find TEST and OUTPUT
        test_locs = np.where(chunk == special["TEST"])[0]
        if len(test_locs) == 0: continue
        test_idx = test_locs[0]
        
        out_locs = np.where(chunk[test_idx:] == special["OUTPUT"])[0]
        if len(out_locs) == 0: continue
        out_idx = test_idx + out_locs[0]
        
        # Encoder Input: Start ... OUTPUT
        # We include OUTPUT so encoder knows "now predict".
        enc_seq = chunk[:out_idx+1]
        
        # Decoder Target: Grid ... END
        target_seq = chunk[out_idx+1:]
        
        if len(target_seq) == 0: continue
        
        # Decoder Input: OUTPUT + Grid[:-1]
        # Standard AR shifting.
        dec_inp = np.concatenate([[special["OUTPUT"]], target_seq[:-1]])
        
        # Crop to block_size if too long (though usually we want full task)
        # If too long, maybe crop encoder start?
        # For now assume block_size is large enough or we allow dynamic size.
        
        enc_seqs.append(torch.from_numpy(enc_seq.astype(np.int64)))
        dec_inps.append(torch.from_numpy(dec_inp.astype(np.int64)))
        dec_tgts.append(torch.from_numpy(target_seq.astype(np.int64)))
        
    if not enc_seqs:
         return None, None, None, None
         
    enc_idx = pad_sequence(enc_seqs, batch_first=True, padding_value=pad_val)
    dec_idx = pad_sequence(dec_inps, batch_first=True, padding_value=pad_val)
    dec_tgt = pad_sequence(dec_tgts, batch_first=True, padding_value=-100)
    
    enc_mask = (enc_idx != pad_val)
    
    if device == 'cuda':
         enc_idx = enc_idx.pin_memory().to(device, non_blocking=True)
         dec_idx = dec_idx.pin_memory().to(device, non_blocking=True)
         dec_tgt = dec_tgt.pin_memory().to(device, non_blocking=True)
         enc_mask = enc_mask.pin_memory().to(device, non_blocking=True)
    else:
         enc_idx = enc_idx.to(device)
         dec_idx = dec_idx.to(device)
         dec_tgt = dec_tgt.to(device)
         enc_mask = enc_mask.to(device)
         
    return enc_idx, enc_mask, dec_idx, dec_tgt

def _maybe_build_train_cudagraph(model, model_type, device, batch_size, block_size):
    if device != "cuda":
        return None
    if model_type in _PRECISION_ALL_TYPES:
        return None
    try:
        static_idx = torch.zeros((batch_size, block_size), device=device, dtype=torch.long)

        def _forward():
            if model_type in _PRECISION_ALL_TYPES:
                logits, _ = model(static_idx, return_aux=False)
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

        print("[Train] Using CUDA graphs for eval forward.")
        return _graph_logits
    except Exception as exc:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        print(f"[Train] CUDA graph init failed, falling back: {exc}")
        return None


@torch.no_grad()
def estimate_loss(model, eval_iters, train_data, val_data, batch_size, block_size, device, model_type, use_cudagraph=False):
    out = {}
    model.eval()
    graph_logits = _maybe_build_train_cudagraph(model, model_type, device, batch_size, block_size) if use_cudagraph else None
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, batch_size, block_size, device)
            if graph_logits is not None:
                logits = graph_logits(X)
            else:
                with autocast(dtype=torch.bfloat16, enabled=(device == 'cuda')):
                    if model_type in _PRECISION_ALL_TYPES:
                        logits, _ = model(X, return_aux=False)
                    else:
                        logits, _ = model(X)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1))
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

@torch.no_grad()
def estimate_arc2_eval(model, eval_tasks, train_data, val_data, device, args):
    out = {}
    model.eval()
    for split, data in [('train', train_data), ('val', val_data)]:
        if args.arc2_eval_mode == "final":
            acc = _arc2_eval_from_data(model, args.model_type, data, args, device, eval_tasks)
            calib = _arc2_calib_metrics_from_data(model, data, args, device, eval_tasks)
            out[split] = {"acc": acc, "calib": calib}
        else:
            proxy = _arc2_proxy_metrics_from_data(model, data, args, device, eval_tasks)
            out[split] = {"proxy": proxy}
    model.train()
    return out

def train(args):
    seed = args.seed if args.seed is not None else 1337
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    use_bf16 = args.bf16 and device == 'cuda'
    if args.td_train_only and args.model_type not in _PRECISION_HYBRID_TYPES:
        raise ValueError("td_train_only is only supported for precision_hybrid variants.")
    if args.td_loss_weight > 0 and args.model_type not in _PRECISION_HYBRID_TYPES:
        raise ValueError("td_loss_weight is only supported for precision_hybrid variants.")
    if args.td_freeze_base and args.model_type not in _PRECISION_HYBRID_TYPES:
        raise ValueError("td_freeze_base is only supported for precision_hybrid variants.")
    if args.td_cp_loss_weight > 0 or args.td_cp_pos_weight is not None:
        raise ValueError(
            "Change-point TD supervision has been removed. "
            "Use causal predictive TD losses (td_loss_weight + td_loss_w_pred/td_loss_w_ebs/td_loss_w_stability)."
        )

    # Data loading
    data_dir = args.data_dir
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    
    # Config
    vocab_size = args.vocab_size
    block_size = args.block_size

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
        if hasattr(cfg, "td_enabled") and (run_args.td_enabled or run_args.td_train_only or run_args.td_router_on):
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
                # Backward-compatible alias.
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
    
    if args.model_type == 'standard':
        config = StandardConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model
        )
        model = StandardTransformer(config)
    elif args.model_type == 'standard_plus':
        config = StandardPlusConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model
        )
        model = StandardPlusTransformer(config)
    elif args.model_type == 'precision':
        if args.use_normal_precision:
            from src.models.precision_transformer import PPTransformerLM, PPConfig
        else:
            PPTransformerLM, PPConfig = PPTransformerLM_Internal, PPConfig_Internal
        config = PPConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
        )
        _apply_energy_overrides(config, args)
        model = PPTransformerLM(config)
    elif args.model_type == 'precision_semantic':
        config = PPSemanticConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
        )
        _apply_pp_gate_overrides(config, args)
        _apply_semantic_overrides(config, args)
        _apply_energy_overrides(config, args)
        model = PPTransformerLMSemantic(config)
    elif args.model_type == 'precision_token':
        config = PPTokenGateConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
        )
        _apply_pp_gate_overrides(config, args)
        _apply_energy_overrides(config, args)
        model = PPTransformerLMTokenGate(config)
    elif args.model_type == 'precision_hybrid':
        config = PPHybridGateConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
        )
        _apply_pp_gate_overrides(config, args)
        _apply_energy_overrides(config, args)
        model = PPTransformerLMHybridGate(config)
    elif args.model_type == 'precision_hybrid_memory':
        config = PPHybridGateMemoryConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
            n_memory_tokens=args.n_memory_tokens,
        )
        _apply_pp_gate_overrides(config, args)
        _apply_energy_overrides(config, args)
        model = PPTransformerLMHybridGateMemory(config)
    elif args.model_type == 'precision_hybrid_multistep':
        config = PPHybridGateMultistepConfig(
            vocab_size=vocab_size, max_seq_len=block_size,
            n_layers=args.n_layers, n_heads=args.n_heads, d_model=args.d_model,
            multistep_aux_weight=args.multistep_aux_weight,
        )
        _apply_pp_gate_overrides(config, args)
        _apply_energy_overrides(config, args)
        model = PPTransformerLMHybridGateMultistep(config)
    else:
        raise ValueError("Unknown model type")
    
    model.to(device)
    if args.init_from:
        if not os.path.exists(args.init_from):
            raise FileNotFoundError(f"init_from checkpoint not found: {args.init_from}")
        state = normalize_state_dict(torch.load(args.init_from, map_location=device))
        state = remap_state_dict_for_model(state, model)
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            print(f"Warning: strict loading failed ({exc}). Loading with strict=False.")
            model.load_state_dict(state, strict=False)
    if args.model_type in _PRECISION_HYBRID_TYPES and args.td_freeze_base and hasattr(model, "base"):
        for param in model.base.parameters():
            param.requires_grad = False
    if args.compile:
        if hasattr(torch, "compile"):
            # Fix Windows file locking: torch._inductor.codecache.write_atomic
            # uses Path.rename() which fails on Windows when dest exists.
            # Monkey-patch to use os.replace() which is atomic on all platforms.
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
            elif args.model_type == 'precision_semantic':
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
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    
    use_arc2_mask = args.arc2_only_test_output or os.path.basename(os.path.normpath(args.data_dir)).lower() == "arc2"
    arc2_special = _arc2_special_tokens(args.vocab_size) if use_arc2_mask else None
    if use_arc2_mask and args.block_size < ARC2_MAX_TASK_TOKENS:
        raise ValueError(f"ARC2 requires block_size >= {ARC2_MAX_TASK_TOKENS} (got {args.block_size}). Retrain with larger block_size.")

    # Training loop
    iter_num = 0
    best_val_loss = 1e9
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    t0 = time.time()
    td_active = args.model_type in _PRECISION_HYBRID_TYPES and (args.td_train_only or args.td_loss_weight > 0.0)
    multistep_active = args.model_type == 'precision_hybrid_multistep' and args.multistep_aux_weight > 0.0

    
    def get_lr(it):
        if args.lr_decay_iters is None:
            return args.learning_rate
        if it < args.warmup_iters:
            return args.learning_rate * float(it + 1) / float(max(1, args.warmup_iters))
        if it > args.lr_decay_iters:
            return args.lr_min
        # cosine decay to lr_min
        decay_ratio = (it - args.warmup_iters) / float(max(1, args.lr_decay_iters - args.warmup_iters))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return args.lr_min + coeff * (args.learning_rate - args.lr_min)

    while iter_num < args.max_iters:
        # Evaluation
        if iter_num % args.eval_interval == 0:
            losses = None
            # Skip initial eval if requested, to speed up startup
            if iter_num == 0 and args.skip_initial_eval:
                print("Skipping initial evaluation to start training immediately.")
            elif use_arc2_mask:
                if iter_num == 0 and args.arc2_skip_initial_eval:
                    print("Skipping initial ARC2 eval to avoid long startup pause.")
                    losses = {"train": {"acc": float("nan"), "calib": {}}, "val": {"acc": float("nan"), "calib": {}}}
                else:
                    losses = estimate_arc2_eval(
                        model,
                        args.arc2_eval_iters,
                        train_data,
                        val_data,
                        device,
                        args,
                    )
            else:
                losses = estimate_loss(
                    model,
                    args.eval_iters,
                    train_data,
                    val_data,
                    args.batch_size,
                    block_size,
                    device,
                    args.model_type,
                    use_cudagraph=args.eval_cudagraph,
                )
            
            if losses is not None:
                if use_arc2_mask:
                    tr = losses["train"]
                    va = losses["val"]
                    if args.arc2_eval_mode == "final":
                        trc = tr.get("calib", {})
                        vac = va.get("calib", {})
                        print(
                            f"step {iter_num}: train acc {tr['acc']:.4f}, val acc {va['acc']:.4f} | "
                            f"train z2_auc {trc.get('auc', float('nan')):.3f} corr {trc.get('corr', float('nan')):.3f} "
                            f"(z2_c {trc.get('z2_correct', float('nan')):.3f} z2_w {trc.get('z2_wrong', float('nan')):.3f}) | "
                            f"val z2_auc {vac.get('auc', float('nan')):.3f} corr {vac.get('corr', float('nan')):.3f} "
                            f"(z2_c {vac.get('z2_correct', float('nan')):.3f} z2_w {vac.get('z2_wrong', float('nan')):.3f})"
                        )
                    else:
                        trp = tr.get("proxy", {})
                        vap = va.get("proxy", {})
                        print(
                            f"step {iter_num}: train nll {trp.get('nll_out', float('nan')):.4f}, "
                            f"val nll {vap.get('nll_out', float('nan')):.4f} | "
                            f"train z2_nll_corr {trp.get('z2_nll_corr', float('nan')):.3f} "
                            f"(z2_mean {trp.get('z2_mean', float('nan')):.3f}) | "
                            f"val z2_nll_corr {vap.get('z2_nll_corr', float('nan')):.3f} "
                            f"(z2_mean {vap.get('z2_mean', float('nan')):.3f})"
                        )
                else:
                    print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                
                if use_arc2_mask:
                    if args.arc2_eval_mode == "final":
                        val_score = losses['val']['acc']
                        better = val_score > best_val_loss
                    else:
                        val_score = losses['val']['proxy'].get('nll_out', float('inf'))
                        better = val_score < best_val_loss
                    if better:
                        best_val_loss = val_score
                        print(f"Saving checkpoint to {args.checkpoint_dir}/{args.model_type}_best.pt")
                        torch.save(unwrap_model(model).state_dict(), os.path.join(args.checkpoint_dir, f"{args.model_type}_best.pt"))
                else:
                    if losses['val'] < best_val_loss:
                        best_val_loss = losses['val']
                        print(f"Saving checkpoint to {args.checkpoint_dir}/{args.model_type}_best.pt")
                        torch.save(unwrap_model(model).state_dict(), os.path.join(args.checkpoint_dir, f"{args.model_type}_best.pt"))
                
        # Training step
        if use_arc2_mask:
            if getattr(args, 'use_encoder_decoder', False):
                enc_idx, enc_mask, dec_idx, dec_tgt = get_batch_arc2_enc_dec(
                    train_data,
                    args.batch_size,
                    block_size,
                    device,
                    arc2_special,
                    args.arc_max_grid,
                    args.arc2_resample,
                )
                if enc_idx is None:
                    iter_num += 1
                    continue
                
                # timing and logging
                t1 = time.time()
                dt = t1 - t0
                t0 = t1
                if iter_num % 10 == 0:
                    print(f"step {iter_num}: time {dt*1000:.2f}ms")
                
                do_calib = args.surprise_calib and (iter_num % args.surprise_calib_interval == 0)
                if args.model_type == 'precision':
                    with autocast(dtype=torch.bfloat16, enabled=use_bf16):
                        encoder_out = model.encode(enc_idx, mask=enc_mask)
                        logits, aux = model(
                            dec_idx,
                            encoder_out=encoder_out,
                            encoder_mask=enc_mask,
                            return_aux=do_calib, # Simplified calib?
                            return_full_states=do_calib,
                        )
                else:
                    raise ValueError("Encoder-Decoder requires Precision Transformer")
                
                B, T, V = logits.shape
                loss = F.cross_entropy(logits.view(-1, V), dec_tgt.view(-1))
                
                # Skipping complex surprise calibration for Enc-Dec initial test to minimize errors
                
            else:
                X, Y, mask = get_batch_arc2(
                    train_data,
                    args.batch_size,
                    block_size,
                    device,
                    arc2_special,
                    args.arc_max_grid,
                    args.arc2_resample,
                )
                if X is None:
                    iter_num += 1
                    continue
                do_calib = args.surprise_calib and (iter_num % args.surprise_calib_interval == 0)
                if args.model_type in _PRECISION_ALL_TYPES:
                    with autocast(dtype=torch.bfloat16, enabled=use_bf16):
                        if args.model_type in _PRECISION_HYBRID_TYPES:
                            need_hybrid_aux = td_active or multistep_active
                            fwd_kwargs = dict(
                                return_aux=need_hybrid_aux,
                                return_full_states=False,
                                return_td_loss=td_active,
                            )
                            if args.model_type == 'precision_hybrid_multistep':
                                fwd_kwargs['compute_multistep'] = multistep_active
                            logits, aux = model(X, **fwd_kwargs)
                        else:
                            logits, aux = model(
                                X,
                                return_aux=do_calib,
                                return_full_states=do_calib,
                            )
                else:
                    with autocast(dtype=torch.bfloat16, enabled=use_bf16):
                        logits, aux = model(X)
                B, T, V = logits.shape
                loss_t = F.cross_entropy(logits.view(-1, V), Y.view(-1), reduction='none').view(B, T)
                denom = mask.sum()
                if denom.item() == 0:
                    iter_num += 1
                    continue
                loss = (loss_t * mask).sum() / denom
                if td_active and args.model_type in _PRECISION_HYBRID_TYPES:
                    td_loss = aux.get("td_loss")
                    if td_loss is None:
                        raise ValueError("td_loss missing; enable td_train_only/td_loss_weight and return_td_loss.")
                    if args.td_train_only:
                        loss = td_loss
                    elif args.td_loss_weight > 0:
                        loss = loss + args.td_loss_weight * td_loss
                if multistep_active and args.model_type == 'precision_hybrid_multistep':
                    ms_loss = aux.get('multistep_loss')
                    if ms_loss is not None:
                        loss = loss + args.multistep_aux_weight * ms_loss
                if do_calib and args.model_type in _PRECISION_ALL_TYPES:
                    z2 = aux.get("layer0_attn_z2")
                    if z2 is not None:
                        z2 = z2[:, 1:, :].squeeze(-1)
                        preds = torch.argmax(logits[:, :-1, :], dim=-1)
                        targets = Y[:, :-1]
                        err = (preds != targets).float()
                        m = mask[:, :-1].bool()
                        if m.sum().item() > 0:
                            if args.surprise_calib_max_tokens is not None:
                                idx = m.nonzero(as_tuple=False)
                                if idx.size(0) > args.surprise_calib_max_tokens:
                                    sel = torch.randperm(idx.size(0), device=idx.device)[:args.surprise_calib_max_tokens]
                                    idx = idx[sel]
                                z2_m = z2[idx[:, 0], idx[:, 1]]
                                err_m = err[idx[:, 0], idx[:, 1]]
                            else:
                                z2_m = z2[m]
                                err_m = err[m]
                            logits_err = args.surprise_calib_scale * (z2_m + args.surprise_calib_bias)
                            calib_loss = F.binary_cross_entropy_with_logits(logits_err, err_m)
                            loss = loss + args.surprise_calib_weight * calib_loss
        else:
            X, Y = get_batch(train_data, args.batch_size, block_size, device)
            if args.model_type in _PRECISION_ALL_TYPES:
                with autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    if args.model_type in _PRECISION_HYBRID_TYPES:
                        need_hybrid_aux = td_active or multistep_active
                        fwd_kwargs = dict(return_aux=need_hybrid_aux, return_td_loss=td_active)
                        if args.model_type == 'precision_hybrid_multistep':
                            fwd_kwargs['compute_multistep'] = multistep_active
                        logits, aux = model(X, **fwd_kwargs)
                    else:
                        logits, aux = model(X, return_aux=False)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1))
                if td_active and args.model_type in _PRECISION_HYBRID_TYPES:
                    td_loss = aux.get("td_loss")
                    if td_loss is None:
                        raise ValueError("td_loss missing; enable td_train_only/td_loss_weight and return_td_loss.")
                    if args.td_train_only:
                        loss = td_loss
                    elif args.td_loss_weight > 0:
                        loss = loss + args.td_loss_weight * td_loss
                if multistep_active and args.model_type == 'precision_hybrid_multistep':
                    ms_loss = aux.get('multistep_loss')
                    if ms_loss is not None:
                        loss = loss + args.multistep_aux_weight * ms_loss
            else:
                with autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(X, Y)
            
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        # Update LR each step for warmup/decay
        lr = get_lr(iter_num) if args.lr_decay_iters is not None else args.learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.step()
        
        iter_num += 1
        
        # Simple logging
        if iter_num % 100 == 0:
            dt = time.time() - t0
            t0 = time.time()
            
            # Extract metrics if available
            metrics_str = ""
            if args.model_type in _PRECISION_ALL_TYPES and 'aux' in locals():
                z2 = aux.get("layer0_attn_z2_mean", torch.tensor(0.0)).item()
                K = aux.get("layer0_attn_K_mean", torch.tensor(0.0)).item()
                sem = aux.get("semantic_meaning_score")
                sem_str = ""
                if sem is not None:
                    sem_val = sem.mean().item() if torch.is_tensor(sem) else float(sem)
                    sem_str = f", sem: {sem_val:.4f}"
                td_mean = aux.get("td")
                if td_mean is not None and torch.is_tensor(td_mean):
                    td_val = td_mean.mean().item()
                    td_pred = aux.get("td_loss_pred")
                    if td_pred is not None and torch.is_tensor(td_pred):
                        metrics_str = f" | z2: {z2:.4f}, K: {K:.4f}{sem_str}, TD: {td_val:.4f}, TDpred: {td_pred.item():.4f}, grad_norm: {norm:.4f}"
                    else:
                        metrics_str = f" | z2: {z2:.4f}, K: {K:.4f}{sem_str}, TD: {td_val:.4f}, grad_norm: {norm:.4f}"
                else:
                    metrics_str = f" | z2: {z2:.4f}, K: {K:.4f}{sem_str}, grad_norm: {norm:.4f}"
            else:
                metrics_str = f" | grad_norm: {norm:.4f}"
                
            print(f"step {iter_num}, loss: {loss.item():.4f}{metrics_str}, time: {dt:.2f}s")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal', action='store_true', help="Use run_experiment --normal training defaults.")
    parser.add_argument('--model_type', type=str, required=True, choices=['standard', 'standard_plus', 'precision', 'precision_semantic', 'precision_token', 'precision_hybrid', 'precision_hybrid_memory', 'precision_hybrid_multistep'])
    parser.add_argument('--data_dir', type=str, default=str(paths.DATA_DIR))
    parser.add_argument('--dataset', type=str, choices=['normal', 'shifted', 'noise', 'recursive', 'associative', 'arc2', 'maestro', 'wikitext2', 'wikitext2_sp', 'shiftmix', 'opportunity', 'regime_hsmm', 'instruct'], help="Dataset shorthand (sets data_dir).")
    parser.add_argument('--checkpoint_dir', type=str, default=str(paths.CHECKPOINT_DIR))
    parser.add_argument('--init_from', type=str, default=None, help="Optional checkpoint path to initialize weights.")
    parser.add_argument('--batch_size', type=int, default=32) # Standard small batch
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--block_size', type=int, default=128) # Small context for synthetic
    parser.add_argument('--max_iters', type=int, default=2000)
    parser.add_argument('--eval_interval', type=int, default=250)
    parser.add_argument('--eval_iters', type=int, default=50)
    parser.add_argument('--eval_cudagraph', action='store_true', help="Use CUDA graphs for eval forward (faster on CUDA).")
    parser.add_argument('--learning_rate', type=float, default=3e-3) # Standard transformer LR
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--adam_beta1', type=float, default=0.9)
    parser.add_argument('--adam_beta2', type=float, default=0.999)
    parser.add_argument('--adam_eps', type=float, default=1e-8)
    parser.add_argument('--warmup_iters', type=int, default=0)
    parser.add_argument('--lr_min', type=float, default=0.0)
    parser.add_argument('--lr_decay_iters', type=int, default=None)
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--n_layers', type=int, default=None)
    parser.add_argument('--n_heads', type=int, default=None)
    parser.add_argument('--d_model', type=int, default=None)
    parser.add_argument('--use_normal_precision', action='store_true', help="Use the full precision_transformer.py implementation (not internal).")
    parser.add_argument('--arc2_only_test_output', action='store_true', help="Train only on ARC2 test output tokens.")
    parser.add_argument('--arc2_resample', type=int, default=10, help="Max resample attempts to find ARC2 test output tokens.")
    parser.add_argument('--arc_max_grid', type=int, default=ARC2_MAX_GRID, help="Max ARC grid size for parsing output spans.")
    parser.add_argument('--arc2_eval_iters', type=int, default=2, help="ARC2 eval tasks per split (default 2).")
    parser.add_argument('--arc2_eval_passes', type=int, default=5, help="ARC2 eval passes per task (precision only).")
    parser.add_argument('--arc2_eval_attempts', type=int, default=2, help="ARC2 eval attempts per pass.")
    parser.add_argument('--arc2_eval_temperature', type=float, default=1.0, help="ARC2 eval sampling temperature (attempts > 1).")
    parser.add_argument('--arc2_eval_top_k', type=int, default=10, help="ARC2 eval top-k (attempts > 1).")
    parser.add_argument('--arc2_eval_seed', type=int, default=0, help="ARC2 eval RNG seed.")
    parser.add_argument('--arc2_skip_initial_eval', action='store_true', help="Skip eval at iter 0 for ARC2 to avoid startup pause.")
    parser.add_argument('--force_r', type=float, default=None, help="Force expected-noise R during evaluation.")
    parser.add_argument('--arc2_eval_mode', type=str, default="proxy", choices=["proxy", "final"], help="ARC2 eval mode: proxy uses NLL+z2 correlation, final uses accuracy+z2_auc.")
    parser.add_argument('--surprise_calib', action='store_true', help="Enable surprise calibration loss for precision model.")
    parser.add_argument('--surprise_calib_weight', type=float, default=0.1, help="Weight for surprise calibration loss.")
    parser.add_argument('--surprise_calib_scale', type=float, default=1.0, help="Scale for z2 -> logit in calib loss.")
    parser.add_argument('--surprise_calib_bias', type=float, default=0.0, help="Bias for z2 -> logit in calib loss.")
    parser.add_argument('--surprise_calib_interval', type=int, default=10, help="Apply surprise calibration loss every N steps.")
    parser.add_argument('--surprise_calib_max_tokens', type=int, default=2048, help="Max tokens for calibration loss (subsample if larger).")
    parser.add_argument('--bf16', action='store_true', help="Use BF16 mixed precision on CUDA.")
    parser.add_argument('--compile', action='store_true', help="Use torch.compile for model (precision recommended).")
    parser.add_argument('--pp_control_scan_block_size', type=int, default=None, help="PP: control-scan fused block size (smaller compiles faster; larger may run faster).")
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
    parser.add_argument('--td_freeze_base', action='store_true', help="Freeze base model parameters (hybrid only).")
    parser.add_argument('--td_train_only', action='store_true', help="Train only TD losses (hybrid only).")
    parser.add_argument('--td_loss_weight', type=float, default=0.0, help="Add TD loss to LM loss (hybrid only).")
    parser.add_argument('--td_cp_loss_weight', type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument('--td_cp_pos_weight', type=float, default=None, help=argparse.SUPPRESS)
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
    
    # === Perturbation experiment args ===
    parser.add_argument('--n_memory_tokens', type=int, default=4, help="Number of persistent memory tokens (precision_hybrid_memory only).")
    parser.add_argument('--multistep_aux_weight', type=float, default=0.1, help="Weight for multi-step prediction auxiliary loss (precision_hybrid_multistep only).")
    parser.add_argument('--skip_initial_eval', action='store_true', help="Skip the evaluation at step 0 to speed up training start.")
    # === NEW: Relational Learning System ===
    
    # === ENCODER-DECODER ARCHITECTURE ===
    
    args = parser.parse_args()
    argv = sys.argv[1:]
    def _arg_provided(name):
        return any(a == name or a.startswith(name + "=") for a in argv)

    if args.normal:
        # Mirror run_experiment.py --normal defaults when not explicitly provided.
        if not _arg_provided("--dataset"):
            args.dataset = "normal"
        if not _arg_provided("--d_model"):
            args.d_model = 256
        if not _arg_provided("--n_layers"):
            args.n_layers = 4
        if not _arg_provided("--n_heads"):
            args.n_heads = 8
        if not _arg_provided("--batch_size"):
            args.batch_size = 64
        if not _arg_provided("--learning_rate"):
            args.learning_rate = 3e-4
        if not _arg_provided("--weight_decay"):
            args.weight_decay = 0.01
        if not _arg_provided("--grad_clip"):
            args.grad_clip = 1.0
        if not _arg_provided("--adam_beta1"):
            args.adam_beta1 = 0.9
        if not _arg_provided("--adam_beta2"):
            args.adam_beta2 = 0.999
        if not _arg_provided("--adam_eps"):
            args.adam_eps = 1e-8
        if not _arg_provided("--warmup_iters"):
            args.warmup_iters = 200
        if not _arg_provided("--lr_min"):
            args.lr_min = 0.1 * args.learning_rate
        if not _arg_provided("--max_iters"):
            args.max_iters = 1500
        if not _arg_provided("--eval_interval"):
            args.eval_interval = 100

    if args.dataset:
        if args.dataset == 'arc2':
            args.data_dir = str(paths.DATA_DIR / "arc2")
        elif args.dataset == 'maestro':
            args.data_dir = str(paths.DATA_DIR / "realworld" / "maestro_tokens")
        elif args.dataset == 'wikitext2':
            args.data_dir = str(paths.DATA_DIR / "realworld" / "wikitext2_tokens")
        elif args.dataset == 'wikitext2_sp':
            args.data_dir = str(paths.DATA_DIR / "realworld" / "wikitext2_sp_tokens")
        elif args.dataset == 'shiftmix':
            args.data_dir = str(paths.DATA_DIR / "realworld" / "shiftmix_wt2_ptb")
        elif args.dataset == 'opportunity':
            args.data_dir = str(paths.DATA_DIR / "realworld" / "opportunity_tokens")
        elif args.dataset == 'regime_hsmm':
            args.data_dir = str(paths.DATA_DIR / "synthetic_regime_hsmm_tokens")
        elif args.dataset == 'instruct':
            args.data_dir = str(paths.DATA_DIR / "Instruct")
        else:
            args.data_dir = str(paths.DATA_DIR)
    if not _arg_provided("--vocab_size"):
        meta_path = os.path.join(args.data_dir, "dataset_meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta_vocab = meta.get("vocab_size")
                if isinstance(meta_vocab, int):
                    args.vocab_size = meta_vocab
            except Exception:
                pass

    if args.lr_decay_iters is None:
        args.lr_decay_iters = args.max_iters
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
    
    print("\nTRAINING HYPERPARAMS")
    print("-" * 60)
    print(f"model_type        : {args.model_type}")
    print(f"data_dir          : {args.data_dir}")
    print(f"vocab_size        : {args.vocab_size}")
    print(f"d_model           : {args.d_model}")
    print(f"n_layers          : {args.n_layers}")
    print(f"n_heads           : {args.n_heads}")
    print(f"block_size        : {args.block_size}")
    print(f"batch_size        : {args.batch_size}")
    print(f"learning_rate     : {args.learning_rate}")
    print(f"weight_decay      : {args.weight_decay}")
    print(f"grad_clip         : {args.grad_clip}")
    print(f"adam_beta1        : {args.adam_beta1}")
    print(f"adam_beta2        : {args.adam_beta2}")
    print(f"adam_eps          : {args.adam_eps}")
    print(f"warmup_iters      : {args.warmup_iters}")
    print(f"lr_min            : {args.lr_min}")
    print(f"lr_decay_iters    : {args.lr_decay_iters}")
    print(f"max_iters         : {args.max_iters}")
    print(f"eval_interval     : {args.eval_interval}")
    print(f"seed              : {args.seed}")
    if args.model_type in _PRECISION_HYBRID_TYPES:
        print(f"td_loss_weight    : {args.td_loss_weight}")
        if args.td_loss_w_pred is not None:
            print(f"td_loss_w_pred    : {args.td_loss_w_pred}")
    if args.arc2_only_test_output or os.path.basename(os.path.normpath(args.data_dir)).lower() == "arc2":
        print(f"arc2_only_test_output : {args.arc2_only_test_output}")
        print(f"arc2_eval_iters       : {args.arc2_eval_iters}")
        print(f"arc2_eval_passes      : {args.arc2_eval_passes}")
        print(f"arc2_eval_attempts    : {args.arc2_eval_attempts}")
        print(f"arc2_eval_temperature : {args.arc2_eval_temperature}")
        print(f"arc2_eval_top_k       : {args.arc2_eval_top_k}")
        print(f"arc2_eval_seed        : {args.arc2_eval_seed}")
    print("-" * 60 + "\n")

    train(args)
