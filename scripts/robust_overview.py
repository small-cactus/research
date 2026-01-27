import os
import sys
import math
import json
import time
import re
import inspect
import argparse
from dataclasses import dataclass
import types
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# Import eval code (required by request)
import evaluate as eval_script

from src.utils import paths
from src.utils.checkpoints import normalize_state_dict
from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.standard_transformer_plus import StandardPlusTransformer, StandardPlusConfig
from src.models.precision_transformer_internal import PPTransformerLM, PPConfig


def _print_header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def _read_training_hparams():
    candidates = [
        os.path.join(ROOT, "train_debug.txt"),
        os.path.join(ROOT, "outputs", "logs", "exp_a.log"),
        os.path.join(ROOT, "outputs", "logs", "exp_b.log"),
        os.path.join(ROOT, "outputs", "logs", "debug_log.txt"),
    ]
    kv = {}
    pattern = re.compile(r"^\s*([a-zA-Z0-9_]+)\s*:\s*([^\s]+)\s*$")
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            # Some logs may be UTF-16/UTF-8-BOM or contain non-UTF8 bytes.
            with open(path, "rb") as f:
                data = f.read()
            if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
                text = data.decode("utf-16", errors="ignore")
            elif data.startswith(b"\xef\xbb\xbf"):
                text = data.decode("utf-8-sig", errors="ignore")
            else:
                text = data.decode("utf-8", errors="ignore")
            for line in text.splitlines():
                m = pattern.match(line)
                if not m:
                    continue
                key, val = m.group(1), m.group(2)
                if key in ("d_model", "n_layers", "n_heads", "block_size", "vocab_size",
                           "batch_size", "learning_rate", "weight_decay", "max_iters", "eval_interval"):
                    try:
                        kv[key] = int(val)
                    except ValueError:
                        try:
                            kv[key] = float(val)
                        except ValueError:
                            pass
        except OSError:
            continue
    return kv


def _infer_precision_config(state, hparams):
    tok = state.get("tok_emb.weight", None)
    pos = state.get("pos_emb.weight", None)
    if tok is None or pos is None:
        raise RuntimeError("Precision checkpoint missing tok_emb/pos_emb weights")
    vocab_size, d_model = tok.shape
    max_seq_len = pos.shape[0]

    # n_layers
    layer_ids = []
    for k in state.keys():
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_ids.append(int(parts[1]))
    n_layers = (max(layer_ids) + 1) if layer_ids else 1

    # d_ff from MLP if present
    d_ff = None
    for k, v in state.items():
        if k.endswith("mlp.fc1.weight") and v.ndim == 2:
            d_ff = v.shape[0]
            break
    if d_ff is None:
        d_ff = PPConfig.d_ff

    # n_heads fallback
    n_heads = hparams.get("n_heads")
    if n_heads is None:
        for cand in (8, 4, 2, 1):
            if d_model % cand == 0:
                n_heads = cand
                break
    if n_heads is None:
        n_heads = 1

    cfg = PPConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
    )
    return cfg


def _infer_standard_config(state, hparams):
    tok = state.get("transformer.wte.weight", None)
    pos = state.get("transformer.wpe.weight", None)
    if tok is None or pos is None:
        raise RuntimeError("Standard checkpoint missing wte/wpe weights")
    vocab_size, d_model = tok.shape
    max_seq_len = pos.shape[0]

    layer_ids = []
    for k in state.keys():
        if k.startswith("transformer.h."):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_ids.append(int(parts[2]))
    n_layers = (max(layer_ids) + 1) if layer_ids else 1

    d_ff = None
    for k, v in state.items():
        if k.endswith("mlp.c_fc.weight") and v.ndim == 2:
            d_ff = v.shape[0]
            break
    if d_ff is None:
        d_ff = StandardConfig.d_ff

    n_heads = hparams.get("n_heads")
    if n_heads is None:
        for cand in (8, 4, 2, 1):
            if d_model % cand == 0:
                n_heads = cand
                break
    if n_heads is None:
        n_heads = 1

    cfg = StandardConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
    )
    return cfg


def _load_state(path):
    state = torch.load(path, map_location="cpu")
    return normalize_state_dict(state)


def _ensure_standard_plus_trained(cfg, hparams, focused=False):
    ckpt_path = os.path.join(paths.CHECKPOINT_DIR, "standard_plus_best.pt")
    if os.path.exists(ckpt_path):
        return ckpt_path

    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "train.py"),
        "--model_type",
        "standard_plus",
        "--data_dir",
        str(paths.DATA_DIR),
        "--vocab_size",
        str(cfg.vocab_size),
        "--d_model",
        str(cfg.d_model),
        "--n_layers",
        str(cfg.n_layers),
        "--n_heads",
        str(cfg.n_heads),
        "--block_size",
        str(cfg.max_seq_len),
    ]

    if "batch_size" in hparams:
        cmd += ["--batch_size", str(int(hparams["batch_size"]))]
    if "learning_rate" in hparams:
        cmd += ["--learning_rate", str(float(hparams["learning_rate"]))]
    if "weight_decay" in hparams:
        cmd += ["--weight_decay", str(float(hparams["weight_decay"]))]
    # Standard training defaults: max_iters=1500 for normal mode
    cmd += ["--max_iters", "1500"]
    cmd += ["--eval_interval", "100"]
    # Keep eval_interval aligned with standard defaults (100) unless explicitly larger.
    if "eval_interval" in hparams and int(hparams["eval_interval"]) >= 100:
        cmd += ["--eval_interval", str(int(hparams["eval_interval"]))]

    if not focused:
        print("\n[standard_plus] checkpoint missing; training with normal config...")
        print(" ".join(cmd))
    if focused:
        os.makedirs(paths.LOGS_DIR, exist_ok=True)
        with open(os.path.join(paths.LOGS_DIR, "standard_plus_train.log"), "w", encoding="utf-8") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=f)
    else:
        subprocess.run(cmd, check=True)
    return ckpt_path


def _load_state_flexible(model, state):
    model_state = model.state_dict()
    load_dict = {}
    mismatched = []
    unexpected = []
    missing = []

    for k, v in state.items():
        if k not in model_state:
            unexpected.append(k)
            continue
        if model_state[k].shape == v.shape:
            load_dict[k] = v
        else:
            mismatched.append((k, tuple(v.shape), tuple(model_state[k].shape)))

    # No special mapping for internal model; all dims must match.

    missing = [k for k in model_state.keys() if k not in load_dict]

    model.load_state_dict(load_dict, strict=False)

    return {
        "loaded": len(load_dict),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "mismatched": len(mismatched),
        "mismatched_examples": mismatched[:5],
    }


def _precision_forward_supports(model):
    supports = {"state_in": False, "return_state": False, "force_r_value": False}
    try:
        sig = inspect.signature(model.forward)
        supports["state_in"] = "state_in" in sig.parameters
        supports["return_state"] = "return_state" in sig.parameters
        supports["force_r_value"] = "force_r_value" in sig.parameters
    except (TypeError, ValueError):
        pass
    return supports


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


def _mini_eval(
    model,
    data,
    block_size,
    max_steps,
    device,
    model_type,
    force_r=None,
    reset_mode="reset_never",
):
    model.eval()
    total_loss = 0.0
    steps = 0
    pos_loss_acc = torch.zeros(block_size, device=device)
    pos_counts = torch.zeros(block_size, device=device)

    all_z2 = []
    all_c = []
    all_K = []
    all_R = []
    all_entropy = []
    all_nll = []

    state = None
    supports = _precision_forward_supports(model) if model_type == "precision" else None

    for i in range(max_steps):
        if model_type == "precision" and reset_mode in ("reset_per_batch", "reset_per_block"):
            state = None
        start_idx = i * block_size
        if start_idx + block_size >= len(data):
            break

        x = torch.from_numpy(data[start_idx:start_idx + block_size].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(data[start_idx + 1:start_idx + 1 + block_size].astype(np.int64)).unsqueeze(0).to(device)

        with torch.no_grad():
            if model_type == "precision":
                kwargs = {"return_aux": True, "return_full_states": True}
                if supports["state_in"]:
                    kwargs["state_in"] = state
                if supports["force_r_value"] and force_r is not None:
                    kwargs["force_r_value"] = force_r
                if supports["return_state"]:
                    kwargs["return_state"] = True
                out = model(x, **kwargs)
                if supports["return_state"]:
                    logits, aux, state_out = out
                    state = _detach_state(state_out)
                else:
                    logits, aux = out
                    state = None
            else:
                logits, _ = model(x)
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                entropy = -(probs * log_probs).sum(dim=-1)
                all_entropy.append(entropy.cpu().numpy().ravel())

            B, T, V = logits.shape
            loss_flat = F.cross_entropy(logits.view(-1, V), y.view(-1), reduction="none")
            loss_t = loss_flat.view(B, T)

            pos_loss_acc += loss_t.sum(dim=0)
            pos_counts += B
            total_loss += loss_t.mean().item()
            steps += 1

            all_nll.append(loss_t.cpu().numpy().ravel())

            if model_type == "precision":
                z2 = aux.get("layer0_attn_z2", None)
                c_val = aux.get("layer0_attn_c", None)
                K_val = aux.get("layer0_attn_K", None)
                R_val = aux.get("layer0_attn_R_minus", None)
                if z2 is not None:
                    all_z2.append(z2.cpu().numpy().ravel())
                if c_val is not None:
                    all_c.append(c_val.cpu().numpy().ravel())
                if K_val is not None:
                    all_K.append(K_val.cpu().numpy().ravel())
                if R_val is not None:
                    all_R.append(R_val.cpu().numpy().ravel())

    if steps == 0:
        steps = 1
    avg_loss = total_loss / steps
    perplexity = float(np.exp(avg_loss))

    avg_pos_loss = (pos_loss_acc / max(pos_counts.min().item(), 1)).cpu().numpy()
    start_idx = int(block_size * 0.1)
    end_idx = int(block_size * 0.9)
    if start_idx == 0:
        start_idx = 1
    loss_start = float(avg_pos_loss[:start_idx].mean())
    loss_end = float(avg_pos_loss[end_idx:].mean())
    adaptation_delta = loss_start - loss_end

    def _safe_mean(arrs):
        if not arrs:
            return None
        return float(np.concatenate(arrs).mean())

    def _safe_quantiles(arrs, qs):
        if not arrs:
            return None
        data = np.concatenate(arrs)
        return {q: float(np.quantile(data, q)) for q in qs}

    def _safe_frac_gt(arrs, thresh):
        if not arrs:
            return None
        data = np.concatenate(arrs)
        return float((data > thresh).mean())

    metrics = {
        "loss": float(avg_loss),
        "perplexity": perplexity,
        "adaptation_delta": float(adaptation_delta),
        "loss_start": loss_start,
        "loss_end": loss_end,
        "mean_z2": _safe_mean(all_z2),
        "mean_c": _safe_mean(all_c),
        "mean_K": _safe_mean(all_K),
        "mean_R": _safe_mean(all_R),
        "mean_entropy": _safe_mean(all_entropy),
        "mean_nll": _safe_mean(all_nll),
        "c_quantiles": _safe_quantiles(all_c, [0.5, 0.9, 0.99]),
        "z2_quantiles": _safe_quantiles(all_z2, [0.5, 0.9, 0.99]),
        "R_quantiles": _safe_quantiles(all_R, [0.5, 0.9, 0.99]),
        "c_frac_gt_0_5": _safe_frac_gt(all_c, 0.5),
        "steps": steps,
    }
    return metrics


def _make_control_model(cfg, state, mode, device, mode_params=None, enabled_layers=None):
    """
    mode: "updates_on", "updates_off", "control_off"
    - updates_off: static control (no M/V/E/logR/P updates), constant K based on init
    - control_off: use u (K=1) and suppress control stats
    """
    if mode_params is None:
        mode_params = {}
    model = PPTransformerLM(cfg).to(device)
    load_info = _load_state_flexible(model, state)

    if mode == "updates_on" and enabled_layers is None:
        return model, load_info

    def _gated_fuse_custom(self, s, u, u_hat, G_seq, init_states):
        if enabled_layers is not None and getattr(self, "_layer_idx", None) not in enabled_layers:
            mode_local = "disabled_layer"
        else:
            mode_local = mode
        if mode_local in ("attn_only", "mlp_only"):
            phase = getattr(self, "_phase", None)
            if (mode_local == "attn_only" and phase != "attn") or (mode_local == "mlp_only" and phase != "mlp"):
                mode_local = "control_off"

        eps = u - u_hat
        e = (eps * eps).mean(dim=-1, keepdim=True)
        phi = (u * u).mean(dim=-1, keepdim=True)

        if self.cfg.detach_gates:
            e_g = e.detach()
            phi_g = phi.detach()
            G_g = G_seq.detach()
        else:
            e_g, phi_g, G_g = e, phi, G_seq

        B, T, _ = e_g.shape
        device = e_g.device
        dtype = e_g.dtype

        if mode_local == "control_off":
            K_seq = torch.ones_like(e_g)
            z2_seq = torch.zeros_like(e_g)
            c_seq = torch.zeros_like(e_g)
            Rm_seq = torch.full((B, T, 1), float(self.cfg.R0), device=device, dtype=dtype)
            Rp_seq = Rm_seq.clone()
            P_seq = torch.full((B, T, 1), float(self.cfg.P0), device=device, dtype=dtype)
            M_seq = torch.full((B, T, 1), float(self.cfg.M0), device=device, dtype=dtype)
            V_seq = torch.full((B, T, 1), float(self.cfg.V0), device=device, dtype=dtype)
            E_seq = torch.full((B, T, 1), float(self.cfg.E0), device=device, dtype=dtype)
            u_fused = u
        else:
            force_c = mode_params.get("c_value") if mode_local == "constant_c" and mode_params else None
            force_K = mode_params.get("K_value") if mode_local == "constant_K" and mode_params else None
            if mode_local == "updates_off":
                freeze_P = True
                freeze_M = True
                freeze_V = True
                freeze_E = True
                freeze_R_update = True
                force_R_const = True
                override_Q1 = 0.0
            elif mode_local == "disabled_layer":
                freeze_P = True
                freeze_M = True
                freeze_V = True
                freeze_E = True
                freeze_R_update = True
                force_R_const = True
                override_Q1 = 0.0
            else:
                freeze_P = True if mode_local in ("no_P_update", "constant_P") else False
                freeze_M = (mode_local == "no_M_update")
                freeze_V = (mode_local == "no_V_update")
                freeze_E = False
                freeze_R_update = False
                force_R_const = True if mode_local == "constant_R" else False
                override_Q1 = 0.0 if mode_local == "constant_Q" else None

            K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq = _control_scan_custom(
                e_seq=e_g,
                phi_seq=phi_g,
                G_seq=G_g,
                init_states=init_states,
                cfg=self.cfg,
                force_c=force_c,
                force_K=force_K,
                freeze_P=freeze_P,
                override_Q1=override_Q1,
                force_R_const=force_R_const,
                freeze_R_update=freeze_R_update,
                freeze_M=freeze_M,
                freeze_V=freeze_V,
                freeze_E=freeze_E,
            )

            if mode_local == "no_u_fused":
                u_fused = u_hat
            else:
                K_apply = K_seq.detach() if self.cfg.detach_gates else K_seq
                u_fused = u_hat + K_apply * (u - u_hat)
            if mode_local == "no_s_update":
                u_fused = torch.zeros_like(u_fused)

        s_new = s + u_fused

        aux = {
            "e_mean": e.mean().detach(),
            "phi_mean": phi.mean().detach(),
            "z2_mean": z2_seq.mean().detach(),
            "K_mean": K_seq.mean().detach(),
            "c_mean": c_seq.mean().detach(),
            "R_minus_mean": Rm_seq.mean().detach(),
            "R_plus_mean": Rp_seq.mean().detach(),
            "P_mean": P_seq.mean().detach(),
            "M_mean": M_seq.mean().detach(),
            "V_mean": V_seq.mean().detach(),
            "E_mean": E_seq.mean().detach(),
        }

        aux_full = {
            "e": e.detach(),
            "phi": phi.detach(),
            "z2": z2_seq.detach(),
            "K": K_seq.detach(),
            "c": c_seq.detach(),
            "R_minus": Rm_seq.detach(),
            "R_plus": Rp_seq.detach(),
            "P": P_seq.detach(),
            "M": M_seq.detach(),
            "V": V_seq.detach(),
            "E": E_seq.detach(),
        }

        return s_new, aux, aux_full

    def _forward_with_phase(self, s, G_seq, return_full_states=False):
        B, T, _ = s.shape
        device = s.device
        dtype = s.dtype

        aux_all = {}
        # Attention sublayer
        x = self.ln1(s)
        u = self.attn(x)
        u_hat = self.pred_attn(x)
        init_attn = {
            "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
            "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
            "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
            "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
            "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        }
        self._phase = "attn"
        s, aux, aux_full = self._gated_fuse(s, u, u_hat, G_seq, init_attn)
        aux_all.update({f"attn_{k}": v for k, v in aux.items()})
        if return_full_states:
            for k, v in aux_full.items():
                aux_all[f"attn_{k}"] = v

        # MLP sublayer
        x = self.ln2(s)
        u = self.mlp(x)
        u_hat = self.pred_mlp(x)
        init_mlp = {
            "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
            "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
            "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
            "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
            "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        }
        self._phase = "mlp"
        s, aux, aux_full = self._gated_fuse(s, u, u_hat, G_seq, init_mlp)
        aux_all.update({f"mlp_{k}": v for k, v in aux.items()})
        if return_full_states:
            for k, v in aux_full.items():
                aux_all[f"mlp_{k}"] = v

        return s, aux_all

    for li, blk in enumerate(model.blocks):
        blk._layer_idx = li
        blk._gated_fuse = types.MethodType(_gated_fuse_custom, blk)
        if mode in ("attn_only", "mlp_only"):
            blk.forward = types.MethodType(_forward_with_phase, blk)

    return model, load_info


def _compute_causal_ema(x, lam):
    # x: [T] or [N]
    out = np.zeros_like(x)
    prev = 0.0
    for i in range(len(x)):
        prev = (1.0 - lam) * prev + lam * x[i]
        out[i] = prev
    return out


def _clamp_log(x, min_log, max_log):
    x = torch.clamp(x, min=1e-12)
    lx = torch.log(x)
    return torch.clamp(lx, min=min_log, max=max_log)


def _control_scan_custom(
    e_seq,
    phi_seq,
    G_seq,
    init_states,
    cfg,
    force_c=None,
    force_K=None,
    freeze_P=False,
    override_Q1=None,
    force_R_const=False,
    freeze_M=False,
    freeze_V=False,
    freeze_E=False,
    freeze_R_update=False,
):
    B, T, _ = e_seq.shape
    device = e_seq.device
    dtype = e_seq.dtype

    K_seq = torch.empty_like(e_seq)
    z2_seq = torch.empty_like(e_seq)
    c_seq = torch.empty_like(e_seq)
    Rm_seq = torch.empty_like(e_seq)
    Rp_seq = torch.empty_like(e_seq)
    P_seq = torch.empty_like(e_seq)
    M_seq = torch.empty_like(e_seq)
    V_seq = torch.empty_like(e_seq)
    E_seq = torch.empty_like(e_seq)

    logR = _clamp_log(init_states["R"], -cfg.max_log_var, cfg.max_log_var)
    P = torch.clamp(init_states["P"], min=cfg.min_var)
    M = init_states["M"]
    V = torch.clamp(init_states["V"], min=0.0)
    E = torch.clamp(init_states["E"], min=0.0)

    for t in range(T):
        R_minus = torch.exp(torch.clamp(logR, -cfg.max_log_var, cfg.max_log_var))
        R_minus = torch.clamp(R_minus, min=cfg.min_var)
        e_t = e_seq[:, t:t+1, :]
        phi_t = phi_seq[:, t:t+1, :]
        G_t = G_seq[:, t:t+1, :]

        z2 = e_t / R_minus
        if not freeze_E:
            E = (1.0 - cfg.lam_E) * E + cfg.lam_E * phi_t
        if not freeze_M:
            M = (1.0 - cfg.lam_M) * M + cfg.lam_M * z2
        if not freeze_V:
            diff = z2 - 1.0
            V = (1.0 - cfg.lam_V) * V + cfg.lam_V * (diff * diff)
            V = torch.clamp(V, min=0.0)

        if force_c is not None:
            c = torch.full_like(z2, float(force_c))
        else:
            c = torch.sigmoid(cfg.alpha * (M - cfg.beta) + cfg.gamma * (V - cfg.v0))

        q1 = cfg.Q1 if override_Q1 is None else float(override_Q1)
        Q = cfg.Q0 + q1 * c
        if freeze_P:
            P_prior = init_states["P"] + Q
        else:
            P_prior = P + Q

        K = P_prior / torch.clamp(P_prior + R_minus, min=cfg.min_var)
        if force_K is not None:
            K = torch.full_like(K, float(force_K))

        if force_R_const:
            R_plus = R_minus
        elif freeze_R_update or cfg.eta_R == 0.0:
            R_plus = R_minus
        else:
            update = E * G_t * (z2 - 1.0)
            logR = torch.clamp(logR + cfg.eta_R * update, -cfg.max_log_var, cfg.max_log_var)
            R_plus = torch.exp(torch.clamp(logR, -cfg.max_log_var, cfg.max_log_var))

        if freeze_P:
            P = init_states["P"]
        else:
            P = torch.clamp((1.0 - K) * P_prior, min=cfg.min_var)

        K_seq[:, t:t+1, :] = K
        z2_seq[:, t:t+1, :] = z2
        c_seq[:, t:t+1, :] = c
        Rm_seq[:, t:t+1, :] = R_minus
        Rp_seq[:, t:t+1, :] = R_plus
        P_seq[:, t:t+1, :] = P
        M_seq[:, t:t+1, :] = M
        V_seq[:, t:t+1, :] = V
        E_seq[:, t:t+1, :] = E

    return K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq


def _safe_corr(a, b):
    if a is None or b is None:
        return None
    if len(a) < 3 or len(b) < 3:
        return None
    if len(a) != len(b):
        n = min(len(a), len(b))
        a = a[:n]
        b = b[:n]
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = ~np.isnan(a) & ~np.isnan(b) & ~np.isinf(a) & ~np.isinf(b)
    if mask.sum() < 3:
        return None
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _compute_stats(arr):
    if arr is None or len(arr) == 0:
        return None
    arr = arr.astype(np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.quantile(arr, 0.5)),
        "p90": float(np.quantile(arr, 0.9)),
        "p99": float(np.quantile(arr, 0.99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _compute_c_frac(arr, thresh=0.5):
    if arr is None or len(arr) == 0:
        return None
    return float((arr > thresh).mean())


def _write_token_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("loss_t,c_t,K_t,Q_t,P_t,R_t,z2_t,delta_t,bar_t,G_t\n")
        for row in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + "\n")


def _slice_tokens(data, total_tokens):
    total_tokens = min(total_tokens, len(data) - 1)
    return np.array(data[:total_tokens], dtype=np.int64)


def _inject_random(tokens, vocab_size, rate, rng):
    if rate <= 0:
        return tokens
    mask = rng.random(tokens.shape) < rate
    if mask.any():
        tokens = tokens.copy()
        tokens[mask] = rng.integers(0, vocab_size, size=mask.sum(), dtype=np.int64)
    return tokens


def _corrupt_blocks(tokens, vocab_size, block_len, rate, rng):
    if rate <= 0 or block_len <= 0:
        return tokens
    tokens = tokens.copy()
    n_blocks = max(1, int(len(tokens) * rate / block_len))
    for _ in range(n_blocks):
        start = int(rng.integers(0, max(1, len(tokens) - block_len)))
        tokens[start:start + block_len] = rng.integers(0, vocab_size, size=block_len, dtype=np.int64)
    return tokens


def _permute_tokens(tokens, vocab_size, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(vocab_size)
    return perm[tokens]


def _alternating_blocks(normal_tokens, shifted_tokens, block_size, period):
    total = min(len(normal_tokens), len(shifted_tokens))
    blocks = total // block_size
    out = []
    for b in range(blocks):
        src = normal_tokens if (b // period) % 2 == 0 else shifted_tokens
        out.append(src[b * block_size:(b + 1) * block_size])
    return np.concatenate(out, axis=0)


def _focused_eval_run(
    model,
    cfg,
    data,
    dataset_name,
    model_type,
    eval_mode,
    reset_mode,
    train_meta,
    max_steps=40,
    token_slice_len=128,
):
    device = next(model.parameters()).device
    supports = _precision_forward_supports(model) if model_type == "precision" else None

    total_loss = 0.0
    steps = 0
    pos_loss_acc = torch.zeros(cfg.max_seq_len, device=device)
    pos_counts = torch.zeros(cfg.max_seq_len, device=device)

    entropy_list = []
    brier_list = []
    conf_list = []
    correct_list = []

    top1 = 0
    top5 = 0
    total_tokens = 0

    # Internal stats storage
    per_layer = {}
    loss_t_all = []
    state = None

    for i in range(max_steps):
        if model_type == "precision" and reset_mode in ("per_batch", "per_block"):
            state = None

        start_idx = i * cfg.max_seq_len
        if start_idx + cfg.max_seq_len >= len(data):
            break

        x = torch.from_numpy(data[start_idx:start_idx + cfg.max_seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(data[start_idx + 1:start_idx + 1 + cfg.max_seq_len].astype(np.int64)).unsqueeze(0).to(device)

        with torch.no_grad():
            if model_type == "precision":
                kwargs = {"return_aux": True, "return_full_states": True}
                if supports["state_in"]:
                    kwargs["state_in"] = state
                if supports["return_state"]:
                    kwargs["return_state"] = True
                out = model(x, **kwargs)
                if supports["return_state"]:
                    logits, aux, state_out = out
                    state = _detach_state(state_out)
                else:
                    logits, aux = out
                    state = None
            else:
                logits, _ = model(x)
                aux = {}

            B, T, V = logits.shape
            loss_flat = F.cross_entropy(logits.view(-1, V), y.view(-1), reduction="none")
            loss_t = loss_flat.view(B, T)
            loss_t_all.append(loss_t.cpu().numpy().ravel())

            pos_loss_acc += loss_t.sum(dim=0)
            pos_counts += B
            total_loss += loss_t.mean().item()
            steps += 1

            # Accuracy
            topk = torch.topk(logits, k=5, dim=-1).indices
            top1 += (topk[..., :1] == y.unsqueeze(-1)).sum().item()
            top5 += (topk == y.unsqueeze(-1)).sum().item()
            total_tokens += y.numel()

            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1)
            entropy_list.append(entropy.cpu().numpy().ravel())

            p_correct = probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            sum_p2 = (probs * probs).sum(dim=-1)
            brier = sum_p2 - 2 * p_correct + 1.0
            brier_list.append(brier.cpu().numpy().ravel())

            conf = probs.max(dim=-1).values
            conf_list.append(conf.cpu().numpy().ravel())
            correct_list.append((topk[..., 0] == y).cpu().numpy().ravel())

            if model_type == "precision":
                # collect per-layer stats (attn only)
                for li in range(cfg.n_layers):
                    key_prefix = f"layer{li}_attn_"
                    z2 = aux.get(key_prefix + "z2", None)
                    K = aux.get(key_prefix + "K", None)
                    c = aux.get(key_prefix + "c", None)
                    Rm = aux.get(key_prefix + "R_minus", None)
                    P = aux.get(key_prefix + "P", None)
                    delta = aux.get(f"layer{li}_delta", None)
                    if z2 is None or K is None or c is None or Rm is None or P is None or delta is None:
                        continue
                    # Flatten
                    z2_np = z2.cpu().numpy().ravel()
                    K_np = K.cpu().numpy().ravel()
                    c_np = c.cpu().numpy().ravel()
                    R_np = Rm.cpu().numpy().ravel()
                    P_np = P.cpu().numpy().ravel()
                    delta_np = delta.cpu().numpy().ravel()
                    bar_np = _compute_causal_ema(delta_np, cfg.lam_delta)
                    G_np = 1.0 / (1.0 + np.exp(-cfg.k_g * (delta_np - bar_np)))
                    Q_np = cfg.Q0 + cfg.Q1 * c_np
                    dmb = delta_np - bar_np

                    layer = per_layer.setdefault(li, {})
                    for k, arr in {
                        "z2": z2_np, "K": K_np, "c": c_np, "R": R_np, "P": P_np,
                        "delta": delta_np, "bar": bar_np, "dmb": dmb, "G": G_np, "Q": Q_np,
                    }.items():
                        layer.setdefault(k, []).append(arr)

    if steps == 0:
        steps = 1

    avg_loss = total_loss / steps
    perplexity = float(np.exp(avg_loss))
    bpc = float(avg_loss / math.log(2.0))

    avg_pos_loss = (pos_loss_acc / max(pos_counts.min().item(), 1)).cpu().numpy()
    start_idx = int(cfg.max_seq_len * 0.1)
    end_idx = int(cfg.max_seq_len * 0.9)
    if start_idx == 0:
        start_idx = 1
    loss_start = float(avg_pos_loss[:start_idx].mean())
    loss_end = float(avg_pos_loss[end_idx:].mean())
    adaptation_delta = loss_start - loss_end

    def _concat(lst):
        if not lst:
            return None
        return np.concatenate(lst)

    loss_t_all = _concat(loss_t_all)
    entropy_all = _concat(entropy_list)
    brier_all = _concat(brier_list)
    conf_all = _concat(conf_list)
    correct_all = _concat(correct_list)

    # ECE (10 bins)
    ece = None
    reliability_bins = None
    nll_by_conf = None
    if conf_all is not None and correct_all is not None:
        bins = np.linspace(0.0, 1.0, 11)
        ece_val = 0.0
        rel = []
        for bi in range(10):
            lo, hi = bins[bi], bins[bi + 1]
            mask = (conf_all >= lo) & (conf_all < hi)
            if mask.sum() == 0:
                rel.append({"lo": float(lo), "hi": float(hi), "acc": None, "conf": None, "count": 0})
                continue
            acc = correct_all[mask].mean()
            conf = conf_all[mask].mean()
            nll = float(np.mean(loss_t_all[mask])) if loss_t_all is not None else None
            ece_val += (mask.sum() / len(conf_all)) * abs(acc - conf)
            rel.append({
                "lo": float(lo),
                "hi": float(hi),
                "acc": float(acc),
                "conf": float(conf),
                "mean_nll": nll,
                "count": int(mask.sum()),
            })
        ece = float(ece_val)
        reliability_bins = rel
        nll_by_conf = rel

    # Calibration segments (early vs late)
    calibration_segments = None
    if conf_all is not None and correct_all is not None and len(conf_all) > 10:
        seg_len = max(1, len(conf_all) // 10)
        early_idx = slice(0, seg_len)
        late_idx = slice(len(conf_all) - seg_len, len(conf_all))
        def _seg_metrics(idx):
            conf = conf_all[idx]
            corr = correct_all[idx]
            bins = np.linspace(0.0, 1.0, 11)
            ece_val = 0.0
            for bi in range(10):
                lo, hi = bins[bi], bins[bi + 1]
                mask = (conf >= lo) & (conf < hi)
                if mask.sum() == 0:
                    continue
                acc = corr[mask].mean()
                cmean = conf[mask].mean()
                ece_val += (mask.sum() / len(conf)) * abs(acc - cmean)
            return {
                "ece": float(ece_val),
                "brier": float(np.mean(brier_all[idx])) if brier_all is not None else None,
                "entropy": float(np.mean(entropy_all[idx])) if entropy_all is not None else None,
                "top1": float(corr.mean()),
            }
        calibration_segments = {
            "early": _seg_metrics(early_idx),
            "late": _seg_metrics(late_idx),
        }

    # Internal aggregated stats
    internal = None
    coupling = None
    stability = None
    coupling_lagged = None
    spike_metrics = None
    if model_type == "precision" and per_layer:
        agg = {}
        for k in ("z2", "K", "c", "R", "P", "delta", "bar", "dmb", "G", "Q"):
            arrays = []
            for li in per_layer:
                if k in per_layer[li]:
                    arrays.extend(per_layer[li][k])
            agg[k] = _concat(arrays)

        internal = {"layers": {}, "agg": {}}
        for li in per_layer:
            layer_stats = {}
            for k, arrays in per_layer[li].items():
                arr = _concat(arrays)
                stats = _compute_stats(arr)
                if k == "c":
                    stats["frac_gt_0_5"] = _compute_c_frac(arr, 0.5)
                layer_stats[k] = stats
            internal["layers"][str(li)] = layer_stats

        for k, arr in agg.items():
            stats = _compute_stats(arr)
            if k == "c":
                stats["frac_gt_0_5"] = _compute_c_frac(arr, 0.5)
            internal["agg"][k] = stats

        coupling = {
            "corr_c_K": _safe_corr(agg["c"], agg["K"]),
            "corr_c_loss": _safe_corr(agg["c"], loss_t_all),
            "corr_K_loss": _safe_corr(agg["K"], loss_t_all),
            "corr_dmb_c": _safe_corr(agg["dmb"], agg["c"]),
            "corr_dmb_K": _safe_corr(agg["dmb"], agg["K"]),
            "corr_z2_c": _safe_corr(agg["z2"], agg["c"]),
            "corr_z2_K": _safe_corr(agg["z2"], agg["K"]),
        }

        # Lagged correlations corr(c_t, loss_{t+k}) for k in [-8..8]
        if loss_t_all is not None:
            lag_corrs = {}
            best = {"lag": None, "corr": None}
            for lag in range(-8, 9):
                if lag == 0:
                    a = agg["c"]
                    b = loss_t_all
                elif lag > 0:
                    a = agg["c"][:-lag]
                    b = loss_t_all[lag:]
                else:
                    a = agg["c"][-lag:]
                    b = loss_t_all[:lag]
                corr = _safe_corr(a, b)
                lag_corrs[str(lag)] = corr
                if corr is not None and (best["corr"] is None or corr > best["corr"]):
                    best = {"lag": lag, "corr": corr}
            coupling_lagged = {"lag_corrs": lag_corrs, "best": best}

        # Spike-aligned deltas (top 1% loss)
        if loss_t_all is not None and len(loss_t_all) > 10:
            thresh = np.quantile(loss_t_all, 0.99)
            spikes = np.where(loss_t_all >= thresh)[0]
            if len(spikes) > 0:
                c_arr = agg["c"]
                k_arr = agg["K"]
                r_arr = agg["R"]
                c_mean = np.mean(c_arr)
                k_mean = np.mean(k_arr)
                r_mean = np.mean(r_arr)
                spike_metrics = {
                    "delta_c": float(np.mean(c_arr[spikes] - c_mean)),
                    "delta_K": float(np.mean(k_arr[spikes] - k_mean)),
                    "delta_R": float(np.mean(r_arr[spikes] - r_mean)),
                }

        stability = {
            "count_nan": int(np.isnan(agg["K"]).sum() + np.isnan(agg["R"]).sum() + np.isnan(agg["P"]).sum()),
            "count_inf": int(np.isinf(agg["K"]).sum() + np.isinf(agg["R"]).sum() + np.isinf(agg["P"]).sum()),
            "K_min": float(np.min(agg["K"])) if agg["K"] is not None else None,
            "K_max": float(np.max(agg["K"])) if agg["K"] is not None else None,
            "R_min": float(np.min(agg["R"])) if agg["R"] is not None else None,
            "R_max": float(np.max(agg["R"])) if agg["R"] is not None else None,
            "P_min": float(np.min(agg["P"])) if agg["P"] is not None else None,
            "P_max": float(np.max(agg["P"])) if agg["P"] is not None else None,
        }

    # Per-token CSV slice
    slice_start = 0
    slice_len = min(token_slice_len, cfg.max_seq_len - 1)
    x_slice = torch.from_numpy(data[slice_start:slice_start + slice_len].astype(np.int64)).unsqueeze(0).to(device)
    y_slice = torch.from_numpy(data[slice_start + 1:slice_start + 1 + slice_len].astype(np.int64)).unsqueeze(0).to(device)
    token_rows = []
    with torch.no_grad():
        if model_type == "precision":
            kwargs = {"return_aux": True, "return_full_states": True}
            if supports["return_state"]:
                kwargs["return_state"] = True
            out = model(x_slice, **kwargs)
            if supports["return_state"]:
                logits, aux, _ = out
            else:
                logits, aux = out
        else:
            logits, _ = model(x_slice)
            aux = {}

        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        loss_t = F.cross_entropy(logits.view(-1, logits.size(-1)), y_slice.view(-1), reduction="none").view(1, -1)

        for t in range(loss_t.shape[1]):
            loss_val = float(loss_t[0, t].item())
            c_val = float("nan")
            K_val = float("nan")
            Q_val = float("nan")
            P_val = float("nan")
            R_val = float("nan")
            z2_val = float("nan")
            delta_val = float("nan")
            bar_val = float("nan")
            G_val = float("nan")
            if model_type == "precision":
                # use layer0 attn
                c_seq = aux.get("layer0_attn_c", None)
                K_seq = aux.get("layer0_attn_K", None)
                P_seq = aux.get("layer0_attn_P", None)
                R_seq = aux.get("layer0_attn_R_minus", None)
                z2_seq = aux.get("layer0_attn_z2", None)
                delta_seq = aux.get("layer0_delta", None)
                if c_seq is not None:
                    c_val = float(c_seq[0, t, 0].item())
                    K_val = float(K_seq[0, t, 0].item())
                    P_val = float(P_seq[0, t, 0].item())
                    R_val = float(R_seq[0, t, 0].item())
                    z2_val = float(z2_seq[0, t, 0].item())
                    delta_val = float(delta_seq[0, t, 0].item())
                    bar_series = _compute_causal_ema(delta_seq[0, :, 0].cpu().numpy(), cfg.lam_delta)
                    bar_val = float(bar_series[t])
                    G_val = float(1.0 / (1.0 + math.exp(-cfg.k_g * (delta_val - bar_val))))
                    Q_val = float(cfg.Q0 + cfg.Q1 * c_val)
            token_rows.append([loss_val, c_val, K_val, Q_val, P_val, R_val, z2_val, delta_val, bar_val, G_val])

    # Adaptation dynamics
    adaptation_metrics = None
    if loss_t_all is not None and len(loss_t_all) > 5:
        n = len(loss_t_all)
        first = loss_t_all[: max(1, n // 10)]
        last = loss_t_all[-max(1, n // 10):]
        x = np.arange(n, dtype=np.float64)
        slope = float(np.polyfit(x, loss_t_all, 1)[0])
        auc = float(np.mean(loss_t_all))
        # recovery time: first t where rolling mean < (min + 0.1)
        min_loss = float(np.min(loss_t_all))
        eps = 0.1
        window = min(16, n)
        rec_t = None
        for t in range(window, n):
            if np.mean(loss_t_all[t - window:t]) < min_loss + eps:
                rec_t = int(t)
                break
        spike_mean = float(np.mean(np.sort(loss_t_all)[-max(1, n // 100):]))
        adaptation_metrics = {
            "first10_mean": float(np.mean(first)),
            "last10_mean": float(np.mean(last)),
            "slope": slope,
            "auc": auc,
            "time_to_recover": rec_t,
            "spike_mean_top1p": spike_mean,
        }

    # Segment metrics (first half vs second half)
    segment_metrics = None
    if loss_t_all is not None and correct_all is not None and brier_all is not None and len(loss_t_all) > 2:
        n = len(loss_t_all)
        mid = n // 2
        def _seg(idx):
            return {
                "loss": float(np.mean(loss_t_all[idx])),
                "top1": float(np.mean(correct_all[idx])),
                "brier": float(np.mean(brier_all[idx])),
            }
        segment_metrics = {
            "first_half": _seg(slice(0, mid)),
            "second_half": _seg(slice(mid, n)),
        }

    # selective prediction accuracy at coverage
    selective = None
    if conf_all is not None and correct_all is not None:
        order = np.argsort(-conf_all)
        selective = {}
        for cov in [0.5, 0.7, 0.9]:
            k = max(1, int(len(conf_all) * cov))
            idx = order[:k]
            selective[str(cov)] = float(correct_all[idx].mean())

    record = {
        "model_type": model_type,
        "seed": train_meta.get("seed"),
        "train_iters": train_meta.get("train_iters"),
        "lr": train_meta.get("lr"),
        "wd": train_meta.get("wd"),
        "batch_size": train_meta.get("batch_size"),
        "block_size": cfg.max_seq_len,
        "dataset_name": dataset_name,
        "eval_mode": eval_mode,
        "reset_mode": reset_mode,
        "loss": float(avg_loss),
        "ppl": float(perplexity),
        "bpc": float(bpc),
        "loss_start": float(loss_start),
        "loss_end": float(loss_end),
        "adaptation_delta": float(adaptation_delta),
        "loss_ratio_vs_normal": None,
        "top1_acc": float(top1 / max(total_tokens, 1)),
        "top5_acc": float(top5 / max(total_tokens, 1)),
        "mean_logit_entropy": float(np.mean(entropy_all)) if entropy_all is not None else None,
        "ece": ece,
        "brier": float(np.mean(brier_all)) if brier_all is not None else None,
        "reliability_bins": reliability_bins,
        "nll_by_conf": nll_by_conf,
        "selective_acc": selective,
        "internal": internal,
        "coupling": coupling,
        "coupling_lagged": coupling_lagged,
        "spike_metrics": spike_metrics,
        "stability": stability,
        "adaptation_metrics": adaptation_metrics,
        "segment_metrics": segment_metrics,
        "calibration_segments": calibration_segments,
    }

    return record, token_rows

def _leakage_check(model, model_type, vocab_size, device, seq_len=64, seed=0):
    torch.manual_seed(seed)
    idx = torch.randint(0, vocab_size, (1, seq_len), device=device)
    idx2 = idx.clone()
    # Scramble future half
    idx2[:, seq_len // 2:] = torch.randint(0, vocab_size, (1, seq_len - seq_len // 2), device=device)

    model.eval()
    with torch.no_grad():
        if model_type == "precision":
            supports = _precision_forward_supports(model)
            kwargs = {"return_aux": True, "return_full_states": True}
            if supports["return_state"]:
                kwargs["return_state"] = True
            out1 = model(idx, **kwargs)
            out2 = model(idx2, **kwargs)
            if supports["return_state"]:
                logits1, aux1, _ = out1
                logits2, aux2, _ = out2
            else:
                logits1, aux1 = out1
                logits2, aux2 = out2
        else:
            logits1, _ = model(idx)
            logits2, _ = model(idx2)
            aux1 = {}
            aux2 = {}

    # Compare early positions only
    early = seq_len // 2
    logit_diff = (logits1[:, :early, :] - logits2[:, :early, :]).abs().max().item()

    aux_diff = None
    if model_type == "precision":
        a = aux1.get("layer0_attn_z2", None)
        b = aux2.get("layer0_attn_z2", None)
        if a is not None and b is not None:
            aux_diff = (a[:, :early, :] - b[:, :early, :]).abs().max().item()

    return {"logits_max_abs_diff": logit_diff, "aux_z2_max_abs_diff": aux_diff}


def _print_math_explainer():
    _print_header("Predictive-Processing Math (Raw Mechanics)")
    print(
        "Core control loop (per layer, per sublayer, per time step):\n"
        "  eps_t      = u_t - u_hat_t\n"
        "  e_t        = mean(eps_t^2)\n"
        "  z2_t       = e_t / R_{t-1}\n"
        "  M_t        = (1-lam_M)*M_{t-1} + lam_M*z2_t\n"
        "  V_t        = (1-lam_V)*V_{t-1} + lam_V*(z2_t-1)^2\n"
        "  c_t        = sigmoid(alpha*(M_t-beta) + gamma*(V_t-v0))\n"
        "  Q_t        = Q0 + Q1*c_t\n"
        "  P_prior_t  = P_{t-1} + Q_t\n"
        "  K_t        = P_prior_t / (P_prior_t + R_{t-1})\n"
        "  u_fused_t  = u_hat_t + K_t*(u_t - u_hat_t)\n"
        "  s_t        = s_{t-1} + u_fused_t\n"
        "\n"
        "Expected-noise update (log-space, gated):\n"
        "  phi_t      = mean(u_t^2)\n"
        "  E_t        = (1-lam_E)*E_{t-1} + lam_E*phi_t\n"
        "  delta_t    = -log p_t(x_{t+1})  (anchored surprise)\n"
        "  bar_t      = EMA(delta_t)\n"
        "  G_t        = sigmoid(k_g*(delta_t - bar_t))\n"
        "  logR_t     = logR_{t-1} + eta_R * E_t * G_t * (z2_t-1)\n"
        "\n"
        "Notes (internal model):\n"
        "  - All updates are causal; delta_t is shifted so G_t uses surprise of x_t\n"
        "  - K_t increases when uncertainty P grows (or R shrinks), gating fusion toward evidence\n"
    )


def _build_eval_args(model_type, cfg, data_file, data_dir, use_normal_precision):
    class Args:
        pass
    args = Args()
    args.model_type = model_type
    args.use_normal_precision = use_normal_precision
    args.d_model = cfg.d_model
    args.n_layers = cfg.n_layers
    args.n_heads = cfg.n_heads
    args.block_size = cfg.max_seq_len
    args.vocab_size = cfg.vocab_size
    args.checkpoint_dir = str(paths.CHECKPOINT_DIR)
    args.data_dir = data_dir
    args.data_file = data_file
    args.dataset = None
    args.force_r = None
    args.grad_updates = False
    args.ttt_lr = 0.05
    args.arc_eval = False
    args.arc_attempts = 2
    args.arc_temperature = 1.0
    args.arc_topk = 10
    args.arc_max_grid = 9
    args.arc_max_tasks = 100
    args.arc_seed = 0
    args.arc_eval_from_data = False
    args.compile = False
    return args


def _focused_main():
    # Focused mode: compact table rows + guidance, JSONL saved to disk
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hparams = _read_training_hparams()
    train_meta = {
        "seed": 1337,
        "train_iters": 1500,
        "lr": hparams.get("learning_rate", 0.003),
        "wd": hparams.get("weight_decay", 0.01),
        "batch_size": hparams.get("batch_size", 64),
    }

    precision_ckpt = os.path.join(paths.CHECKPOINT_DIR, "precision_best.pt")
    standard_ckpt = os.path.join(paths.CHECKPOINT_DIR, "standard_best.pt")
    if not os.path.exists(precision_ckpt) or not os.path.exists(standard_ckpt):
        print(json.dumps({"error": "missing checkpoints"}))
        return

    precision_state = _load_state(precision_ckpt)
    standard_state = _load_state(standard_ckpt)

    precision_cfg = _infer_precision_config(precision_state, hparams)
    standard_cfg = _infer_standard_config(standard_state, hparams)
    standard_plus_ckpt = _ensure_standard_plus_trained(standard_cfg, hparams, focused=True)
    standard_plus_state = _load_state(standard_plus_ckpt)
    standard_plus_cfg = _infer_standard_config(standard_plus_state, hparams)

    precision_base = PPTransformerLM(precision_cfg).to(device)
    standard_base = StandardTransformer(standard_cfg).to(device)
    standard_plus_base = StandardPlusTransformer(StandardPlusConfig(
        vocab_size=standard_plus_cfg.vocab_size,
        max_seq_len=standard_plus_cfg.max_seq_len,
        d_model=standard_plus_cfg.d_model,
        n_layers=standard_plus_cfg.n_layers,
        n_heads=standard_plus_cfg.n_heads,
        d_ff=standard_plus_cfg.d_ff,
        dropout=standard_plus_cfg.dropout,
    )).to(device)

    _load_state_flexible(precision_base, precision_state)
    _load_state_flexible(standard_base, standard_state)
    _load_state_flexible(standard_plus_base, standard_plus_state)

    datasets = [("Normal", "val.bin"), ("Shifted", "test_shifted.bin")]
    normal_losses = {}

    # Focused outputs: write full JSON lines to file, print compact human table
    os.makedirs(paths.METRICS_DIR, exist_ok=True)
    jsonl_path = os.path.join(paths.METRICS_DIR, "robust_focused.jsonl")
    jsonl = open(jsonl_path, "w", encoding="utf-8")

    # Header for compact table (human readable)
    header = (
        f"{'model':<12} {'dataset':<12} {'variant':<18} {'mode':<22} {'reset':<9} "
        f"{'loss':>8} {'ppl':>9} {'bpc':>6} {'delta':>8} "
        f"{'top1':>6} {'top5':>6} {'H':>7} {'brier':>7}"
    )
    print(header)

    records = {}

    def _emit(record, variant, model_type, dataset_name, eval_mode, reset_mode):
        def _fmt(v, fmt):
            return "   -   " if v is None else format(v, fmt)
        record["variant"] = variant
        jsonl.write(json.dumps(record, separators=(",", ":")) + "\n")
        records[(model_type, dataset_name, eval_mode, reset_mode, variant)] = record
        print(
            f"{model_type:<12} {dataset_name:<12} {variant:<18} {eval_mode:<22} {reset_mode:<9} "
            f"{_fmt(record.get('loss'), '>8.4f')} {_fmt(record.get('ppl'), '>9.2f')} {_fmt(record.get('bpc'), '>6.3f')} {_fmt(record.get('adaptation_delta'), '>8.4f')} "
            f"{_fmt(record.get('top1_acc'), '>6.3f')} {_fmt(record.get('top5_acc'), '>6.3f')} {_fmt(record.get('mean_logit_entropy'), '>7.3f')} {_fmt(record.get('brier'), '>7.4f')}"
        )

    # Standard + StandardPlus runs
    for model_type, model, cfg in [
        ("standard", standard_base, standard_cfg),
        ("standard_plus", standard_plus_base, standard_plus_cfg),
    ]:
        for dataset_name, data_file in datasets:
            data_path = os.path.join(paths.DATA_DIR, data_file)
            if not os.path.exists(data_path):
                continue
            data = np.memmap(data_path, dtype=np.uint16, mode="r")
            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=data,
                dataset_name=dataset_name,
                model_type=model_type,
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
            )
            key = (model_type, "A_forward_updates_on", "never")
            if dataset_name == "Normal":
                normal_losses[key] = record["loss"]
                record["loss_ratio_vs_normal"] = 1.0
            else:
                record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)

            csv_name = f"robust_slice_{model_type}_{dataset_name}_A_forward_updates_on_never.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)

            _emit(record, "base", model_type, dataset_name, "A_forward_updates_on", "never")

    # Precision runs (A/B/C x reset modes)
    reset_modes = ["per_batch", "per_block", "never"]
    control_modes = [
        ("A_forward_updates_on", "updates_on"),
        ("B_forward_updates_off", "updates_off"),
        ("C_forward_off", "control_off"),
    ]

    for dataset_name, data_file in datasets:
        data_path = os.path.join(paths.DATA_DIR, data_file)
        if not os.path.exists(data_path):
            continue
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        for label, mode in control_modes:
            model, _ = _make_control_model(precision_cfg, precision_state, mode, device)
            for reset_mode in reset_modes:
                record, rows = _focused_eval_run(
                    model=model,
                    cfg=precision_cfg,
                    data=data,
                    dataset_name=dataset_name,
                    model_type="precision",
                    eval_mode=label,
                    reset_mode=reset_mode,
                    train_meta=train_meta,
                )
                key = ("precision", label, reset_mode)
                if dataset_name == "Normal":
                    normal_losses[key] = record["loss"]
                    record["loss_ratio_vs_normal"] = 1.0
                else:
                    record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)

                csv_name = f"robust_slice_precision_{dataset_name}_{label}_{reset_mode}.csv"
                csv_path = os.path.join(paths.METRICS_DIR, csv_name)
                _write_token_csv(csv_path, rows)

                _emit(record, "base", "precision", dataset_name, label, reset_mode)

    # Mechanism isolation ablations (precision)
    base_prec = records.get(("precision", "Normal", "A_forward_updates_on", "never", "base"))
    mean_c = None
    mean_K = None
    if base_prec and base_prec.get("internal") and base_prec["internal"].get("agg"):
        mean_c = base_prec["internal"]["agg"].get("c", {}).get("mean")
        mean_K = base_prec["internal"]["agg"].get("K", {}).get("mean")

    ablation_variants = [
        ("no_c_effect", {"cfg_override": {"Q1": 0.0}}),
        ("constant_c", {"mode": "constant_c", "params": {"c_value": mean_c}}),
        ("constant_K", {"mode": "constant_K", "params": {"K_value": mean_K}}),
        ("no_P_update", {"mode": "no_P_update", "params": {}}),
    ]
    # layer-only variants
    for li in range(precision_cfg.n_layers):
        ablation_variants.append((f"layer_only_{li}", {"mode": "layer_only", "params": {}, "enabled_layers": [li]}))

    ablation_datasets = [
        ("Normal", "val.bin"),
        ("Shifted", "test_shifted.bin"),
        ("RandomInjected", "test_random_injected.bin"),
    ]

    for variant, spec in ablation_variants:
        if "constant_c" in variant and mean_c is None:
            continue
        if "constant_K" in variant and mean_K is None:
            continue
        for dataset_name, data_file in ablation_datasets:
            data_path = os.path.join(paths.DATA_DIR, data_file)
            if not os.path.exists(data_path):
                continue
            data = np.memmap(data_path, dtype=np.uint16, mode="r")
            if "cfg_override" in spec:
                cfg = PPConfig(**precision_cfg.__dict__)
                for k, v in spec["cfg_override"].items():
                    setattr(cfg, k, v)
                model = PPTransformerLM(cfg).to(device)
                _load_state_flexible(model, precision_state)
            else:
                model, _ = _make_control_model(
                    precision_cfg,
                    precision_state,
                    spec.get("mode", "updates_on"),
                    device,
                    mode_params=spec.get("params", {}),
                    enabled_layers=spec.get("enabled_layers"),
                )
                cfg = precision_cfg

            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=data,
                dataset_name=dataset_name,
                model_type="precision",
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
                max_steps=30,
            )
            key = ("precision", "A_forward_updates_on", "never", variant)
            if dataset_name == "Normal":
                normal_losses[key] = record["loss"]
                record["loss_ratio_vs_normal"] = 1.0
            else:
                record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)

            csv_name = f"robust_slice_precision_{dataset_name}_{variant}.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)
            _emit(record, variant, "precision", dataset_name, "A_forward_updates_on", "never")
            _print_internal_summary(record)

    # Stress tests: shift strength, random injection, mixed regimes
    stress_variants = []
    base_path = os.path.join(paths.DATA_DIR, "val.bin")
    shifted_path = os.path.join(paths.DATA_DIR, "test_shifted.bin")
    if os.path.exists(base_path) and os.path.exists(shifted_path):
        base_tokens = _slice_tokens(np.memmap(base_path, dtype=np.uint16, mode="r"),
                                    precision_cfg.max_seq_len * 20 + 1)
        shifted_tokens = _slice_tokens(np.memmap(shifted_path, dtype=np.uint16, mode="r"),
                                       precision_cfg.max_seq_len * 20 + 1)
        rng = np.random.default_rng(1337)

        # Shift strength as mix between normal and shifted
        for s in [0.25, 0.5, 1.0, 2.0, 4.0]:
            if s <= 1.0:
                mask = rng.random(base_tokens.shape) < s
                tokens = base_tokens.copy()
                tokens[mask] = shifted_tokens[mask]
            else:
                tokens = shifted_tokens.copy()
                extra = min(0.2, 0.05 * (s - 1.0))
                tokens = _inject_random(tokens, precision_cfg.vocab_size, extra, rng)
            stress_variants.append(("ShiftStrength", f"{s}x", tokens))

        # Random injection sweep
        for rate in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]:
            tokens = _inject_random(base_tokens.copy(), precision_cfg.vocab_size, rate, rng)
            stress_variants.append(("RandomInject", f"{rate:.2f}", tokens))

        # Mixed regime alternating blocks
        for period in [1, 2, 4, 8, 16]:
            tokens = _alternating_blocks(base_tokens, shifted_tokens, precision_cfg.max_seq_len, period)
            stress_variants.append(("MixedRegime", f"N{period}", tokens))

    for model_type, model, cfg in [
        ("standard", standard_base, standard_cfg),
        ("standard_plus", standard_plus_base, standard_plus_cfg),
        ("precision", precision_base, precision_cfg),
    ]:
        for ds_name, variant, tokens in stress_variants:
            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=tokens,
                dataset_name=ds_name,
                model_type=model_type,
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
                max_steps=20,
            )
            base_key = (model_type, "A_forward_updates_on", "never")
            base_loss = normal_losses.get(base_key)
            if base_loss is not None:
                record["loss_ratio_vs_normal"] = record["loss"] / max(base_loss, 1e-8)
            else:
                record["loss_ratio_vs_normal"] = None
            csv_name = f"robust_slice_{model_type}_{ds_name}_{variant}.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)
            _emit(record, variant, model_type, ds_name, "A_forward_updates_on", "never")

    # Stability sweeps (precision only)
    sweep_params = []
    sweep_params.append(("alpha", [precision_cfg.alpha * v for v in [0.5, 1, 2, 5, 10]]))
    sweep_params.append(("beta", [precision_cfg.beta + v for v in [-1.0, -0.5, 0.0, 0.5]]))
    sweep_params.append(("Q1", [precision_cfg.Q1 * v for v in [0, 0.25, 0.5, 1, 2, 4]]))
    sweep_params.append(("eta_R", [precision_cfg.eta_R * v for v in [0, 0.25, 0.5, 1, 2]]))
    sweep_params.append(("lam_M", [precision_cfg.lam_M * v for v in [0.5, 1, 2]]))
    sweep_params.append(("lam_V", [precision_cfg.lam_V * v for v in [0.5, 1, 2]]))
    sweep_params.append(("lam_E", [precision_cfg.lam_E * v for v in [0.5, 1, 2]]))
    sweep_params.append(("R0", [0.1, 1.0, 10.0]))
    sweep_params.append(("P0", [0.1, 1.0, 10.0]))

    normal_data = np.memmap(os.path.join(paths.DATA_DIR, "val.bin"), dtype=np.uint16, mode="r")
    for pname, values in sweep_params:
        for v in values:
            cfg = PPConfig(**precision_cfg.__dict__)
            setattr(cfg, pname, float(v))
            model = PPTransformerLM(cfg).to(device)
            _load_state_flexible(model, precision_state)
            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=normal_data,
                dataset_name="Normal",
                model_type="precision",
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
                max_steps=10,
            )
            record["loss_ratio_vs_normal"] = None
            variant = f"{pname}={v}"
            csv_name = f"robust_slice_precision_Normal_{variant}.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)
            _emit(record, variant, "precision", "Normal", "A_forward_updates_on", "never")

    jsonl.close()
    print(f"\nFull JSON saved to: {jsonl_path}")

    # Focused human summary + next tests (excluding sections 2 and 8)
    print("\nFocused Summary")
    def _r(key):
        return records.get(key)

    n_prec = _r(("precision", "Normal", "A_forward_updates_on", "never", "base"))
    n_std = _r(("standard", "Normal", "A_forward_updates_on", "never", "base"))
    s_prec = _r(("precision", "Shifted", "A_forward_updates_on", "never", "base"))
    s_std = _r(("standard", "Shifted", "A_forward_updates_on", "never", "base"))
    if n_prec and n_std:
        print(
            f"- Normal (updates on): precision loss {n_prec['loss']:.4f} vs standard {n_std['loss']:.4f}, "
            f"top1 {n_prec['top1_acc']:.3f} vs {n_std['top1_acc']:.3f}, "
            f"Brier {n_prec['brier']:.3f} vs {n_std['brier']:.3f}"
        )
    if s_prec and s_std:
        print(
            f"- Shifted (updates on): precision loss {s_prec['loss']:.4f} vs standard {s_std['loss']:.4f}, "
            f"top1 {s_prec['top1_acc']:.3f} vs {s_std['top1_acc']:.3f}, "
            f"Brier {s_prec['brier']:.3f} vs {s_std['brier']:.3f}"
        )
    # Updates required
    n_b = _r(("precision", "Normal", "B_forward_updates_off", "never", "base"))
    s_b = _r(("precision", "Shifted", "B_forward_updates_off", "never", "base"))
    if n_prec and n_b:
        print(f"- Precision requires online updates: Normal updates-off loss {n_b['loss']:.4f} (vs {n_prec['loss']:.4f})")
    if s_prec and s_b:
        print(f"- Precision requires online updates: Shifted updates-off loss {s_b['loss']:.4f} (vs {s_prec['loss']:.4f})")
    # Reset mode sensitivity
    reset_losses = []
    for rm in ("per_batch", "per_block", "never"):
        r = _r(("precision", "Normal", "A_forward_updates_on", rm, "base"))
        if r:
            reset_losses.append(r["loss"])
    if reset_losses:
        spread = max(reset_losses) - min(reset_losses)
        print(f"- Reset mode spread (Normal, updates on): {spread:.4f} (smaller means no carryover)")

    print("\nHigh-Value Tests to Run Next (Focused Path)")
    print("1) Mechanism isolation ablations")
    print("   - Q1=0, c constant, K constant, P update off, single-layer enable.")
    print("   - Print loss/ppl/bpc/top1/top5/H/Brier/ECE + adaptation metrics.")
    print("3) Adaptation dynamics and speed")
    print("   - Log loss(t) curves, slope, AUC, spike robustness, recovery time.")
    print("4) Internal signal validity & coupling")
    print("   - Per-step z2/c/K/R/P/Q/delta/bar/dmb/G; lagged correlations; spike-aligned averages.")
    print("5) Stress tests: shift strength & noise rate sweeps")
    print("   - Loss ratio vs Normal, adaptation speed, stability counts, saturation rates.")
    print("6) Stability & safety checks of control loop")
    print("   - Sweep R0/P0 and core hyperparams; report min/max, saturation fractions, NaN/Inf counts.")
    print("7) Calibration quality beyond accuracy")
    print("   - Reliability buckets; ECE/Brier/H early vs late; high-confidence wrong rate.")
    print("9) Layer localization")
    print("   - Enable control in only attn vs MLP, early vs late layers; per-layer deltas.")


def _trace_block0(model, x):
    trace = {}
    blk = model.blocks[0]
    handles = []

    def hook_block(mod, inp, out):
        trace["s_in"] = inp[0].detach()

    def hook_attn(mod, inp, out):
        trace["u"] = out.detach()

    def hook_pred(mod, inp, out):
        trace["u_hat"] = out.detach()

    handles.append(blk.register_forward_hook(hook_block))
    handles.append(blk.attn.register_forward_hook(hook_attn))
    handles.append(blk.pred_attn.register_forward_hook(hook_pred))

    with torch.no_grad():
        logits, aux = model(x, return_aux=True, return_full_states=True)

    for h in handles:
        h.remove()

    K = aux.get("layer0_attn_K", None)
    c = aux.get("layer0_attn_c", None)
    P = aux.get("layer0_attn_P", None)
    R = aux.get("layer0_attn_R_minus", None)
    z2 = aux.get("layer0_attn_z2", None)
    if K is not None and "u" in trace and "u_hat" in trace:
        u_fused = trace["u_hat"] + K * (trace["u"] - trace["u_hat"])
        s_new = trace["s_in"] + u_fused
    else:
        u_fused = None
        s_new = None

    step_trace = {}
    if c is not None:
        for t in [0, 1]:
            step_trace[f"t{t}"] = {
                "c": float(c[0, t, 0].item()),
                "Q": float(model.cfg.Q0 + model.cfg.Q1 * c[0, t, 0].item()),
                "P": float(P[0, t, 0].item()),
                "K": float(K[0, t, 0].item()),
                "R": float(R[0, t, 0].item()),
                "z2": float(z2[0, t, 0].item()),
            }

    return {
        "logits": logits.detach(),
        "u": trace.get("u"),
        "u_hat": trace.get("u_hat"),
        "u_fused": u_fused,
        "s": s_new,
        "step_trace": step_trace,
    }


def _print_internal_summary(record):
    if not record or not record.get("internal") or not record["internal"].get("agg"):
        return
    agg = record["internal"]["agg"]
    def _q(name):
        s = agg.get(name)
        if not s:
            return None
        return (s["mean"], s["p50"], s["p90"], s["p99"])
    c = _q("c")
    K = _q("K")
    P = _q("P")
    R = _q("R")
    z2 = _q("z2")
    corr_c = record.get("coupling", {}).get("corr_c_loss")
    corr_k = record.get("coupling", {}).get("corr_K_loss")
    print(f"  c(mean/p50/p90/p99)={c}  K={K}  P={P}  R={R}  z2={z2}  corr(c,loss)={corr_c} corr(K,loss)={corr_k}")


def _position_stats(model, cfg, data, label):
    device = next(model.parameters()).device
    x = torch.from_numpy(data[:cfg.max_seq_len].astype(np.int64)).unsqueeze(0).to(device)
    y = torch.from_numpy(data[1:cfg.max_seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, aux = model(x, return_aux=True, return_full_states=True)
        loss_t = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none").view(1, -1)
        probs = F.softmax(logits, dim=-1)
        top1 = (probs.argmax(dim=-1) == y).float()
        p_correct = probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        sum_p2 = (probs * probs).sum(dim=-1)
        brier = sum_p2 - 2 * p_correct + 1.0

    c = aux.get("layer0_attn_c")
    K = aux.get("layer0_attn_K")
    P = aux.get("layer0_attn_P")
    Rm = aux.get("layer0_attn_R_minus")
    Rp = aux.get("layer0_attn_R_plus")
    z2 = aux.get("layer0_attn_z2")
    if c is None:
        return None

    Q = cfg.Q0 + cfg.Q1 * c
    logR_update = (torch.log(torch.clamp(Rp, min=1e-12)) - torch.log(torch.clamp(Rm, min=1e-12)))

    max_pos = min(128, loss_t.shape[1])
    print(f"\nPosition averages ({label})")
    print("pos loss top1 brier c K z2 R P Q logR_update")
    for t in range(max_pos):
        print(
            f"{t+1:03d} "
            f"{loss_t[0, t].item():.4f} {top1[0, t].item():.3f} {brier[0, t].item():.4f} "
            f"{c[0, t, 0].item():.4f} {K[0, t, 0].item():.4f} {z2[0, t, 0].item():.4f} "
            f"{Rm[0, t, 0].item():.4f} {P[0, t, 0].item():.4f} {Q[0, t, 0].item():.4f} "
            f"{logR_update[0, t, 0].item():.4f}"
        )

    # Early/mid/late summaries
    def _seg(arr, start, end):
        return float(arr[:, start:end].mean())
    T = loss_t.shape[1]
    mid_start = T // 2 - 8
    mid_end = mid_start + 16
    print(
        f"{label} segments: loss(1-16)={_seg(loss_t,0,16):.4f}, "
        f"loss(mid16)={_seg(loss_t,mid_start,mid_end):.4f}, loss(last16)={_seg(loss_t,T-16,T):.4f}"
    )
    print(
        f"{label} segments: top1(1-16)={_seg(top1,0,16):.3f}, "
        f"top1(mid16)={_seg(top1,mid_start,mid_end):.3f}, top1(last16)={_seg(top1,T-16,T):.3f}"
    )
    print(
        f"{label} segments: brier(1-16)={_seg(brier,0,16):.4f}, "
        f"brier(mid16)={_seg(brier,mid_start,mid_end):.4f}, brier(last16)={_seg(brier,T-16,T):.4f}"
    )

    return True


def _focused2_main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hparams = _read_training_hparams()
    train_meta = {
        "seed": 1337,
        "train_iters": 1500,
        "lr": hparams.get("learning_rate", 0.003),
        "wd": hparams.get("weight_decay", 0.01),
        "batch_size": hparams.get("batch_size", 64),
    }

    precision_ckpt = os.path.join(paths.CHECKPOINT_DIR, "precision_best.pt")
    standard_ckpt = os.path.join(paths.CHECKPOINT_DIR, "standard_best.pt")
    if not os.path.exists(precision_ckpt) or not os.path.exists(standard_ckpt):
        print("missing checkpoints")
        return

    precision_state = _load_state(precision_ckpt)
    standard_state = _load_state(standard_ckpt)

    precision_cfg = _infer_precision_config(precision_state, hparams)
    standard_cfg = _infer_standard_config(standard_state, hparams)
    standard_plus_ckpt = _ensure_standard_plus_trained(standard_cfg, hparams, focused=True)
    standard_plus_state = _load_state(standard_plus_ckpt)
    standard_plus_cfg = _infer_standard_config(standard_plus_state, hparams)

    precision_base = PPTransformerLM(precision_cfg).to(device)
    standard_base = StandardTransformer(standard_cfg).to(device)
    standard_plus_base = StandardPlusTransformer(StandardPlusConfig(
        vocab_size=standard_plus_cfg.vocab_size,
        max_seq_len=standard_plus_cfg.max_seq_len,
        d_model=standard_plus_cfg.d_model,
        n_layers=standard_plus_cfg.n_layers,
        n_heads=standard_plus_cfg.n_heads,
        d_ff=standard_plus_cfg.d_ff,
        dropout=standard_plus_cfg.dropout,
    )).to(device)

    _load_state_flexible(precision_base, precision_state)
    _load_state_flexible(standard_base, standard_state)
    _load_state_flexible(standard_plus_base, standard_plus_state)

    os.makedirs(paths.METRICS_DIR, exist_ok=True)
    jsonl_path = os.path.join(paths.METRICS_DIR, "robust_focused2.jsonl")
    jsonl = open(jsonl_path, "w", encoding="utf-8")

    header = (
        f"{'model':<12} {'dataset':<12} {'variant':<18} {'mode':<22} {'reset':<9} "
        f"{'loss':>8} {'ppl':>9} {'bpc':>6} {'delta':>8} "
        f"{'top1':>6} {'top5':>6} {'H':>7} {'brier':>7}"
    )
    print(header)

    records = {}
    normal_losses = {}

    def _emit(record, variant, model_type, dataset_name, eval_mode, reset_mode):
        def _fmt(v, fmt):
            return "   -   " if v is None else format(v, fmt)
        record["variant"] = variant
        jsonl.write(json.dumps(record, separators=(",", ":")) + "\n")
        records[(model_type, dataset_name, eval_mode, reset_mode, variant)] = record
        print(
            f"{model_type:<12} {dataset_name:<12} {variant:<18} {eval_mode:<22} {reset_mode:<9} "
            f"{_fmt(record.get('loss'), '>8.4f')} {_fmt(record.get('ppl'), '>9.2f')} {_fmt(record.get('bpc'), '>6.3f')} {_fmt(record.get('adaptation_delta'), '>8.4f')} "
            f"{_fmt(record.get('top1_acc'), '>6.3f')} {_fmt(record.get('top5_acc'), '>6.3f')} {_fmt(record.get('mean_logit_entropy'), '>7.3f')} {_fmt(record.get('brier'), '>7.4f')}"
        )

    datasets = [("Normal", "val.bin"), ("Shifted", "test_shifted.bin")]

    # Base runs for standard, standard_plus, precision
    for model_type, model, cfg in [
        ("standard", standard_base, standard_cfg),
        ("standard_plus", standard_plus_base, standard_plus_cfg),
        ("precision", precision_base, precision_cfg),
    ]:
        for dataset_name, data_file in datasets:
            data_path = os.path.join(paths.DATA_DIR, data_file)
            if not os.path.exists(data_path):
                continue
            data = np.memmap(data_path, dtype=np.uint16, mode="r")
            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=data,
                dataset_name=dataset_name,
                model_type=model_type,
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
                max_steps=40,
            )
            key = (model_type, "A_forward_updates_on", "never")
            if dataset_name == "Normal":
                normal_losses[key] = record["loss"]
                record["loss_ratio_vs_normal"] = 1.0
            else:
                record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)
            csv_name = f"robust2_slice_{model_type}_{dataset_name}_base.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)
            _emit(record, "base", model_type, dataset_name, "A_forward_updates_on", "never")

    # Calibration bins for precision base
    for dataset_name in ("Normal", "Shifted"):
        rec = records.get(("precision", dataset_name, "A_forward_updates_on", "never", "base"))
        if rec and rec.get("reliability_bins"):
            print(f"\nCalibration bins (precision base, {dataset_name})")
            print("bin_lo bin_hi count acc conf mean_nll")
            for b in rec["reliability_bins"]:
                acc_s = "" if b["acc"] is None else f"{b['acc']:.3f}"
                conf_s = "" if b["conf"] is None else f"{b['conf']:.3f}"
                nll_s = "" if b["mean_nll"] is None else f"{b['mean_nll']:.3f}"
                print(f"{b['lo']:.1f} {b['hi']:.1f} {b['count']} {acc_s} {conf_s} {nll_s}")

    # Precision A/B/C and resets
    reset_modes = ["per_batch", "per_block", "never"]
    control_modes = [
        ("A_forward_updates_on", "updates_on"),
        ("B_forward_updates_off", "updates_off"),
        ("C_forward_off", "control_off"),
    ]
    for dataset_name, data_file in datasets:
        data_path = os.path.join(paths.DATA_DIR, data_file)
        if not os.path.exists(data_path):
            continue
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        for label, mode in control_modes:
            model, _ = _make_control_model(precision_cfg, precision_state, mode, device)
            for reset_mode in reset_modes:
                record, rows = _focused_eval_run(
                    model=model,
                    cfg=precision_cfg,
                    data=data,
                    dataset_name=dataset_name,
                    model_type="precision",
                    eval_mode=label,
                    reset_mode=reset_mode,
                    train_meta=train_meta,
                    max_steps=30,
                )
                key = ("precision", label, reset_mode)
                if dataset_name == "Normal":
                    normal_losses[key] = record["loss"]
                    record["loss_ratio_vs_normal"] = 1.0
                else:
                    record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)
                csv_name = f"robust2_slice_precision_{dataset_name}_{label}_{reset_mode}.csv"
                csv_path = os.path.join(paths.METRICS_DIR, csv_name)
                _write_token_csv(csv_path, rows)
                _emit(record, "base", "precision", dataset_name, label, reset_mode)

    # Mechanism isolation ablations
    base_prec = records.get(("precision", "Normal", "A_forward_updates_on", "never", "base"))
    mean_c = None
    mean_K = None
    if base_prec and base_prec.get("internal") and base_prec["internal"].get("agg"):
        mean_c = base_prec["internal"]["agg"].get("c", {}).get("mean")
        mean_K = base_prec["internal"]["agg"].get("K", {}).get("mean")

    ablations = [
        ("no_c_effect", {"cfg_override": {"Q1": 0.0}}),
        ("constant_c", {"mode": "constant_c", "params": {"c_value": mean_c}}),
        ("constant_K", {"mode": "constant_K", "params": {"K_value": mean_K}}),
        ("constant_P", {"mode": "constant_P", "params": {}}),
        ("constant_R", {"mode": "constant_R", "params": {}}),
        ("constant_Q", {"mode": "constant_Q", "params": {}}),
        ("no_P_update", {"mode": "no_P_update", "params": {}}),
        ("no_s_update", {"mode": "no_s_update", "params": {}}),
        ("no_u_fused", {"mode": "no_u_fused", "params": {}}),
    ]
    for li in range(precision_cfg.n_layers):
        ablations.append((f"layer_only_{li}", {"mode": "layer_only", "params": {}, "enabled_layers": [li]}))
    ablations.append(("attn_only", {"mode": "attn_only", "params": {}}))
    ablations.append(("mlp_only", {"mode": "mlp_only", "params": {}}))

    ablation_datasets = [
        ("Normal", "val.bin"),
        ("Shifted", "test_shifted.bin"),
        ("RandomInjected", "test_random_injected.bin"),
    ]

    for variant, spec in ablations:
        if "constant_c" in variant and mean_c is None:
            continue
        if "constant_K" in variant and mean_K is None:
            continue
        for dataset_name, data_file in ablation_datasets:
            data_path = os.path.join(paths.DATA_DIR, data_file)
            if not os.path.exists(data_path):
                continue
            data = np.memmap(data_path, dtype=np.uint16, mode="r")
            if "cfg_override" in spec:
                cfg = PPConfig(**precision_cfg.__dict__)
                for k, v in spec["cfg_override"].items():
                    setattr(cfg, k, v)
                model = PPTransformerLM(cfg).to(device)
                _load_state_flexible(model, precision_state)
            else:
                model, _ = _make_control_model(
                    precision_cfg,
                    precision_state,
                    spec.get("mode", "updates_on"),
                    device,
                    mode_params=spec.get("params", {}),
                    enabled_layers=spec.get("enabled_layers"),
                )
                cfg = precision_cfg
            record, rows = _focused_eval_run(
                model=model,
                cfg=cfg,
                data=data,
                dataset_name=dataset_name,
                model_type="precision",
                eval_mode="A_forward_updates_on",
                reset_mode="never",
                train_meta=train_meta,
                max_steps=25,
            )
            key = ("precision", "A_forward_updates_on", "never", variant)
            if dataset_name == "Normal":
                normal_losses[key] = record["loss"]
                record["loss_ratio_vs_normal"] = 1.0
            else:
                record["loss_ratio_vs_normal"] = record["loss"] / max(normal_losses.get(key, record["loss"]), 1e-8)
            csv_name = f"robust2_slice_precision_{dataset_name}_{variant}.csv"
            csv_path = os.path.join(paths.METRICS_DIR, csv_name)
            _write_token_csv(csv_path, rows)
            _emit(record, variant, "precision", dataset_name, "A_forward_updates_on", "never")
            _print_internal_summary(record)

    # Per-layer breakdown
    base_key = ("precision", "Normal", "A_forward_updates_on", "never", "base")
    base_rec = records.get(base_key)
    if base_rec:
        print("\nPer-layer mechanism breakdown (Normal):")
        for li in range(precision_cfg.n_layers):
            rec = records.get(("precision", "Normal", "A_forward_updates_on", "never", f"layer_only_{li}"))
            if not rec or not rec.get("internal"):
                continue
            delta_loss = rec["loss"] - base_rec["loss"]
            layer_stats = rec["internal"]["layers"].get(str(li), {})
            c_mean = layer_stats.get("c", {}).get("mean")
            K_mean = layer_stats.get("K", {}).get("mean")
            z2_mean = layer_stats.get("z2", {}).get("mean")
            print(f"  layer {li}: delta_loss={delta_loss:.4f}, c_mean={c_mean}, K_mean={K_mean}, z2_mean={z2_mean}")

    # Sanity/invariance checks
    print("\nSanity Checks (base vs variant)")
    sanity_data = np.memmap(os.path.join(paths.DATA_DIR, "val.bin"), dtype=np.uint16, mode="r")
    x = torch.from_numpy(sanity_data[:precision_cfg.max_seq_len].astype(np.int64)).unsqueeze(0).to(device)
    base_trace = _trace_block0(precision_base, x)
    for variant, spec in ablations:
        if "constant_c" in variant and mean_c is None:
            continue
        if "constant_K" in variant and mean_K is None:
            continue
        if "cfg_override" in spec:
            cfg = PPConfig(**precision_cfg.__dict__)
            for k, v in spec["cfg_override"].items():
                setattr(cfg, k, v)
            model = PPTransformerLM(cfg).to(device)
            _load_state_flexible(model, precision_state)
        else:
            model, _ = _make_control_model(
                precision_cfg,
                precision_state,
                spec.get("mode", "updates_on"),
                device,
                mode_params=spec.get("params", {}),
                enabled_layers=spec.get("enabled_layers"),
            )
        trace = _trace_block0(model, x)
        def _diff(a, b):
            if a is None or b is None:
                return (None, None)
            d = (a - b).abs().cpu().numpy()
            return float(d.max()), float(d.mean())
        logits_max, logits_mean = _diff(trace["logits"], base_trace["logits"])
        uhat_max, uhat_mean = _diff(trace["u_hat"], base_trace["u_hat"])
        u_max, u_mean = _diff(trace["u"], base_trace["u"])
        uf_max, uf_mean = _diff(trace["u_fused"], base_trace["u_fused"])
        s_max, s_mean = _diff(trace["s"], base_trace["s"])
        # determinism
        trace2 = _trace_block0(model, x)
        dmax, dmean = _diff(trace2["logits"], trace["logits"])
        print(
            f"{variant}: logits(max/mean)={logits_max:.4e}/{logits_mean:.4e} "
            f"u_hat={uhat_max:.4e}/{uhat_mean:.4e} u={u_max:.4e}/{u_mean:.4e} "
            f"u_fused={uf_max:.4e}/{uf_mean:.4e} s={s_max:.4e}/{s_mean:.4e} "
            f"determinism(logits)={dmax:.2e}/{dmean:.2e}"
        )
        if trace.get("step_trace"):
            print(f"  t0: {trace['step_trace'].get('t0', {})} | t1: {trace['step_trace'].get('t1', {})}")

    # Dynamics buckets (positions)
    print("\nPosition Buckets (Normal/Shifted, precision base)")
    for dataset_name, data_file in datasets:
        data_path = os.path.join(paths.DATA_DIR, data_file)
        if not os.path.exists(data_path):
            continue
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        _position_stats(precision_base, precision_cfg, data, dataset_name)

    # Stress tests: bursts, switches, drift
    if os.path.exists(os.path.join(paths.DATA_DIR, "val.bin")) and os.path.exists(os.path.join(paths.DATA_DIR, "test_shifted.bin")):
        base_tokens = _slice_tokens(np.memmap(os.path.join(paths.DATA_DIR, "val.bin"), dtype=np.uint16, mode="r"),
                                    precision_cfg.max_seq_len * 4 + 1)
        shifted_tokens = _slice_tokens(np.memmap(os.path.join(paths.DATA_DIR, "test_shifted.bin"), dtype=np.uint16, mode="r"),
                                       precision_cfg.max_seq_len * 4 + 1)
        rng = np.random.default_rng(1337)
        stress = []
        for L in [4, 8, 16]:
            tokens = _corrupt_blocks(base_tokens, precision_cfg.vocab_size, L, 0.2, rng)
            stress.append(("Burst", f"L{L}", tokens))
        # Switch boundary
        tokens = np.concatenate([base_tokens[:64], shifted_tokens[:64]], axis=0)
        stress.append(("Switch", "N64S64", tokens))
        tokens = np.concatenate([shifted_tokens[:64], base_tokens[:64]], axis=0)
        stress.append(("Switch", "S64N64", tokens))
        # Gradual drift
        mix = base_tokens.copy()
        for i in range(len(mix)):
            alpha = i / max(1, len(mix) - 1)
            if rng.random() < alpha:
                mix[i] = shifted_tokens[i]
        stress.append(("Drift", "linear", mix))
        for model_type, model, cfg in [
            ("standard", standard_base, standard_cfg),
            ("standard_plus", standard_plus_base, standard_plus_cfg),
            ("precision", precision_base, precision_cfg),
        ]:
            for ds_name, variant, tokens in stress:
                record, rows = _focused_eval_run(
                    model=model,
                    cfg=cfg,
                    data=tokens,
                    dataset_name=ds_name,
                    model_type=model_type,
                    eval_mode="A_forward_updates_on",
                    reset_mode="never",
                    train_meta=train_meta,
                    max_steps=10,
                )
                csv_name = f"robust2_slice_{model_type}_{ds_name}_{variant}.csv"
                csv_path = os.path.join(paths.METRICS_DIR, csv_name)
                _write_token_csv(csv_path, rows)
                _emit(record, variant, model_type, ds_name, "A_forward_updates_on", "never")
                if record.get("segment_metrics"):
                    seg = record["segment_metrics"]
                    print(f"  segments: first_half loss={seg['first_half']['loss']:.4f} top1={seg['first_half']['top1']:.3f} | "
                          f"second_half loss={seg['second_half']['loss']:.4f} top1={seg['second_half']['top1']:.3f}")
                if record.get("adaptation_metrics"):
                    print(f"  time_to_recover={record['adaptation_metrics']['time_to_recover']}")

    # Hyperparameter sweeps on both Normal and Shifted
    sweep_params = {
        "alpha": [precision_cfg.alpha * v for v in [0.5, 1, 2, 5, 10]],
        "beta": [precision_cfg.beta + v for v in [-1.0, -0.5, 0.0, 0.5]],
        "Q1": [precision_cfg.Q1 * v for v in [0, 0.25, 0.5, 1, 2, 4]],
        "eta_R": [precision_cfg.eta_R * v for v in [0, 0.25, 0.5, 1, 2]],
        "R0": [0.1, 1.0, 10.0],
        "P0": [0.1, 1.0, 10.0],
    }
    for pname, values in sweep_params.items():
        for v in values:
            cfg = PPConfig(**precision_cfg.__dict__)
            setattr(cfg, pname, float(v))
            model = PPTransformerLM(cfg).to(device)
            _load_state_flexible(model, precision_state)
            for dataset_name, data_file in datasets:
                data_path = os.path.join(paths.DATA_DIR, data_file)
                if not os.path.exists(data_path):
                    continue
                data = np.memmap(data_path, dtype=np.uint16, mode="r")
                record, rows = _focused_eval_run(
                    model=model,
                    cfg=cfg,
                    data=data,
                    dataset_name=dataset_name,
                    model_type="precision",
                    eval_mode="A_forward_updates_on",
                    reset_mode="never",
                    train_meta=train_meta,
                    max_steps=10,
                )
                variant = f"{pname}={v}"
                csv_name = f"robust2_slice_precision_{dataset_name}_{variant}.csv"
                csv_path = os.path.join(paths.METRICS_DIR, csv_name)
                _write_token_csv(csv_path, rows)
                _emit(record, variant, "precision", dataset_name, "A_forward_updates_on", "never")

    # Dataset integrity checks for ShiftStrength datasets
    if os.path.exists(os.path.join(paths.DATA_DIR, "val.bin")) and os.path.exists(os.path.join(paths.DATA_DIR, "test_shifted.bin")):
        base_tokens = _slice_tokens(np.memmap(os.path.join(paths.DATA_DIR, "val.bin"), dtype=np.uint16, mode="r"),
                                    precision_cfg.max_seq_len * 10 + 1)
        shifted_tokens = _slice_tokens(np.memmap(os.path.join(paths.DATA_DIR, "test_shifted.bin"), dtype=np.uint16, mode="r"),
                                       precision_cfg.max_seq_len * 10 + 1)
        rng = np.random.default_rng(1337)
        for s in [0.25, 0.5, 1.0]:
            mask = rng.random(base_tokens.shape) < s
            tokens = base_tokens.copy()
            tokens[mask] = shifted_tokens[mask]
            # KL divergence
            hist_base = np.bincount(base_tokens, minlength=precision_cfg.vocab_size).astype(np.float64)
            hist_tok = np.bincount(tokens, minlength=precision_cfg.vocab_size).astype(np.float64)
            p = hist_base / max(hist_base.sum(), 1.0)
            q = hist_tok / max(hist_tok.sum(), 1.0)
            kl = float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))
            rare_thresh = np.quantile(hist_base, 0.1)
            rare_ids = np.where(hist_base <= rare_thresh)[0]
            if len(rare_ids) > 0:
                frac_rare = float(np.isin(tokens, rare_ids).mean())
            else:
                frac_rare = 0.0
            print(f"ShiftStrength {s}x: KL={kl:.4f}, mean={tokens.mean():.2f}, std={tokens.std():.2f}, rare_frac~{frac_rare:.4f}")

    jsonl.close()
    print(f"\nFull JSON saved to: {jsonl_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--focused2", action="store_true")
    parser.add_argument("--focoused2", action="store_true")
    args, _ = parser.parse_known_args()
    if args.focused2 or args.focoused2:
        _focused2_main()
        return
    if args.focused:
        _focused_main()
        return

    torch.manual_seed(0)
    np.random.seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hparams = _read_training_hparams()

    _print_header("Robust Overview")
    print(f"Device: {device}")
    print(f"Repo: {ROOT}")
    if hparams:
        print(f"Detected training hparams: {hparams}")
    else:
        print("Training hparams not found; inferring from checkpoints.")

    # Load checkpoints
    precision_ckpt = os.path.join(paths.CHECKPOINT_DIR, "precision_best.pt")
    standard_ckpt = os.path.join(paths.CHECKPOINT_DIR, "standard_best.pt")
    if not os.path.exists(precision_ckpt) or not os.path.exists(standard_ckpt):
        print("Missing checkpoints. Expected:")
        print(f"  {precision_ckpt}")
        print(f"  {standard_ckpt}")
        return

    precision_state = _load_state(precision_ckpt)
    standard_state = _load_state(standard_ckpt)

    precision_cfg = _infer_precision_config(precision_state, hparams)
    standard_cfg = _infer_standard_config(standard_state, hparams)
    standard_plus_ckpt = _ensure_standard_plus_trained(standard_cfg, hparams)
    standard_plus_state = _load_state(standard_plus_ckpt)
    standard_plus_cfg = _infer_standard_config(standard_plus_state, hparams)

    print(f"Precision (internal) cfg: d_model={precision_cfg.d_model}, n_layers={precision_cfg.n_layers}, n_heads={precision_cfg.n_heads}, block={precision_cfg.max_seq_len}")
    print(f"Standard  cfg: d_model={standard_cfg.d_model}, n_layers={standard_cfg.n_layers}, n_heads={standard_cfg.n_heads}, block={standard_cfg.max_seq_len}")
    print(f"Standard+ cfg: d_model={standard_plus_cfg.d_model}, n_layers={standard_plus_cfg.n_layers}, n_heads={standard_plus_cfg.n_heads}, block={standard_plus_cfg.max_seq_len}")

    # Load base models
    precision_base = PPTransformerLM(precision_cfg).to(device)
    standard_base = StandardTransformer(standard_cfg).to(device)
    standard_plus_base = StandardPlusTransformer(StandardPlusConfig(
        vocab_size=standard_plus_cfg.vocab_size,
        max_seq_len=standard_plus_cfg.max_seq_len,
        d_model=standard_plus_cfg.d_model,
        n_layers=standard_plus_cfg.n_layers,
        n_heads=standard_plus_cfg.n_heads,
        d_ff=standard_plus_cfg.d_ff,
        dropout=standard_plus_cfg.dropout,
    )).to(device)

    prec_load = _load_state_flexible(precision_base, precision_state)
    std_load = _load_state_flexible(standard_base, standard_state)
    stdp_load = _load_state_flexible(standard_plus_base, standard_plus_state)
    print(f"Precision load: {prec_load}")
    print(f"Standard  load: {std_load}")
    print(f"Standard+ load: {stdp_load}")

    _print_math_explainer()

    # Baseline evaluation using eval script (official metrics)
    _print_header("Baseline Metrics (via scripts/evaluate.py)")
    datasets = [
        ("val.bin", str(paths.DATA_DIR), "Normal"),
        ("test_shifted.bin", str(paths.DATA_DIR), "Shifted"),
        ("test_random_injected.bin", str(paths.DATA_DIR), "Random Injected"),
    ]

    baseline_results = {"standard": {}, "standard_plus": {}, "precision": {}}
    for model_type in ("standard", "standard_plus", "precision"):
        for data_file, data_dir, name in datasets:
            data_path = os.path.join(data_dir, data_file)
            if not os.path.exists(data_path):
                print(f"Skipping {name} (missing {data_path})")
                continue
            if model_type == "standard":
                cfg = standard_cfg
            elif model_type == "standard_plus":
                cfg = standard_plus_cfg
            else:
                cfg = precision_cfg
            args = _build_eval_args(model_type, cfg, data_file, data_dir, use_normal_precision=False)
            print(f"Evaluating {model_type} on {name}...")
            res = eval_script.evaluate(args)
            baseline_results[model_type][name] = res
            if res:
                print(json.dumps(res, indent=2))

    # Scale shift stability summary
    _print_header("Scale-Shift Stability Summary")
    for model_type in ("standard", "standard_plus", "precision"):
        base = baseline_results[model_type].get("Normal")
        shifted = baseline_results[model_type].get("Shifted")
        if not base or not shifted:
            print(f"{model_type}: insufficient data for stability summary")
            continue
        loss_ratio = shifted["loss"] / max(base["loss"], 1e-8)
        delta_gap = shifted["adaptation_delta"] - base["adaptation_delta"]
        print(f"{model_type}: loss ratio (shifted/normal) = {loss_ratio:.3f}, delta gap = {delta_gap:.4f}")

    # Ablations / toggles (Normal)
    _print_header("Precision-Internal Ablations / Toggles (Quick Eval)")
    ablations = [
        ("base", {}),
        ("gate_off_k0", {"k_g": 0.0}),
        ("no_R_update", {"eta_R": 0.0}),
        ("no_c_effect", {"Q1": 0.0}),
    ]
    ablation_metrics = {}

    data_file = "val.bin"
    data_path = os.path.join(paths.DATA_DIR, data_file)
    if not os.path.exists(data_path):
        print(f"Skipping ablations (missing {data_path})")
    else:
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        for name, overrides in ablations:
            cfg = PPConfig(**precision_cfg.__dict__)
            for k, v in overrides.items():
                setattr(cfg, k, v)
            model = PPTransformerLM(cfg).to(device)
            load_info = _load_state_flexible(model, precision_state)
            model.eval()
            metrics = _mini_eval(
                model=model,
                data=data,
                block_size=cfg.max_seq_len,
                max_steps=50,
                device=device,
                model_type="precision",
                force_r=None,
                reset_mode="reset_never",
            )
            ablation_metrics[name] = metrics
            print(f"\nVariant: {name}")
            print(f"  load: {load_info}")
            print(f"  loss={metrics['loss']:.4f}, ppl={metrics['perplexity']:.2f}, delta={metrics['adaptation_delta']:.4f}")
            print(f"  mean z2={metrics['mean_z2']}, c={metrics['mean_c']}, K={metrics['mean_K']}, R={metrics['mean_R']}")

    # Deep internal inspection on Normal vs Shifted
    _print_header("Internal Signal Drift (Normal vs Shifted)")
    internal_stats = {}
    for name, data_file in (("Normal", "val.bin"), ("Shifted", "test_shifted.bin")):
        data_path = os.path.join(paths.DATA_DIR, data_file)
        if not os.path.exists(data_path):
            print(f"Skipping {name} (missing {data_path})")
            continue
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        metrics = _mini_eval(
            model=precision_base,
            data=data,
            block_size=precision_cfg.max_seq_len,
            max_steps=80,
            device=device,
            model_type="precision",
            force_r=None,
            reset_mode="reset_never",
        )
        internal_stats[name] = metrics
        print(f"{name}: loss={metrics['loss']:.4f}, delta={metrics['adaptation_delta']:.4f}, mean z2={metrics['mean_z2']}, mean c={metrics['mean_c']}, mean K={metrics['mean_K']}, mean R={metrics['mean_R']}")
        if metrics.get("c_quantiles") is not None:
            c_q = metrics["c_quantiles"]
            z_q = metrics["z2_quantiles"]
            r_q = metrics["R_quantiles"]
            frac = metrics["c_frac_gt_0_5"]
            print(
                f"  c quantiles p50={c_q[0.5]:.4f}, p90={c_q[0.9]:.4f}, p99={c_q[0.99]:.4f} | frac(c>0.5)={frac:.4f}"
            )
            print(
                f"  z2 quantiles p50={z_q[0.5]:.4f}, p90={z_q[0.9]:.4f}, p99={z_q[0.99]:.4f} | R quantiles p50={r_q[0.5]:.4f}, p90={r_q[0.9]:.4f}, p99={r_q[0.99]:.4f}"
            )

    # Shifted ablations
    _print_header("Precision-Internal Ablations on Shifted (Quick Eval)")
    ablation_shifted = {}
    data_path = os.path.join(paths.DATA_DIR, "test_shifted.bin")
    if not os.path.exists(data_path):
        print(f"Skipping shifted ablations (missing {data_path})")
    else:
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        for name, overrides in ablations:
            cfg = PPConfig(**precision_cfg.__dict__)
            for k, v in overrides.items():
                setattr(cfg, k, v)
            model = PPTransformerLM(cfg).to(device)
            load_info = _load_state_flexible(model, precision_state)
            model.eval()
            metrics = _mini_eval(
                model=model,
                data=data,
                block_size=cfg.max_seq_len,
                max_steps=50,
                device=device,
                model_type="precision",
                force_r=None,
                reset_mode="reset_never",
            )
            ablation_shifted[name] = metrics
            print(f"\nVariant: {name}")
            print(f"  load: {load_info}")
            print(f"  loss={metrics['loss']:.4f}, ppl={metrics['perplexity']:.2f}, delta={metrics['adaptation_delta']:.4f}")
            print(f"  mean z2={metrics['mean_z2']}, c={metrics['mean_c']}, K={metrics['mean_K']}, R={metrics['mean_R']}")

    # Eval reset modes + control modes
    _print_header("Eval Reset Modes + Control Modes (Normal and Shifted)")
    reset_modes = ["reset_per_batch", "reset_per_block", "reset_never"]
    control_modes = [
        ("A_forward_updates_on", "updates_on"),
        ("B_forward_updates_off", "updates_off"),
        ("C_forward_off", "control_off"),
    ]
    datasets = [("Normal", "val.bin"), ("Shifted", "test_shifted.bin")]
    reset_control_results = {}
    for ds_name, ds_file in datasets:
        data_path = os.path.join(paths.DATA_DIR, ds_file)
        if not os.path.exists(data_path):
            print(f"Skipping {ds_name} (missing {data_path})")
            continue
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        reset_control_results.setdefault(ds_name, {})
        print(f"\nDataset: {ds_name}")
        for label, mode in control_modes:
            model, load_info = _make_control_model(precision_cfg, precision_state, mode, device)
            reset_control_results[ds_name].setdefault(label, {})
            print(f"  {label} | load: {load_info}")
            for reset_mode in reset_modes:
                metrics = _mini_eval(
                    model=model,
                    data=data,
                    block_size=precision_cfg.max_seq_len,
                    max_steps=40,
                    device=device,
                    model_type="precision",
                    force_r=None,
                    reset_mode=reset_mode,
                )
                reset_control_results[ds_name][label][reset_mode] = metrics
                print(
                    f"    {reset_mode}: loss={metrics['loss']:.4f}, ppl={metrics['perplexity']:.2f}, delta={metrics['adaptation_delta']:.4f}"
                )
        print("  Note: internal model has no persistent cross-batch state; reset modes may be equivalent.")

    _print_header("Mechanistic Result Summary (Auto)")
    # 1) No cross-sample carryover (reset modes identical)
    for ds_name in ("Normal", "Shifted"):
        if ds_name not in reset_control_results or "A_forward_updates_on" not in reset_control_results[ds_name]:
            continue
        a_modes = reset_control_results[ds_name]["A_forward_updates_on"]
        losses = [a_modes[m]["loss"] for m in reset_modes if m in a_modes]
        if losses:
            max_diff = max(losses) - min(losses)
            print(f"{ds_name}: reset-mode loss spread (A) = {max_diff:.4f}")
            if max_diff < 1e-3:
                print(f"  -> No cross-sample carryover detectable for {ds_name}.")
            else:
                print(f"  -> Reset modes differ for {ds_name}; check state usage.")

    # 2) Updates required vs control-off
    for ds_name in ("Normal", "Shifted"):
        try:
            a = reset_control_results[ds_name]["A_forward_updates_on"]["reset_never"]["loss"]
            b = reset_control_results[ds_name]["B_forward_updates_off"]["reset_never"]["loss"]
            c = reset_control_results[ds_name]["C_forward_off"]["reset_never"]["loss"]
        except Exception:
            continue
        print(f"{ds_name}: A={a:.4f}, B={b:.4f}, C={c:.4f}")
        if b > a + 0.1 and c >= b - 0.05:
            print("  -> Win requires online updates; static forward alone collapses.")

    # 3) Shift robustness dominated by Q1 c-effect
    if ablation_shifted.get("base") and ablation_shifted.get("no_c_effect"):
        base_loss = ablation_shifted["base"]["loss"]
        no_c_loss = ablation_shifted["no_c_effect"]["loss"]
        print(f"Shifted: base={base_loss:.4f}, no_c_effect={no_c_loss:.4f}")
        if no_c_loss > base_loss * 1.2:
            print("  -> Shift robustness dominated by c->Q->P->K pathway.")

    # 4) Surprise gate relevance
    if ablation_metrics.get("base") and ablation_metrics.get("gate_off_k0"):
        base_loss = ablation_metrics["base"]["loss"]
        gate_loss = ablation_metrics["gate_off_k0"]["loss"]
        print(f"Normal: base={base_loss:.4f}, gate_off_k0={gate_loss:.4f}")
        if abs(gate_loss - base_loss) < 0.01:
            print("  -> Surprise gate is minor under current settings.")

    # 5) c distribution as a gate
    norm_stats = internal_stats.get("Normal")
    shift_stats = internal_stats.get("Shifted")
    if norm_stats and shift_stats:
        c_frac_n = norm_stats.get("c_frac_gt_0_5", None)
        c_frac_s = shift_stats.get("c_frac_gt_0_5", None)
        if c_frac_n is not None and c_frac_s is not None:
            print(f"c>0.5 fraction: normal={c_frac_n:.4f}, shifted={c_frac_s:.4f}")
            if c_frac_n < 0.01 and c_frac_s < 0.01:
                print("  -> c is not acting like a binary gate; it's a small continuous modulator.")
        if norm_stats.get("mean_c") is not None and shift_stats.get("mean_c") is not None:
            if shift_stats["mean_c"] < norm_stats["mean_c"] and shift_stats["loss"] > norm_stats["loss"]:
                print("  -> Inconsistency: mean c decreases on shift while loss increases.")

    _print_header("Interpretation + Highest ROI Next Experiments")
    print(
        "Your logs already contain the answer for where to dig: the gains are dominated by the c-effect path,\n"
        "not by the R update or the surprise gate. Use the ablation table to confirm this."
    )
    base_m = ablation_metrics.get("base")
    k0_m = ablation_metrics.get("gate_off_k0")
    r0_m = ablation_metrics.get("no_R_update")
    c0_m = ablation_metrics.get("no_c_effect")
    if base_m and k0_m and r0_m and c0_m:
        print("\nObserved quick-eval (Normal):")
        print(f"  base:        loss={base_m['loss']:.4f}")
        print(f"  gate_off_k0: loss={k0_m['loss']:.4f}  (surprise gate off)")
        print(f"  no_R_update: loss={r0_m['loss']:.4f}  (eta_R=0)")
        print(f"  no_c_effect: loss={c0_m['loss']:.4f}  (Q1=0)")
        print(
            "\nIf no_c_effect is much worse than base while gate_off_k0 and no_R_update are small hits,\n"
            "the dominant mechanism is: c_t -> Q_t -> P_prior -> K_t -> u_fused -> s_t."
        )
    else:
        print(
            "\nAblation metrics missing. Re-run to see loss deltas for base/gate_off_k0/no_R_update/no_c_effect."
        )

    print(
        "\nHighest ROI next experiments:\n"
        "1) Kill state carryover and re-evaluate\n"
        "   - Reset internal state every chunk (or every sample).\n"
        "   - Reset only at document boundaries (if you have them).\n"
        "   - Never reset (current behavior).\n"
        "   If the gain disappears with per-sample resets, the eval is measuring cross-sample adaptation.\n"
        "\n"
        "2) Freeze updates but keep the forward path\n"
        "   - Stateful forward, but no updates to M/V/E/logR/P (treat constants).\n"
        "   - Fully updating (current).\n"
        "   If no-update keeps most gains, the architecture is better; if not, it's online adaptation.\n"
        "\n"
        "3) Capacity control\n"
        "   - Precision loads more tensors than Standard; match parameter counts to avoid confounds.\n"
        "\n"
        "4) Diagnose directionality of c_t under shift\n"
        "   - Sweep alpha (x2, x5, x10), reduce beta, increase Q1.\n"
        "   - Log distributions (not just means) of c_t, K_t, and logR_t changes.\n"
        "\n"
        "5) Run the same ablations on test_shifted.bin\n"
        "   - base, gate_off_k0, no_R_update, no_c_effect on shifted.\n"
        "   If no_c_effect kills shifted robustness much more than normal, you found the mechanism."
    )

    _print_header("Red Flags / Metric Hygiene")
    print(
        "1) Standard has mean_k/mean_R/r_noise_ratio = 0 by design; do not compare those across models.\n"
        "2) If mean c is tiny and decreases on shift while loss increases, the surprise detector may be\n"
        "   off-scale or saturated. That warrants the c_t parameter sweeps above."
    )

    # Leakage checks
    _print_header("Leakage Checks (Causality Sanity)")
    prec_leak = _leakage_check(precision_base, "precision", precision_cfg.vocab_size, device=device)
    std_leak = _leakage_check(standard_base, "standard", standard_cfg.vocab_size, device=device)
    print(f"Precision leakage check: {prec_leak}")
    print(f"Standard  leakage check: {std_leak}")
    print("Interpretation: early-position deltas should be ~0.0; larger values suggest causal leakage.")

    _print_header("Notes / Caveats")
    print(
        "- This overview uses the internal precision transformer only (no fast weights, RoPE, disentangling, or encoder-decoder).\n"
        "- Ablations toggle internal parameters only (k_g, eta_R, Q1).\n"
        "- Precision stats focus on layer0 attn signals to keep the overview light; extend if you want full-layer dumps."
    )


if __name__ == "__main__":
    main()
