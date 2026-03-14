from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Helper to disable compilation for recurrent loops (forces graph break)
def _disable_compile(fn):
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    elif hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        return torch._dynamo.disable(fn)
    return fn


@dataclass
class TrajectoryDoubtConfig:
    d_model: int
    d_proj: int = 128
    n_events: int = 32
    variant: str = "legacy"  # legacy | regime_v2 | sticky_hmm
    k_step: int = 8
    tau_s: float = 0.05
    tau_td: float = 0.05
    baseline_lam: float = 0.01
    td_a: float = 0.7
    td_b: float = 0.3
    w1: float = 1.0
    w2: float = 1.0
    w4: float = 1.0
    mlp_hidden: int = 128
    detach_h: bool = True
    # Predictive objective over future slow-state latents.
    loss_w_pred: float = 1.0
    loss_w_stability: float = 0.1
    loss_w_ebs: float = 0.1
    loss_min_events: int = 5
    pred_logvar_min: float = -8.0
    pred_logvar_max: float = 4.0
    # Regime-v2 extras.
    regime_temp: float = 1.0
    cp_target_rate: float = 0.03
    loss_w_usage: float = 0.1
    loss_w_conf: float = 0.05
    loss_w_skill: float = 0.5
    loss_w_cp: float = 0.1
    skill_margin: float = 0.0
    skill_gamma: float = 0.9
    td_w_cp: float = 0.4
    eps: float = 1e-8


class _TDPredictor(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, out_dim: Optional[int] = None):
        super().__init__()
        out_dim = d_in if out_dim is None else out_dim
        if d_hidden <= 0:
            self.backbone = nn.Identity()
            hidden_dim = d_in
        else:
            self.backbone = nn.Sequential(
                nn.Linear(d_in, d_hidden),
                nn.GELU(),
            )
            hidden_dim = d_hidden
        self.mu = nn.Linear(hidden_dim, out_dim)
        self.logvar = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.backbone(x)
        return self.mu(z), self.logvar(z)


def _ema_update(prev: torch.Tensor, cur: torch.Tensor, lam: float) -> torch.Tensor:
    return (1.0 - lam) * prev + lam * cur


def _kl_divergence(q: torch.Tensor, p: torch.Tensor, eps: float) -> torch.Tensor:
    q = torch.clamp(q, min=eps)
    p = torch.clamp(p, min=eps)
    return torch.sum(q * (torch.log(q) - torch.log(p)), dim=-1, keepdim=True)


def _entropy(q: torch.Tensor, eps: float) -> torch.Tensor:
    q = torch.clamp(q, min=eps)
    return -torch.sum(q * torch.log(q), dim=-1, keepdim=True)


def _gaussian_nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    logvar_min: float,
    logvar_max: float,
    eps: float,
) -> torch.Tensor:
    # Positive predictive-error surrogate: avoids negative-loss collapse from raw log-variance terms.
    lv = torch.clamp(logvar, min=logvar_min, max=logvar_max)
    var = torch.exp(lv)
    err2 = (target - mu) * (target - mu)
    nll = 0.5 * (err2 / (var + eps) + torch.log1p(var))
    return torch.mean(nll, dim=-1, keepdim=True)


class TrajectoryDoubt(nn.Module):
    def __init__(self, cfg: TrajectoryDoubtConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.d_model, cfg.d_proj)
        self.event_head = nn.Linear(cfg.d_proj, cfg.n_events)
        if cfg.variant == "legacy":
            self.prior = nn.Linear(cfg.n_events, cfg.n_events)
            self.g1 = _TDPredictor(cfg.d_proj, cfg.mlp_hidden)
            self.g2 = _TDPredictor(cfg.d_proj, cfg.mlp_hidden)
            self.g4 = _TDPredictor(cfg.d_proj, cfg.mlp_hidden)
        elif cfg.variant == "regime_v2":
            self.transition = nn.Parameter(torch.zeros(cfg.n_events, cfg.n_events))
            self.cp_head = nn.Sequential(
                nn.Linear(cfg.d_proj * 3, cfg.mlp_hidden),
                nn.GELU(),
                nn.Linear(cfg.mlp_hidden, 1),
            )
            hz_hidden = max(8, cfg.mlp_hidden // 4)
            self.hazard_head = nn.Sequential(
                nn.Linear(1, hz_hidden),
                nn.GELU(),
                nn.Linear(hz_hidden, 1),
            )
            pred_in_dim = cfg.d_proj + cfg.n_events + 1
            self.g1 = _TDPredictor(pred_in_dim, cfg.mlp_hidden, out_dim=cfg.d_proj)
            self.g2 = _TDPredictor(pred_in_dim, cfg.mlp_hidden, out_dim=cfg.d_proj)
            self.g4 = _TDPredictor(pred_in_dim, cfg.mlp_hidden, out_dim=cfg.d_proj)
        elif cfg.variant == "sticky_hmm":
            self.transition = nn.Parameter(torch.zeros(cfg.n_events, cfg.n_events))
            self.cp_head = nn.Sequential(
                nn.Linear(cfg.d_proj * 3, cfg.mlp_hidden),
                nn.GELU(),
                nn.Linear(cfg.mlp_hidden, 1),
            )
            hz_hidden = max(8, cfg.mlp_hidden // 4)
            self.hazard_head = nn.Sequential(
                nn.Linear(1, hz_hidden),
                nn.GELU(),
                nn.Linear(hz_hidden, 1),
            )
            self.regime_mu = nn.Parameter(torch.randn(cfg.n_events, cfg.d_proj) * 0.02)
            with torch.no_grad():
                # Start from low change probability; avoid trivial high-hazard collapse.
                self.cp_head[-1].bias.fill_(-3.5)
                self.hazard_head[-1].bias.fill_(-3.5)
        else:
            raise ValueError(f"Unknown TrajectoryDoubt variant: {cfg.variant}")



    def forward(self, h: torch.Tensor, compute_loss: bool = False) -> Dict[str, torch.Tensor]:
        if self.cfg.variant == "regime_v2":
            return self._forward_regime_v2(h, compute_loss=compute_loss)
        if self.cfg.variant == "sticky_hmm":
            return self._forward_sticky_hmm(h, compute_loss=compute_loss)
        return self._forward_legacy(h, compute_loss=compute_loss)

    @_disable_compile
    def _forward_legacy(self, h: torch.Tensor, compute_loss: bool = False) -> Dict[str, torch.Tensor]:
        # Explicit graph break as fallback
        if hasattr(torch, "_dynamo"):
            torch._dynamo.graph_break()
        if self.cfg.detach_h:
            h = h.detach()
        proj = self.proj(h)
        B, T, _ = proj.shape
        device = proj.device
        dtype = proj.dtype

        td_seq = torch.zeros((B, T, 1), device=device, dtype=dtype)
        ebs_seq = torch.zeros_like(td_seq)
        mhp_seq = torch.zeros_like(td_seq)
        pred_h1_seq = torch.zeros_like(td_seq)
        pred_h2_seq = torch.zeros_like(td_seq)
        pred_h4_seq = torch.zeros_like(td_seq)
        ent_seq = torch.zeros_like(td_seq)

        s_state: Optional[torch.Tensor] = None
        q_prev: Optional[torch.Tensor] = None
        td_ema = torch.zeros((B, 1), device=device, dtype=dtype)
        baseline = torch.zeros((B, 1), device=device, dtype=dtype)

        last_q = None
        last_ebs = torch.zeros((B, 1), device=device, dtype=dtype)
        last_mhp = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_ent = torch.zeros((B, 1), device=device, dtype=dtype)
        last_td = torch.zeros((B, 1), device=device, dtype=dtype)

        preds1: List[Tuple[torch.Tensor, torch.Tensor]] = []
        preds2: List[Tuple[torch.Tensor, torch.Tensor]] = []
        preds4: List[Tuple[torch.Tensor, torch.Tensor]] = []
        q_events: List[torch.Tensor] = []

        pred_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        pred_count = 0
        ebs_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        ebs_count = 0

        event_idx = 0
        for t in range(T):
            if s_state is None:
                s_state = proj[:, t, :]
                q_prev = F.softmax(self.event_head(s_state), dim=-1)
                last_q = q_prev
                last_ent = _entropy(q_prev, self.cfg.eps)
                preds1.append(self.g1(s_state))
                preds2.append(self.g2(s_state))
                preds4.append(self.g4(s_state))
                q_events.append(q_prev)
                event_idx += 1
            elif (t % self.cfg.k_step) != 0:
                pass
            else:
                s_state = _ema_update(s_state, proj[:, t, :], self.cfg.tau_s)
                q = F.softmax(self.event_head(s_state), dim=-1)
                p = F.softmax(self.prior(q_prev), dim=-1) if q_prev is not None else q
                ebs = _kl_divergence(q, p, self.cfg.eps)

                mhp = torch.zeros((B, 1), device=device, dtype=dtype)
                nll_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
                nll_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
                nll_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
                # Causal-only: compare current slow state to predictions emitted at earlier event steps.
                if event_idx >= 1:
                    mu1, lv1 = preds1[event_idx - 1]
                    nll_h1 = _gaussian_nll(
                        s_state,
                        mu1,
                        lv1,
                        self.cfg.pred_logvar_min,
                        self.cfg.pred_logvar_max,
                        self.cfg.eps,
                    )
                    mhp = mhp + self.cfg.w1 * nll_h1
                if event_idx >= 2:
                    mu2, lv2 = preds2[event_idx - 2]
                    nll_h2 = _gaussian_nll(
                        s_state,
                        mu2,
                        lv2,
                        self.cfg.pred_logvar_min,
                        self.cfg.pred_logvar_max,
                        self.cfg.eps,
                    )
                    mhp = mhp + self.cfg.w2 * nll_h2
                if event_idx >= 4:
                    mu4, lv4 = preds4[event_idx - 4]
                    nll_h4 = _gaussian_nll(
                        s_state,
                        mu4,
                        lv4,
                        self.cfg.pred_logvar_min,
                        self.cfg.pred_logvar_max,
                        self.cfg.eps,
                    )
                    mhp = mhp + self.cfg.w4 * nll_h4

                if event_idx >= 1:
                    pred_sum = pred_sum + mhp
                    pred_count += 1
                    ebs_sum = ebs_sum + ebs
                    ebs_count += 1

                td_raw = self.cfg.td_a * ebs + self.cfg.td_b * mhp
                baseline = _ema_update(baseline, td_raw, self.cfg.baseline_lam)
                td_pos = torch.relu(td_raw - baseline)
                td_ema = _ema_update(td_ema, td_pos, self.cfg.tau_td)

                q_prev = q
                last_q = q
                last_ebs = ebs
                last_mhp = mhp
                last_h1 = nll_h1
                last_h2 = nll_h2
                last_h4 = nll_h4
                last_ent = _entropy(q, self.cfg.eps)
                last_td = td_ema

                preds1.append(self.g1(s_state))
                preds2.append(self.g2(s_state))
                preds4.append(self.g4(s_state))
                q_events.append(q)
                event_idx += 1

            if last_q is None:
                last_q = torch.full((B, self.cfg.n_events), 1.0 / self.cfg.n_events, device=device, dtype=dtype)
            td_seq[:, t:t+1, :] = last_td.unsqueeze(-1)
            ebs_seq[:, t:t+1, :] = last_ebs.unsqueeze(-1)
            mhp_seq[:, t:t+1, :] = last_mhp.unsqueeze(-1)
            pred_h1_seq[:, t:t+1, :] = last_h1.unsqueeze(-1)
            pred_h2_seq[:, t:t+1, :] = last_h2.unsqueeze(-1)
            pred_h4_seq[:, t:t+1, :] = last_h4.unsqueeze(-1)
            ent_seq[:, t:t+1, :] = last_ent.unsqueeze(-1)

        aux: Dict[str, torch.Tensor] = {
            "td": td_seq,
            "ebs": ebs_seq,
            "mhp": mhp_seq,
            "pred_nll_h1": pred_h1_seq,
            "pred_nll_h2": pred_h2_seq,
            "pred_nll_h4": pred_h4_seq,
            "q_entropy": ent_seq,
        }

        if compute_loss:
            loss_pred = torch.mean(pred_sum / max(pred_count, 1))
            loss_ebs = torch.mean(ebs_sum / max(ebs_count, 1))
            if len(q_events) >= max(self.cfg.loss_min_events, 2):
                q_stack = torch.stack(q_events, dim=1)
                dq = q_stack[:, 1:, :] - q_stack[:, :-1, :]
                loss_stability = torch.mean(dq * dq)
            else:
                loss_stability = torch.zeros((), device=device, dtype=dtype)
            td_loss = (
                self.cfg.loss_w_pred * loss_pred
                + self.cfg.loss_w_stability * loss_stability
                + self.cfg.loss_w_ebs * loss_ebs
            )
            aux["td_loss"] = td_loss
            aux["td_loss_pred"] = loss_pred
            aux["td_loss_stability"] = loss_stability
            aux["td_loss_ebs"] = loss_ebs

        return aux

    @_disable_compile
    def _forward_regime_v2(self, h: torch.Tensor, compute_loss: bool = False) -> Dict[str, torch.Tensor]:
        # Explicit graph break as fallback
        if hasattr(torch, "_dynamo"):
            torch._dynamo.graph_break()
        if self.cfg.detach_h:
            h = h.detach()
        proj = self.proj(h)
        B, T, _ = proj.shape
        device = proj.device
        dtype = proj.dtype
        n_events = self.cfg.n_events

        td_seq = torch.zeros((B, T, 1), device=device, dtype=dtype)
        ebs_seq = torch.zeros_like(td_seq)
        mhp_seq = torch.zeros_like(td_seq)
        pred_h1_seq = torch.zeros_like(td_seq)
        pred_h2_seq = torch.zeros_like(td_seq)
        pred_h4_seq = torch.zeros_like(td_seq)
        ent_seq = torch.zeros_like(td_seq)
        cp_seq = torch.zeros_like(td_seq)

        s_state: Optional[torch.Tensor] = None
        q_prev = torch.full((B, n_events), 1.0 / n_events, device=device, dtype=dtype)
        run_len = torch.zeros((B, 1), device=device, dtype=dtype)
        td_ema = torch.zeros((B, 1), device=device, dtype=dtype)
        baseline = torch.zeros((B, 1), device=device, dtype=dtype)

        last_td = torch.zeros((B, 1), device=device, dtype=dtype)
        last_ebs = torch.zeros((B, 1), device=device, dtype=dtype)
        last_mhp = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_ent = torch.full((B, 1), math.log(float(n_events)), device=device, dtype=dtype)
        last_cp = torch.zeros((B, 1), device=device, dtype=dtype)

        s_hist: List[torch.Tensor] = []
        preds1: List[Tuple[torch.Tensor, torch.Tensor]] = []
        preds2: List[Tuple[torch.Tensor, torch.Tensor]] = []
        preds4: List[Tuple[torch.Tensor, torch.Tensor]] = []
        q_events: List[torch.Tensor] = []
        cp_events: List[torch.Tensor] = []

        pred_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        pred_count = 0
        ebs_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        ebs_count = 0
        skill_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        skill_count = 0

        for t in range(T):
            do_event = s_state is None or (t % self.cfg.k_step) == 0
            if do_event:
                cur = proj[:, t, :]
                if s_state is None:
                    s_state = cur
                    cp_gate = torch.zeros((B, 1), device=device, dtype=dtype)
                    q = F.softmax(self.event_head(s_state) / max(self.cfg.regime_temp, 1e-6), dim=-1)
                    ebs = torch.zeros((B, 1), device=device, dtype=dtype)
                    mhp = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
                else:
                    s_prev = s_state
                    s_state = _ema_update(s_state, cur, self.cfg.tau_s)
                    delta = s_state - s_prev
                    cp_in = torch.cat([s_state, s_prev, torch.abs(delta)], dim=-1)
                    cp_prob = torch.sigmoid(self.cp_head(cp_in))
                    hazard = torch.sigmoid(self.hazard_head(run_len))
                    cp_gate = torch.clamp(0.5 * cp_prob + 0.5 * hazard, min=0.0, max=1.0)

                    q = F.softmax(self.event_head(s_state) / max(self.cfg.regime_temp, 1e-6), dim=-1)
                    trans_logits = torch.matmul(q_prev, self.transition)
                    p_trans = F.softmax(trans_logits, dim=-1)
                    p = (1.0 - cp_gate) * q_prev + cp_gate * p_trans
                    p = p / torch.clamp(p.sum(dim=-1, keepdim=True), min=self.cfg.eps)
                    ebs = _kl_divergence(q, p, self.cfg.eps)

                    mhp = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
                    nll_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
                    skill_acc = torch.zeros((B, 1), device=device, dtype=dtype)
                    skill_n = 0
                    event_idx = len(s_hist)
                    if event_idx >= 1:
                        mu1, lv1 = preds1[event_idx - 1]
                        nll_h1 = _gaussian_nll(
                            s_state, mu1, lv1, self.cfg.pred_logvar_min, self.cfg.pred_logvar_max, self.cfg.eps
                        )
                        mhp = mhp + self.cfg.w1 * nll_h1
                        mse_pred = torch.mean((s_state - mu1) * (s_state - mu1), dim=-1, keepdim=True)
                        mse_naive = torch.mean((s_state - s_hist[event_idx - 1]) * (s_state - s_hist[event_idx - 1]), dim=-1, keepdim=True)
                        skill_acc = skill_acc + torch.relu(
                            mse_pred - self.cfg.skill_gamma * mse_naive.detach() + self.cfg.skill_margin
                        )
                        skill_n += 1
                    if event_idx >= 2:
                        mu2, lv2 = preds2[event_idx - 2]
                        nll_h2 = _gaussian_nll(
                            s_state, mu2, lv2, self.cfg.pred_logvar_min, self.cfg.pred_logvar_max, self.cfg.eps
                        )
                        mhp = mhp + self.cfg.w2 * nll_h2
                        mse_pred = torch.mean((s_state - mu2) * (s_state - mu2), dim=-1, keepdim=True)
                        mse_naive = torch.mean((s_state - s_hist[event_idx - 2]) * (s_state - s_hist[event_idx - 2]), dim=-1, keepdim=True)
                        skill_acc = skill_acc + torch.relu(
                            mse_pred - self.cfg.skill_gamma * mse_naive.detach() + self.cfg.skill_margin
                        )
                        skill_n += 1
                    if event_idx >= 4:
                        mu4, lv4 = preds4[event_idx - 4]
                        nll_h4 = _gaussian_nll(
                            s_state, mu4, lv4, self.cfg.pred_logvar_min, self.cfg.pred_logvar_max, self.cfg.eps
                        )
                        mhp = mhp + self.cfg.w4 * nll_h4
                        mse_pred = torch.mean((s_state - mu4) * (s_state - mu4), dim=-1, keepdim=True)
                        mse_naive = torch.mean((s_state - s_hist[event_idx - 4]) * (s_state - s_hist[event_idx - 4]), dim=-1, keepdim=True)
                        skill_acc = skill_acc + torch.relu(
                            mse_pred - self.cfg.skill_gamma * mse_naive.detach() + self.cfg.skill_margin
                        )
                        skill_n += 1

                    if event_idx >= 1:
                        pred_sum = pred_sum + mhp
                        pred_count += 1
                        ebs_sum = ebs_sum + ebs
                        ebs_count += 1
                        skill_sum = skill_sum + (skill_acc / max(skill_n, 1))
                        skill_count += 1

                td_raw = self.cfg.td_w_cp * cp_gate + self.cfg.td_a * ebs + self.cfg.td_b * mhp
                baseline = _ema_update(baseline, td_raw, self.cfg.baseline_lam)
                td_pos = torch.relu(td_raw - baseline)
                td_ema = _ema_update(td_ema, td_pos, self.cfg.tau_td)
                run_len = (1.0 - cp_gate) * (run_len + 1.0) + cp_gate

                q_prev = q
                q_events.append(q)
                cp_events.append(cp_gate)
                s_hist.append(s_state)
                pred_feat = torch.cat([s_state, q, cp_gate], dim=-1)
                preds1.append(self.g1(pred_feat))
                preds2.append(self.g2(pred_feat))
                preds4.append(self.g4(pred_feat))

                last_td = td_ema
                last_ebs = ebs
                last_mhp = mhp
                last_h1 = nll_h1
                last_h2 = nll_h2
                last_h4 = nll_h4
                last_ent = _entropy(q, self.cfg.eps)
                last_cp = cp_gate

            td_seq[:, t:t+1, :] = last_td.unsqueeze(-1)
            ebs_seq[:, t:t+1, :] = last_ebs.unsqueeze(-1)
            mhp_seq[:, t:t+1, :] = last_mhp.unsqueeze(-1)
            pred_h1_seq[:, t:t+1, :] = last_h1.unsqueeze(-1)
            pred_h2_seq[:, t:t+1, :] = last_h2.unsqueeze(-1)
            pred_h4_seq[:, t:t+1, :] = last_h4.unsqueeze(-1)
            ent_seq[:, t:t+1, :] = last_ent.unsqueeze(-1)
            cp_seq[:, t:t+1, :] = last_cp.unsqueeze(-1)

        aux: Dict[str, torch.Tensor] = {
            "td": td_seq,
            "ebs": ebs_seq,
            "mhp": mhp_seq,
            "pred_nll_h1": pred_h1_seq,
            "pred_nll_h2": pred_h2_seq,
            "pred_nll_h4": pred_h4_seq,
            "q_entropy": ent_seq,
            "cp_prob": cp_seq,
        }

        if compute_loss:
            loss_pred = torch.mean(pred_sum / max(pred_count, 1))
            loss_ebs = torch.mean(ebs_sum / max(ebs_count, 1))
            loss_skill = torch.mean(skill_sum / max(skill_count, 1))
            if len(q_events) >= max(self.cfg.loss_min_events, 2):
                q_stack = torch.stack(q_events, dim=1)  # B,E,K
                cp_stack = torch.stack(cp_events, dim=1)  # B,E,1
                dq = q_stack[:, 1:, :] - q_stack[:, :-1, :]
                hold_w = 1.0 - cp_stack[:, 1:, :]
                loss_stability = torch.mean(hold_w * (dq * dq))

                mean_q = q_stack.mean(dim=(0, 1))
                uniform = torch.full_like(mean_q, 1.0 / float(n_events))
                loss_usage = torch.sum(
                    mean_q * (
                        torch.log(torch.clamp(mean_q, min=self.cfg.eps))
                        - torch.log(uniform)
                    )
                )
                loss_conf = torch.mean(_entropy(q_stack, self.cfg.eps)) / max(math.log(float(n_events)), self.cfg.eps)
                cp_mean = torch.mean(cp_stack)
                loss_cp = (cp_mean - self.cfg.cp_target_rate) * (cp_mean - self.cfg.cp_target_rate)
            else:
                loss_stability = torch.zeros((), device=device, dtype=dtype)
                loss_usage = torch.zeros((), device=device, dtype=dtype)
                loss_conf = torch.zeros((), device=device, dtype=dtype)
                loss_cp = torch.zeros((), device=device, dtype=dtype)

            td_loss = (
                self.cfg.loss_w_pred * loss_pred
                + self.cfg.loss_w_stability * loss_stability
                + self.cfg.loss_w_ebs * loss_ebs
                + self.cfg.loss_w_usage * loss_usage
                + self.cfg.loss_w_conf * loss_conf
                + self.cfg.loss_w_skill * loss_skill
                + self.cfg.loss_w_cp * loss_cp
            )
            aux["td_loss"] = td_loss
            aux["td_loss_pred"] = loss_pred
            aux["td_loss_stability"] = loss_stability
            aux["td_loss_ebs"] = loss_ebs
            aux["td_loss_usage"] = loss_usage
            aux["td_loss_conf"] = loss_conf
            aux["td_loss_skill"] = loss_skill
            aux["td_loss_cp"] = loss_cp

        return aux

    @_disable_compile
    def _forward_sticky_hmm(self, h: torch.Tensor, compute_loss: bool = False) -> Dict[str, torch.Tensor]:
        # Explicit graph break as fallback
        if hasattr(torch, "_dynamo"):
            torch._dynamo.graph_break()
        if self.cfg.detach_h:
            h = h.detach()
        proj = self.proj(h)
        B, T, _ = proj.shape
        device = proj.device
        dtype = proj.dtype
        n_events = self.cfg.n_events

        td_seq = torch.zeros((B, T, 1), device=device, dtype=dtype)
        ebs_seq = torch.zeros_like(td_seq)
        mhp_seq = torch.zeros_like(td_seq)
        pred_h1_seq = torch.zeros_like(td_seq)
        pred_h2_seq = torch.zeros_like(td_seq)
        pred_h4_seq = torch.zeros_like(td_seq)
        ent_seq = torch.zeros_like(td_seq)
        cp_seq = torch.zeros_like(td_seq)

        s_state: Optional[torch.Tensor] = None
        q_prev = torch.full((B, n_events), 1.0 / n_events, device=device, dtype=dtype)
        q_pred_prev = q_prev.clone()
        run_len = torch.zeros((B, 1), device=device, dtype=dtype)
        td_ema = torch.zeros((B, 1), device=device, dtype=dtype)
        baseline = torch.zeros((B, 1), device=device, dtype=dtype)

        last_td = torch.zeros((B, 1), device=device, dtype=dtype)
        last_ebs = torch.zeros((B, 1), device=device, dtype=dtype)
        last_mhp = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h1 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h2 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_h4 = torch.zeros((B, 1), device=device, dtype=dtype)
        last_ent = torch.full((B, 1), math.log(float(n_events)), device=device, dtype=dtype)
        last_cp = torch.zeros((B, 1), device=device, dtype=dtype)

        q_events: List[torch.Tensor] = []
        cp_events: List[torch.Tensor] = []
        pred_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        pred_count = 0
        ebs_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        ebs_count = 0
        dyn_sum = torch.zeros((B, 1), device=device, dtype=dtype)
        dyn_count = 0

        sticky_bias = torch.eye(n_events, device=device, dtype=dtype) * 2.0
        temp = max(self.cfg.regime_temp, 1e-6)

        for t in range(T):
            do_event = s_state is None or (t % self.cfg.k_step) == 0
            if do_event:
                cur = proj[:, t, :]
                if s_state is None:
                    s_state = cur
                    cp_gate = torch.zeros((B, 1), device=device, dtype=dtype)
                else:
                    s_prev = s_state
                    s_state = _ema_update(s_state, cur, self.cfg.tau_s)
                    delta = s_state - s_prev
                    cp_in = torch.cat([s_state, s_prev, torch.abs(delta)], dim=-1)
                    cp_prob = torch.sigmoid(self.cp_head(cp_in))
                    hazard = torch.sigmoid(self.hazard_head(run_len))
                    cp_gate = torch.clamp(0.5 * cp_prob + 0.5 * hazard, min=0.0, max=1.0)

                trans = F.softmax(self.transition + sticky_bias, dim=-1)
                p_trans = torch.matmul(q_prev, trans)
                p = (1.0 - cp_gate) * q_prev + cp_gate * p_trans
                p = p / torch.clamp(p.sum(dim=-1, keepdim=True), min=self.cfg.eps)

                mu = self.regime_mu.to(dtype=dtype)
                diff = s_state.unsqueeze(1) - mu.unsqueeze(0)
                dist2 = torch.mean(diff * diff, dim=-1)  # [B,K]
                emit_logits = -dist2 / temp
                post_logits = torch.log(torch.clamp(p, min=self.cfg.eps)) + emit_logits
                q = F.softmax(post_logits, dim=-1)

                ebs = _kl_divergence(q, p, self.cfg.eps)
                trans_only = torch.clamp(p_trans, min=self.cfg.eps)
                markov_kl = _kl_divergence(q, trans_only, self.cfg.eps)
                recon = torch.sum(q * dist2, dim=-1, keepdim=True)
                mhp = 0.5 * markov_kl + 0.5 * recon
                dyn = _kl_divergence(q, q_pred_prev, self.cfg.eps)

                td_raw = self.cfg.td_w_cp * cp_gate + self.cfg.td_a * ebs + self.cfg.td_b * mhp
                baseline = _ema_update(baseline, td_raw, self.cfg.baseline_lam)
                td_pos = torch.relu(td_raw - baseline)
                td_ema = _ema_update(td_ema, td_pos, self.cfg.tau_td)
                run_len = (1.0 - cp_gate) * (run_len + 1.0) + cp_gate

                q_prev = q
                q_pred_prev = (1.0 - cp_gate) * q + cp_gate * torch.matmul(q, trans)
                q_pred_prev = q_pred_prev / torch.clamp(q_pred_prev.sum(dim=-1, keepdim=True), min=self.cfg.eps)

                q_events.append(q)
                cp_events.append(cp_gate)
                pred_sum = pred_sum + recon
                pred_count += 1
                ebs_sum = ebs_sum + ebs
                ebs_count += 1
                dyn_sum = dyn_sum + dyn
                dyn_count += 1

                last_td = td_ema
                last_ebs = ebs
                last_mhp = mhp
                last_h1 = recon
                last_h2 = dyn
                last_h4 = markov_kl
                last_ent = _entropy(q, self.cfg.eps)
                last_cp = cp_gate

            td_seq[:, t:t+1, :] = last_td.unsqueeze(-1)
            ebs_seq[:, t:t+1, :] = last_ebs.unsqueeze(-1)
            mhp_seq[:, t:t+1, :] = last_mhp.unsqueeze(-1)
            pred_h1_seq[:, t:t+1, :] = last_h1.unsqueeze(-1)
            pred_h2_seq[:, t:t+1, :] = last_h2.unsqueeze(-1)
            pred_h4_seq[:, t:t+1, :] = last_h4.unsqueeze(-1)
            ent_seq[:, t:t+1, :] = last_ent.unsqueeze(-1)
            cp_seq[:, t:t+1, :] = last_cp.unsqueeze(-1)

        q_stack = torch.stack(q_events, dim=1) if len(q_events) > 0 else None
        cp_stack = torch.stack(cp_events, dim=1) if len(cp_events) > 0 else None
        aux: Dict[str, torch.Tensor] = {
            "td": td_seq,
            "ebs": ebs_seq,
            "mhp": mhp_seq,
            "pred_nll_h1": pred_h1_seq,
            "pred_nll_h2": pred_h2_seq,
            "pred_nll_h4": pred_h4_seq,
            "q_entropy": ent_seq,
            "cp_prob": cp_seq,
        }

        if compute_loss:
            loss_pred = torch.mean(pred_sum / max(pred_count, 1))
            loss_ebs = torch.mean(ebs_sum / max(ebs_count, 1))
            loss_dyn = torch.mean(dyn_sum / max(dyn_count, 1))
            if q_stack is not None and cp_stack is not None and q_stack.shape[1] >= max(self.cfg.loss_min_events, 2):
                dq = q_stack[:, 1:, :] - q_stack[:, :-1, :]
                hold_w = 1.0 - cp_stack[:, 1:, :]
                loss_stability = torch.mean(hold_w * (dq * dq))

                mean_q = q_stack.mean(dim=(0, 1))
                uniform = torch.full_like(mean_q, 1.0 / float(n_events))
                loss_usage = torch.sum(
                    mean_q * (
                        torch.log(torch.clamp(mean_q, min=self.cfg.eps))
                        - torch.log(uniform)
                    )
                )
                loss_conf = torch.mean(_entropy(q_stack, self.cfg.eps)) / max(math.log(float(n_events)), self.cfg.eps)
                cp_mean = torch.mean(cp_stack)
                loss_cp = (cp_mean - self.cfg.cp_target_rate) * (cp_mean - self.cfg.cp_target_rate)
            else:
                loss_stability = torch.zeros((), device=device, dtype=dtype)
                loss_usage = torch.zeros((), device=device, dtype=dtype)
                loss_conf = torch.zeros((), device=device, dtype=dtype)
                loss_cp = torch.zeros((), device=device, dtype=dtype)

            mu = self.regime_mu.to(dtype=dtype)
            pd = torch.cdist(mu, mu, p=2)
            mask = 1.0 - torch.eye(n_events, device=device, dtype=dtype)
            loss_sep = torch.sum(torch.exp(-pd) * mask) / torch.clamp(mask.sum(), min=1.0)

            td_loss = (
                self.cfg.loss_w_pred * loss_pred
                + self.cfg.loss_w_stability * loss_stability
                + self.cfg.loss_w_ebs * (0.5 * loss_ebs + 0.5 * loss_dyn)
                + self.cfg.loss_w_usage * loss_usage
                + self.cfg.loss_w_conf * loss_conf
                + self.cfg.loss_w_skill * loss_sep
                + self.cfg.loss_w_cp * loss_cp
            )
            aux["td_loss"] = td_loss
            aux["td_loss_pred"] = loss_pred
            aux["td_loss_stability"] = loss_stability
            aux["td_loss_ebs"] = loss_ebs
            aux["td_loss_dyn"] = loss_dyn
            aux["td_loss_usage"] = loss_usage
            aux["td_loss_conf"] = loss_conf
            aux["td_loss_skill"] = loss_sep
            aux["td_loss_cp"] = loss_cp

        return aux
