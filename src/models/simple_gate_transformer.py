import math
import warnings
warnings.filterwarnings("ignore")
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SimpleGateConfig:
    vocab_size: int
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: SimpleGateConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.d_head = cfg.d_model // cfg.n_heads
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout

        self.c_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.c_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).view(1, 1, cfg.max_seq_len, cfg.max_seq_len)
        self.register_buffer("bias", mask)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)

        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, cfg: SimpleGateConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.c_proj = nn.Linear(cfg.d_ff, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class BlockSimpleGate(nn.Module):
    def __init__(self, cfg: SimpleGateConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.pred_attn = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate_attn = nn.Linear(cfg.d_model, 1)

        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.pred_mlp = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate_mlp = nn.Linear(cfg.d_model, 1)

    def forward(self, x):
        x1 = self.ln1(x)
        u = self.attn(x1)
        u_hat = self.pred_attn(x1)
        g = torch.sigmoid(self.gate_attn(x1))
        u_fused = u_hat + g * (u - u_hat)
        x = x + u_fused

        x2 = self.ln2(x)
        v = self.mlp(x2)
        v_hat = self.pred_mlp(x2)
        g2 = torch.sigmoid(self.gate_mlp(x2))
        v_fused = v_hat + g2 * (v - v_hat)
        x = x + v_fused
        return x


class SimpleGateTransformer(nn.Module):
    def __init__(self, cfg: SimpleGateConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.d_model),
            wpe=nn.Embedding(cfg.max_seq_len, cfg.d_model),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([BlockSimpleGate(cfg) for _ in range(cfg.n_layers)]),
            ln_f=nn.LayerNorm(cfg.d_model),
        ))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.cfg.max_seq_len, f"Cannot forward sequence of length {t}, block size is only {self.cfg.max_seq_len}"

        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        else:
            loss = None
        return logits, loss
