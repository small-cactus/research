import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.precision_transformer_hybrid_gate import PPHybridGateConfig, PPTransformerLMHybridGate


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _json_from_eval_stdout(stdout: str) -> Dict:
    m = list(re.finditer(r"JSON_START\s*(\{.*?\})\s*JSON_END", stdout, flags=re.DOTALL))
    if not m:
        raise RuntimeError("Could not parse JSON payload from evaluate.py output.")
    return json.loads(m[-1].group(1))


def _run_eval(
    model_type: str,
    dataset: str,
    checkpoint_dir: str,
    d_model: int,
    n_layers: int,
    n_heads: int,
    block_size: int,
    log_dir: Path,
    run_tag: str,
    extra_flags: Optional[List[str]] = None,
    trace_max: int = 8192,
) -> Dict:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate.py"),
        "--model_type",
        model_type,
        "--dataset",
        dataset,
        "--checkpoint_dir",
        checkpoint_dir,
        "--d_model",
        str(d_model),
        "--n_layers",
        str(n_layers),
        "--n_heads",
        str(n_heads),
        "--block_size",
        str(block_size),
        "--log_dir",
        str(log_dir),
        "--run_tag",
        run_tag,
        "--log_traces",
        "--log_alignment",
        "--log_energy_hist",
        "--log_mode",
        "--trace_max",
        str(trace_max),
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"evaluate.py failed for {model_type}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = _json_from_eval_stdout(proc.stdout)
    payload["_stderr"] = proc.stderr
    return payload


def _load_diag(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _arr(diag: Dict, key: str) -> np.ndarray:
    trace = diag.get("trace_snippets") or {}
    vals = trace.get(key, [])
    if not vals:
        return np.asarray([], dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def _router_sum_error(diag: Dict) -> float:
    w0 = _arr(diag, "router_w_low")
    w1 = _arr(diag, "router_w_high")
    w2 = _arr(diag, "router_w_tok")
    if w0.size == 0 or w1.size == 0 or w2.size == 0:
        return float("nan")
    s = w0 + w1 + w2
    return float(np.max(np.abs(s - 1.0)))


def _td_step_mod_check(diag: Dict, k_fallback: int = 0) -> Dict[str, float]:
    td = _arr(diag, "TD")
    k = int((diag.get("args") or {}).get("td_k_step") or k_fallback or 0)
    if td.size < 4 or k <= 0:
        return {"k_step": float(k), "num_changes": 0.0, "violations": 0.0, "violation_rate": float("nan")}
    d = np.abs(np.diff(td))
    idx = np.where(d > 1e-10)[0] + 1
    if idx.size == 0:
        return {"k_step": float(k), "num_changes": 0.0, "violations": 0.0, "violation_rate": 0.0}
    violations = np.sum((idx % k) != 0)
    return {
        "k_step": float(k),
        "num_changes": float(idx.size),
        "violations": float(violations),
        "violation_rate": float(violations / max(idx.size, 1)),
    }


def _sample_batch(data_path: str, block_size: int, batch_size: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    data = np.memmap(data_path, dtype=np.uint16, mode="r")
    if len(data) <= block_size + 2:
        raise ValueError(f"Dataset too small for block_size={block_size}: {data_path}")
    span = len(data) - block_size - 1
    starts = np.linspace(0, max(0, span - 1), num=batch_size, dtype=np.int64)
    xs = [torch.from_numpy(np.array(data[s : s + block_size], dtype=np.int64)) for s in starts]
    ys = [torch.from_numpy(np.array(data[s + 1 : s + 1 + block_size], dtype=np.int64)) for s in starts]
    return torch.stack(xs), torch.stack(ys)


def _make_hybrid(
    vocab_size: int,
    block_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    td_enabled: bool,
    td_router_on: bool,
    w_internal: float,
    w_token: float,
    w_high: float,
    one_pass_proxy: bool,
) -> PPTransformerLMHybridGate:
    cfg = PPHybridGateConfig(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        td_enabled=td_enabled,
        td_router_on=td_router_on,
        w_internal=w_internal,
        w_token=w_token,
        w_high=w_high,
        one_pass_token_proxy=one_pass_proxy,
    )
    return PPTransformerLMHybridGate(cfg)


def _grad_summary(model: torch.nn.Module, prefix: str) -> Dict[str, float]:
    vals = []
    for n, p in model.named_parameters():
        if prefix in n and p.grad is not None:
            vals.append(float(p.grad.detach().abs().mean().item()))
    if not vals:
        return {"count": 0.0, "mean_abs_grad": 0.0, "max_abs_grad": 0.0}
    return {"count": float(len(vals)), "mean_abs_grad": float(np.mean(vals)), "max_abs_grad": float(np.max(vals))}


def _connectivity_probes(
    ckpt_path: str,
    data_path: str,
    vocab_size: int,
    block_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    td_router_on: bool,
    w_internal: float,
    w_token: float,
    w_high: float,
    one_pass_proxy: bool,
    td_loss_weight_probe: float,
) -> Dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_cpu, y_cpu = _sample_batch(data_path, block_size=block_size, batch_size=4)
    x = x_cpu.to(device)
    y = y_cpu.to(device)

    model_on = _make_hybrid(
        vocab_size=vocab_size,
        block_size=block_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        td_enabled=True,
        td_router_on=td_router_on,
        w_internal=w_internal,
        w_token=w_token,
        w_high=w_high,
        one_pass_proxy=one_pass_proxy,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    miss_on, unexp_on = model_on.load_state_dict(state, strict=False)

    model_off = _make_hybrid(
        vocab_size=vocab_size,
        block_size=block_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        td_enabled=False,
        td_router_on=False,
        w_internal=w_internal,
        w_token=w_token,
        w_high=0.0,
        one_pass_proxy=False,
    ).to(device)
    miss_off, unexp_off = model_off.load_state_dict(state, strict=False)

    model_on.eval()
    model_off.eval()
    with torch.no_grad():
        logits_on, _ = model_on(x, return_aux=False)
        logits_off, _ = model_off(x, return_aux=False)

        p = torch.softmax(logits_on, dim=-1)
        ent = -(p * torch.log(p + 1e-12)).sum(dim=-1)
        top1 = p.max(dim=-1).values

        uniform_entropy = math.log(vocab_size)
        entropy_mean = float(ent.mean().item())
        top1_mean = float(top1.mean().item())
        uniformity_ratio = float(entropy_mean / uniform_entropy)

        diff = (logits_on - logits_off).abs()
        td_effect_mean_abs = float(diff.mean().item())
        td_effect_max_abs = float(diff.max().item())

    model_on.train()
    for p in model_on.parameters():
        if p.grad is not None:
            p.grad = None
    logits, aux = model_on(x, return_aux=True, return_td_loss=False)
    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    ce.backward()
    ce_router = _grad_summary(model_on, "router")
    ce_td = _grad_summary(model_on, "td_module")

    for p in model_on.parameters():
        if p.grad is not None:
            p.grad = None
    logits, aux = model_on(x, return_aux=True, return_td_loss=True)
    ce2 = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    td_loss = aux.get("td_loss")
    total = ce2 + (td_loss_weight_probe * td_loss if td_loss is not None else 0.0)
    total.backward()
    td_router = _grad_summary(model_on, "router")
    td_td = _grad_summary(model_on, "td_module")

    return {
        "device": device,
        "state_load": {
            "on_missing": miss_on,
            "on_unexpected": unexp_on,
            "off_missing": miss_off,
            "off_unexpected": unexp_off,
        },
        "logit_uniformity_probe": {
            "uniform_entropy_lnV": uniform_entropy,
            "entropy_mean": entropy_mean,
            "uniformity_ratio": uniformity_ratio,
            "top1_mean": top1_mean,
        },
        "td_effect_probe": {
            "mean_abs_logit_delta_on_vs_off": td_effect_mean_abs,
            "max_abs_logit_delta_on_vs_off": td_effect_max_abs,
        },
        "grad_probe": {
            "ce_only": {"router": ce_router, "td_module": ce_td},
            "ce_plus_td": {
                "td_loss_present": bool(td_loss is not None),
                "td_loss_value": float(td_loss.item()) if td_loss is not None else None,
                "router": td_router,
                "td_module": td_td,
            },
        },
    }


def _plot_nll_compare(std_diag: Dict, hyb_diag: Dict, out_path: Path) -> None:
    xs = _arr(std_diag, "nll")
    xh = _arr(hyb_diag, "nll")
    plt.figure(figsize=(11, 4))
    if xs.size > 0:
        plt.plot(xs, label="standard_nll", alpha=0.8)
    if xh.size > 0:
        plt.plot(xh, label="hybrid_nll", alpha=0.8)
    plt.title("NLL Trace (Single Dataset)")
    plt.xlabel("Trace Index")
    plt.ylabel("NLL")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_hybrid_signals(hyb_diag: Dict, out_path: Path) -> None:
    keys = ["nll", "z2_or_entropy", "K", "G", "TD", "EBS", "MHP", "q_entropy"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    for ax, k in zip(axes.flatten(), keys):
        y = _arr(hyb_diag, k)
        if y.size > 0:
            ax.plot(y, linewidth=1.0)
        ax.set_title(k)
    fig.suptitle("Hybrid Signal Traces")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_router(hyb_diag: Dict, out_path: Path) -> None:
    w0 = _arr(hyb_diag, "router_w_low")
    w1 = _arr(hyb_diag, "router_w_high")
    w2 = _arr(hyb_diag, "router_w_tok")
    if w0.size == 0 or w1.size == 0 or w2.size == 0:
        return
    t = np.arange(min(len(w0), len(w1), len(w2)))
    plt.figure(figsize=(11, 4))
    plt.stackplot(t, w0[: len(t)], w1[: len(t)], w2[: len(t)], labels=["low", "high", "tok"], alpha=0.9)
    plt.ylim(0.0, 1.0)
    plt.title("Router Weights Over Time")
    plt.xlabel("Trace Index")
    plt.ylabel("Weight")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_alignment(diag: Dict, out_path: Path) -> None:
    align = diag.get("alignment") or {}
    if not align:
        return
    names = []
    vals = []
    for k, v in align.items():
        names.append(k)
        vals.append(float(v.get("spearman", float("nan"))))
    x = np.arange(len(names))
    plt.figure(figsize=(12, 4))
    plt.bar(x, vals)
    plt.xticks(x, names, rotation=45, ha="right")
    plt.axhline(0.0, color="black", linewidth=1)
    plt.title("Hybrid Signal vs NLL (Spearman)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_hist(diag_std: Dict, diag_hyb: Dict, out_path: Path) -> None:
    hs = (diag_std.get("histograms") or {}).get("nll")
    hh = (diag_hyb.get("histograms") or {}).get("nll")
    if hs is None and hh is None:
        return
    plt.figure(figsize=(11, 4))
    if hs is not None:
        edges = np.asarray(hs["edges"], dtype=np.float64)
        cnt = np.asarray(hs["counts"], dtype=np.float64)
        ctr = 0.5 * (edges[:-1] + edges[1:])
        plt.plot(ctr, cnt, label="standard_nll_hist")
    if hh is not None:
        edges = np.asarray(hh["edges"], dtype=np.float64)
        cnt = np.asarray(hh["counts"], dtype=np.float64)
        ctr = 0.5 * (edges[:-1] + edges[1:])
        plt.plot(ctr, cnt, label="hybrid_nll_hist")
    plt.title("NLL Histogram")
    plt.xlabel("NLL")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _write_markdown(report: Dict, out_path: Path) -> None:
    m = report["metrics"]
    c = report["connectivity"]
    s = []
    s.append("# Hybrid Deep Debug Report")
    s.append("")
    s.append(f"- Timestamp: {report['timestamp']}")
    s.append(f"- Dataset: `{report['dataset']}`")
    s.append(f"- Hybrid checkpoint: `{report['hybrid_checkpoint']}`")
    s.append(f"- Standard checkpoint: `{report['standard_checkpoint']}`")
    s.append("")
    s.append("## Eval comparison")
    s.append("")
    s.append("| Metric | Hybrid | Standard | Delta (H-S) |")
    s.append("|---|---:|---:|---:|")
    s.append(f"| loss | {m['hybrid_loss']:.6f} | {m['standard_loss']:.6f} | {m['hybrid_loss']-m['standard_loss']:+.6f} |")
    s.append(f"| perplexity | {m['hybrid_ppl']:.6f} | {m['standard_ppl']:.6f} | {m['hybrid_ppl']-m['standard_ppl']:+.6f} |")
    s.append("")
    s.append("## Connectivity probes")
    s.append("")
    s.append(f"- TD effect (mean abs logit delta on-vs-off): {c['td_effect_probe']['mean_abs_logit_delta_on_vs_off']:.8f}")
    s.append(f"- TD effect (max abs logit delta on-vs-off): {c['td_effect_probe']['max_abs_logit_delta_on_vs_off']:.8f}")
    s.append(f"- Entropy mean: {c['logit_uniformity_probe']['entropy_mean']:.6f} (uniform ratio={c['logit_uniformity_probe']['uniformity_ratio']:.6f})")
    s.append(f"- Router grad count (CE only): {int(c['grad_probe']['ce_only']['router']['count'])}")
    s.append(f"- TD grad count (CE + TD): {int(c['grad_probe']['ce_plus_td']['td_module']['count'])}")
    s.append("")
    s.append("## Sanity checks")
    s.append("")
    s.append(f"- Router sum max error: {report['sanity']['router_sum_max_error']:.10f}")
    s.append(f"- TD k-step violation rate: {report['sanity']['td_k_step_check']['violation_rate']}")
    s.append("")
    s.append("## Plot files")
    for p in report["plots"]:
        s.append(f"- `{p}`")
    s.append("")
    out_path.write_text("\n".join(s), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wikitext_sp_val")
    parser.add_argument("--hybrid_checkpoint_dir", type=str, required=True)
    parser.add_argument("--standard_checkpoint_dir", type=str, default=str(ROOT / "outputs" / "checkpoints" / "wikitext2_sp_v1"))
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--trace_max", type=int, default=8192)
    parser.add_argument("--run_tag", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "outputs" / "hybrid_td" / "deep_debug"))
    parser.add_argument("--pp_hybrid_w_internal", type=float, default=0.4)
    parser.add_argument("--pp_hybrid_w_token", type=float, default=0.4)
    parser.add_argument("--pp_hybrid_w_high", type=float, default=0.2)
    parser.add_argument("--td_loss_weight_probe", type=float, default=0.1)
    parser.add_argument("--td_k_step", type=int, default=8)
    parser.add_argument("--td_enabled", action="store_true")
    parser.add_argument("--td_router_on", action="store_true")
    parser.add_argument("--pp_hybrid_one_pass_proxy", action="store_true")
    args = parser.parse_args()

    run_tag = args.run_tag or datetime.datetime.utcnow().strftime("hybrid_debug_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / run_tag
    _ensure_dir(out_dir)

    hybrid_flags = []
    if args.td_enabled:
        hybrid_flags.append("--td_enabled")
        hybrid_flags.extend(["--td_k_step", str(args.td_k_step)])
    if args.td_router_on:
        hybrid_flags.append("--td_router_on")
    if args.pp_hybrid_one_pass_proxy:
        hybrid_flags.append("--pp_hybrid_one_pass_proxy")
    hybrid_flags.extend(
        [
            "--pp_hybrid_w_internal",
            str(args.pp_hybrid_w_internal),
            "--pp_hybrid_w_token",
            str(args.pp_hybrid_w_token),
            "--pp_hybrid_w_high",
            str(args.pp_hybrid_w_high),
        ]
    )

    hyb_payload = _run_eval(
        model_type="precision_hybrid",
        dataset=args.dataset,
        checkpoint_dir=args.hybrid_checkpoint_dir,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        block_size=args.block_size,
        log_dir=out_dir,
        run_tag=f"{run_tag}_hybrid",
        extra_flags=hybrid_flags,
        trace_max=args.trace_max,
    )
    std_payload = _run_eval(
        model_type="standard",
        dataset=args.dataset,
        checkpoint_dir=args.standard_checkpoint_dir,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        block_size=args.block_size,
        log_dir=out_dir,
        run_tag=f"{run_tag}_standard",
        extra_flags=None,
        trace_max=args.trace_max,
    )

    hyb_diag = _load_diag(hyb_payload["diagnostics_path"])
    std_diag = _load_diag(std_payload["diagnostics_path"])

    plots = []
    p1 = out_dir / "plot_01_nll_compare.png"
    _plot_nll_compare(std_diag, hyb_diag, p1)
    plots.append(str(p1))
    p2 = out_dir / "plot_02_hybrid_signals.png"
    _plot_hybrid_signals(hyb_diag, p2)
    plots.append(str(p2))
    p3 = out_dir / "plot_03_router_weights.png"
    _plot_router(hyb_diag, p3)
    if p3.exists():
        plots.append(str(p3))
    p4 = out_dir / "plot_04_alignment.png"
    _plot_alignment(hyb_diag, p4)
    if p4.exists():
        plots.append(str(p4))
    p5 = out_dir / "plot_05_nll_hist.png"
    _plot_hist(std_diag, hyb_diag, p5)
    if p5.exists():
        plots.append(str(p5))

    connectivity = _connectivity_probes(
        ckpt_path=str(Path(args.hybrid_checkpoint_dir) / "precision_hybrid_best.pt"),
        data_path=hyb_diag["data_path"],
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        td_router_on=args.td_router_on,
        w_internal=args.pp_hybrid_w_internal,
        w_token=args.pp_hybrid_w_token,
        w_high=args.pp_hybrid_w_high,
        one_pass_proxy=args.pp_hybrid_one_pass_proxy,
        td_loss_weight_probe=args.td_loss_weight_probe,
    )

    sanity = {
        "router_sum_max_error": _router_sum_error(hyb_diag),
        "td_k_step_check": _td_step_mod_check(hyb_diag, k_fallback=args.td_k_step),
    }

    report = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "dataset": args.dataset,
        "hybrid_checkpoint": str(Path(args.hybrid_checkpoint_dir) / "precision_hybrid_best.pt"),
        "standard_checkpoint": str(Path(args.standard_checkpoint_dir) / "standard_best.pt"),
        "metrics": {
            "hybrid_loss": float(hyb_payload["loss"]),
            "hybrid_ppl": float(hyb_payload["perplexity"]),
            "standard_loss": float(std_payload["loss"]),
            "standard_ppl": float(std_payload["perplexity"]),
            "hybrid_td_mean": float(hyb_payload.get("td_mean", float("nan"))),
            "hybrid_router_high_mean": float(hyb_payload.get("router_w_high_mean", float("nan"))),
        },
        "connectivity": connectivity,
        "sanity": sanity,
        "plots": plots,
        "hybrid_diagnostics_path": hyb_payload["diagnostics_path"],
        "standard_diagnostics_path": std_payload["diagnostics_path"],
    }

    json_path = out_dir / "deep_debug_report.json"
    md_path = out_dir / "deep_debug_report.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    _write_markdown(report, md_path)

    print(json.dumps({"report_json": str(json_path), "report_md": str(md_path), "plots": plots}, indent=2))


if __name__ == "__main__":
    main()
