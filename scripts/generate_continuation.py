import argparse
import json
from pathlib import Path
import sys

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer_internal import PPTransformerLM as PPTransformerLM_Internal, PPConfig as PPConfig_Internal
from src.models.precision_transformer_semantic import PPTransformerLMSemantic, PPSemanticConfig
from src.utils.checkpoints import normalize_state_dict, remap_state_dict_for_model


def _load_dataset_meta(data_type):
    if data_type != "instruct":
        return None
    meta_path = ROOT / "data" / "Instruct" / "dataset_meta.json"
    if not meta_path.exists():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, dict):
            return meta
    except Exception:
        return None
    return None


def _default_instruct_template():
    return {
        "preamble": "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
        "instruction_tag": "### Instruction:",
        "input_tag": "### Input:",
        "response_tag": "### Response:",
    }


def _resolve_instruct_template(meta):
    tpl = _default_instruct_template()
    if not isinstance(meta, dict):
        return tpl
    for key in ("preamble", "instruction_tag", "input_tag", "response_tag"):
        v = meta.get(key)
        if isinstance(v, str) and v.strip():
            tpl[key] = v
    return tpl


def _build_instruct_prompt(user_instruction, user_input, tpl):
    user_instruction = str(user_instruction).strip()
    user_input = str(user_input).strip()
    if user_input:
        return (
            f"{tpl['preamble']}\n\n"
            f"{tpl['instruction_tag']}\n{user_instruction}\n\n"
            f"{tpl['input_tag']}\n{user_input}\n\n"
            f"{tpl['response_tag']}\n"
        )
    return (
        f"{tpl['preamble']}\n\n"
        f"{tpl['instruction_tag']}\n{user_instruction}\n\n"
        f"{tpl['response_tag']}\n"
    )


def _infer_cfg_from_state(state):
    if "tok_emb.weight" in state:
        vocab_size = int(state["tok_emb.weight"].shape[0])
        d_model = int(state["tok_emb.weight"].shape[1])
        max_seq = int(state["pos_emb.weight"].shape[0])
        n_layers = max(int(k.split(".")[1]) for k in state.keys() if k.startswith("blocks.") and ".ln1.weight" in k) + 1
        d_ff = int(state["blocks.0.mlp.fc1.weight"].shape[0])
    elif "transformer.wte.weight" in state:
        vocab_size = int(state["transformer.wte.weight"].shape[0])
        d_model = int(state["transformer.wte.weight"].shape[1])
        max_seq = int(state["transformer.wpe.weight"].shape[0])
        n_layers = max(int(k.split(".")[2]) for k in state.keys() if k.startswith("transformer.h.") and ".ln1.weight" in k) + 1
        d_ff = int(state["transformer.h.0.mlp.c_fc.weight"].shape[0])
    else:
        raise KeyError("Unable to infer model config from checkpoint keys.")

    n_heads = 8
    for cand in (8, 4, 2, 1, 16):
        if d_model % cand == 0:
            n_heads = cand
            break
    return vocab_size, d_model, n_layers, n_heads, d_ff, max_seq


def _normalize_model_name(tokens):
    raw = " ".join(tokens).strip().lower().replace("-", "_")
    compact = raw.replace(" ", "_")
    if compact in {"standard"}:
        return "standard"
    if compact in {"precision"}:
        return "precision"
    if compact in {"semantic", "precision_semantic", "precisionsemantic"}:
        return "precision_semantic"
    raise ValueError(f"Unsupported model name: {raw}")


def _default_checkpoint(model_type, data_type):
    instruct_candidates = {
        "standard": [
            ROOT / "outputs" / "checkpoints" / "instruct" / "standard_best.pt",
            ROOT / "outputs" / "checkpoints" / "instruct_v1" / "standard_best.pt",
        ],
        "precision": [
            ROOT / "outputs" / "checkpoints" / "instruct" / "precision_best.pt",
            ROOT / "outputs" / "checkpoints" / "instruct_v1" / "precision_best.pt",
        ],
        "precision_semantic": [
            ROOT / "outputs" / "checkpoints" / "instruct" / "precision_semantic_best.pt",
            ROOT / "outputs" / "checkpoints" / "instruct_v1" / "precision_semantic_best.pt",
        ],
    }
    candidates = {
        "standard": [
            ROOT / "outputs" / "checkpoints" / "wikitext2_sp_std_full_20260217_fromv1" / "standard_best.pt",
            ROOT / "outputs" / "checkpoints" / "wikitext2_sp_v1" / "standard_best.pt",
            ROOT / "outputs" / "checkpoints" / "standard_best.pt",
        ],
        "precision": [
            ROOT / "outputs" / "checkpoints" / "wikitext2_sp_prec_full_20260217" / "precision_best.pt",
            ROOT / "outputs" / "checkpoints" / "wikitext2_sp_v1" / "precision_best.pt",
            ROOT / "outputs" / "checkpoints" / "precision_best.pt",
        ],
        "precision_semantic": [
            ROOT / "outputs" / "checkpoints" / "wikitext2_sp_sem_mikl_full" / "precision_semantic_best.pt",
            ROOT / "outputs" / "checkpoints" / "precision_semantic_best.pt",
        ],
    }
    merged = list(candidates[model_type])
    if data_type == "instruct":
        merged = instruct_candidates[model_type] + merged
    for p in merged:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No checkpoint found for model='{model_type}' and data_type='{data_type}'. "
        "Pass --checkpoint explicitly."
    )


def _resolve_spm_model(spm_model_arg, data_type):
    if spm_model_arg:
        return Path(spm_model_arg)
    if data_type == "instruct":
        meta = _load_dataset_meta(data_type)
        if meta is not None:
            spm_model = meta.get("spm_model")
            if isinstance(spm_model, str) and spm_model.strip():
                cand = Path(spm_model)
                if not cand.is_absolute():
                    cand = (ROOT / cand).resolve()
                if cand.exists():
                    return cand
        fallback = ROOT / "data" / "Instruct" / "spm_instruct.model"
        if fallback.exists():
            return fallback
        raise FileNotFoundError(
            "No tokenizer model found for data_type='instruct'. "
            "Run scripts/tokenize_instruct.py first or pass --spm_model."
        )
    return ROOT / "data" / "realworld" / "spm_wt2_ptb" / "spm_wt2_ptb.model"


def _sample_next(logits, temperature, top_k, generator):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    z = logits / temperature
    if top_k > 0:
        top_k = min(top_k, z.size(-1))
        v, _ = torch.topk(z, top_k)
        kth = v[..., -1, None]
        z = torch.where(z < kth, torch.full_like(z, float("-inf")), z)
    p = F.softmax(z, dim=-1)
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def _write_stdout(text):
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        # Windows terminals can default to cp1252; avoid hard-failing on Unicode pieces.
        sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))


def _load_model(model_type, ckpt_path, device):
    raw = torch.load(ckpt_path, map_location="cpu")
    state = normalize_state_dict(raw)
    try:
        vocab_size, d_model, n_layers, n_heads, d_ff, max_seq = _infer_cfg_from_state(state)
    except KeyError:
        base_state = {k[len("base."):]: v for k, v in state.items() if k.startswith("base.")}
        vocab_size, d_model, n_layers, n_heads, d_ff, max_seq = _infer_cfg_from_state(base_state)

    if model_type == "standard":
        cfg = StandardConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=0.0,
        )
        model = StandardTransformer(cfg)
    elif model_type == "precision":
        cfg = PPConfig_Internal(
            vocab_size=vocab_size,
            max_seq_len=max_seq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=0.0,
        )
        model = PPTransformerLM_Internal(cfg)
    else:
        cfg = PPSemanticConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=0.0,
        )
        # Fast inference path by default.
        cfg.semantic_probe_enable = False
        model = PPTransformerLMSemantic(cfg)

    state = remap_state_dict_for_model(state, model)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, vocab_size, max_seq


def main():
    parser = argparse.ArgumentParser(description="Generate a text continuation with one model.")
    parser.add_argument("--model", nargs="+", required=True, help="standard | precision | precision semantic")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt text (for instruct: user instruction).")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data_type", type=str, default="wikitext_sp", choices=["wikitext_sp", "instruct"], help="Tokenizer/checkpoint family to use.")
    parser.add_argument("--instruct_input", type=str, default="", help="Optional input/context section for instruct template.")
    parser.add_argument("--raw_prompt", action="store_true", help="Use --prompt as-is without applying instruct template.")
    parser.add_argument("--instruction_tag", type=str, default=None, help="Override instruction tag for instruct template.")
    parser.add_argument("--assistant_tag", type=str, default=None, help="Override assistant/response tag for instruct template.")
    parser.add_argument("--input_tag", type=str, default=None, help="Override input tag for instruct template.")
    parser.add_argument("--system_preamble", type=str, default=None, help="Override instruct preamble/system text.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint path")
    parser.add_argument(
        "--spm_model",
        type=str,
        default=None,
        help="Optional explicit SentencePiece model path. If omitted, resolved from --data_type.",
    )
    args = parser.parse_args()

    model_type = _normalize_model_name(args.model)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(model_type, args.data_type)
    spm_model_path = _resolve_spm_model(args.spm_model, args.data_type)
    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))

    model_prompt = args.prompt
    display_prompt = args.prompt
    if args.data_type == "instruct" and not args.raw_prompt:
        meta = _load_dataset_meta(args.data_type)
        tpl = _resolve_instruct_template(meta)
        if isinstance(args.system_preamble, str) and args.system_preamble.strip():
            tpl["preamble"] = args.system_preamble
        if isinstance(args.instruction_tag, str) and args.instruction_tag.strip():
            tpl["instruction_tag"] = args.instruction_tag
        if isinstance(args.input_tag, str) and args.input_tag.strip():
            tpl["input_tag"] = args.input_tag
        if isinstance(args.assistant_tag, str) and args.assistant_tag.strip():
            tpl["response_tag"] = args.assistant_tag
        model_prompt = _build_instruct_prompt(args.prompt, args.instruct_input, tpl)
        if args.instruct_input.strip():
            display_prompt = (
                f"{tpl['instruction_tag']}\n{args.prompt.strip()}\n\n"
                f"{tpl['input_tag']}\n{args.instruct_input.strip()}\n\n"
                f"{tpl['response_tag']}\n"
            )
        else:
            display_prompt = (
                f"{tpl['instruction_tag']}\n{args.prompt.strip()}\n\n"
                f"{tpl['response_tag']}\n"
            )

    prompt_ids = sp.encode(model_prompt, out_type=int)
    if not prompt_ids:
        raise RuntimeError("Prompt encoded to empty sequence.")
    eos_id = int(sp.eos_id())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    model, vocab_size, max_seq = _load_model(model_type, str(ckpt_path), device)

    ids = list(prompt_ids)
    gen_ids = []

    # Print only the prompt, then stream continuation inline.
    _write_stdout(display_prompt)
    sys.stdout.flush()
    prev_cont_text = ""
    first_chunk = True

    for _ in range(args.max_new_tokens):
        ctx = ids[-max_seq:]
        x = torch.tensor(ctx, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            if model_type == "standard":
                logits, _ = model(x)
            else:
                logits, _ = model(x, return_aux=False, return_full_states=False)
        nxt = _sample_next(logits[:, -1, :], args.temperature, args.top_k, generator)
        if nxt < 0 or nxt >= vocab_size:
            nxt = int(np.clip(nxt, 0, vocab_size - 1))
        if eos_id >= 0 and int(nxt) == eos_id:
            break
        ids.append(int(nxt))
        gen_ids.append(int(nxt))

        # Stream decoded continuation incrementally.
        cur_cont_text = sp.decode(gen_ids)
        if cur_cont_text.startswith(prev_cont_text):
            chunk = cur_cont_text[len(prev_cont_text):]
        else:
            # Rare tokenizer boundary fallback.
            chunk = sp.decode([int(nxt)])
        if chunk:
            if first_chunk and not display_prompt.endswith((" ", "\n", "\t")):
                # Keep inline formatting natural when the first decoded chunk has no leading space.
                if not chunk.startswith((" ", ",", ".", ";", ":", "!", "?", ")", "]", "}", "'")):
                    chunk = " " + chunk
            _write_stdout(chunk)
            sys.stdout.flush()
            first_chunk = False
        prev_cont_text = cur_cont_text

    _write_stdout("\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
