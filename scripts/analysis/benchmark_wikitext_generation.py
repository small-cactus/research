import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]

import sys
sys.path.insert(0, str(ROOT))

from src.models.standard_transformer import StandardTransformer, StandardConfig
from src.models.precision_transformer_internal import PPTransformerLM as PPTransformerLM_Internal, PPConfig as PPConfig_Internal
from src.models.precision_transformer_semantic import PPTransformerLMSemantic, PPSemanticConfig
from src.utils.checkpoints import normalize_state_dict, remap_state_dict_for_model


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
        raise KeyError("Unable to infer config from state dict keys.")
    n_heads = 8
    for cand in (8, 4, 2, 1, 16):
        if d_model % cand == 0:
            n_heads = cand
            break
    return vocab_size, d_model, n_layers, n_heads, d_ff, max_seq


def _load_model(model_type, ckpt_path, device, disable_sem_probe):
    raw = torch.load(ckpt_path, map_location="cpu")
    state = normalize_state_dict(raw)
    try:
        vocab_size, d_model, n_layers, n_heads, d_ff, max_seq = _infer_cfg_from_state(state)
    except KeyError:
        # semantic wrapper checkpoints may store only base.* keys
        base_state = {k[len("base."):]: v for k, v in state.items() if k.startswith("base.")}
        vocab_size, d_model, n_layers, n_heads, d_ff, max_seq = _infer_cfg_from_state(base_state)
    max_seq = min(max_seq, 512)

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
    elif model_type == "precision_semantic":
        cfg = PPSemanticConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=0.0,
        )
        if disable_sem_probe:
            cfg.semantic_probe_enable = False
        model = PPTransformerLMSemantic(cfg)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    state = remap_state_dict_for_model(state, model)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, vocab_size, max_seq


def _sample_next(logits, temperature, top_k, generator):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    z = logits / temperature
    if top_k and top_k > 0:
        top_k = min(top_k, z.size(-1))
        v, _ = torch.topk(z, top_k)
        kth = v[..., -1, None]
        z = torch.where(z < kth, torch.full_like(z, float("-inf")), z)
    p = F.softmax(z, dim=-1)
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def _distinct_n(tokens, n):
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return float(len(set(grams)) / max(len(grams), 1))


def _rep_4_rate(tokens):
    if len(tokens) < 8:
        return 0.0
    grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
    seen = set()
    rep = 0
    for g in grams:
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return float(rep / max(len(grams), 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spm_model", type=str, default=str(ROOT / "data" / "realworld" / "spm_wt2_ptb" / "spm_wt2_ptb.model"))
    p.add_argument("--prompt", type=str, default="In 2000 ,")
    p.add_argument("--model_specs", type=str, required=True, help="JSON list of {name,model_type,checkpoint}")
    p.add_argument("--model_specs_file", type=str, default=None, help="Path to JSON list of model specs.")
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--disable_sem_probe", action="store_true")
    p.add_argument("--out_json", type=str, default=str(ROOT / "outputs" / "wikitext_generation_benchmark.json"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    prompt_ids = sp.encode(args.prompt, out_type=int)
    if len(prompt_ids) == 0:
        raise RuntimeError("Prompt encoded to empty token sequence.")

    if args.model_specs_file:
        model_specs = json.loads(Path(args.model_specs_file).read_text(encoding="utf-8-sig"))
    else:
        model_specs = json.loads(args.model_specs)
    out = {
        "prompt": args.prompt,
        "prompt_ids": prompt_ids,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "results": [],
    }

    for spec in model_specs:
        name = spec["name"]
        model_type = spec["model_type"]
        ckpt = spec["checkpoint"]
        model, vocab_size, max_seq = _load_model(
            model_type=model_type,
            ckpt_path=ckpt,
            device=device,
            disable_sem_probe=args.disable_sem_probe,
        )

        ids = list(prompt_ids)
        for _ in range(args.max_new_tokens):
            ctx = ids[-max_seq:]
            x = torch.tensor(ctx, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                if model_type == "standard":
                    logits, _ = model(x)
                elif model_type == "precision_semantic":
                    logits, _ = model(x, return_aux=False, return_full_states=False)
                else:
                    logits, _ = model(x, return_aux=False, return_full_states=False)
            nxt = _sample_next(logits[:, -1, :], args.temperature, args.top_k, generator)
            if nxt < 0 or nxt >= vocab_size:
                nxt = int(np.clip(nxt, 0, vocab_size - 1))
            ids.append(int(nxt))

        gen_ids = ids[len(prompt_ids):]
        text = sp.decode(ids)
        unk_rate = float(np.mean(np.array(gen_ids) == 0)) if gen_ids else 0.0
        distinct1 = _distinct_n(gen_ids, 1)
        distinct2 = _distinct_n(gen_ids, 2)
        rep4 = _rep_4_rate(gen_ids)
        out["results"].append(
            {
                "name": name,
                "model_type": model_type,
                "checkpoint": ckpt,
                "unk_rate": unk_rate,
                "distinct1": distinct1,
                "distinct2": distinct2,
                "rep4_rate": rep4,
                "generated_ids": gen_ids,
                "generated_text": text,
            }
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
