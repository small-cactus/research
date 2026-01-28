import argparse
import json
import os
import subprocess
import sys

DEFAULT_MANIFEST = os.path.join("configs", "baseline_manifest.json")
DEFAULT_DATASETS = [
    "maestro_test",
    "wikitext_sp_test",
    "shiftmix_test",
    "opportunity_test",
    "opportunity_shifted_test",
    "synthetic_shifted_test",
]
DEFAULT_BASE_CHECKPOINTS = {
    "maestro_test": {
        "standard": "outputs/checkpoints/maestro_v1",
        "precision": "outputs/checkpoints/maestro_v1",
        "precision_token": "outputs/checkpoints/maestro_token_v1",
    },
    "wikitext_sp_test": {
        "standard": "outputs/checkpoints/wikitext2_sp_v1",
        "precision": "outputs/checkpoints/wikitext2_sp_v1",
        "precision_token": "outputs/checkpoints/wikitext2_sp_token_v1",
    },
    "shiftmix_test": {
        "standard": "outputs/checkpoints/wikitext2_sp_v1",
        "precision": "outputs/checkpoints/wikitext2_sp_v1",
        "precision_token": "outputs/checkpoints/wikitext2_sp_token_v1",
    },
    "opportunity_test": {
        "standard": "outputs/checkpoints/opportunity_v1",
        "precision": "outputs/checkpoints/opportunity_v1",
        "precision_token": "outputs/checkpoints/opportunity_token",
    },
    "opportunity_shifted_test": {
        "standard": "outputs/checkpoints/opportunity_v1",
        "precision": "outputs/checkpoints/opportunity_v1",
        "precision_token": "outputs/checkpoints/opportunity_token",
    },
    "synthetic_shifted_test": {
        "standard": "outputs/checkpoints/seed_1337",
        "precision": "outputs/checkpoints/seed_1337",
        "precision_token": "outputs/checkpoints/precision_token_synth",
    },
}
DEFAULT_HYBRID_DIR_MAP = {
    "maestro_test": "outputs/checkpoints/maestro_hybrid_{variant}",
    "wikitext_sp_test": "outputs/checkpoints/wikitext2_sp_hybrid_{variant}",
    "shiftmix_test": "outputs/checkpoints/wikitext2_sp_hybrid_{variant}",
    "opportunity_test": "outputs/checkpoints/opportunity_hybrid_{variant}",
    "opportunity_shifted_test": "outputs/checkpoints/opportunity_hybrid_{variant}",
    "synthetic_shifted_test": "outputs/checkpoints/synth_hybrid_{variant}",
}


def _load_manifest(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _resolve_from_manifest(manifest):
    datasets = []
    base_ckpts = {}
    hybrid_map = {}
    dataset_args = {}
    if manifest is None:
        return datasets, base_ckpts, hybrid_map, dataset_args
    for key, entry in manifest.get("datasets", {}).items():
        datasets.append(key)
        base_ckpts[key] = entry.get("baselines", {})
        hybrid_map[key] = entry.get("hybrid_dir_template")
        dataset_args[key] = entry.get("dataset_arg", key)
    return datasets, base_ckpts, hybrid_map, dataset_args


def _verify_checkpoint_dir(checkpoint_dir, model_type):
    ckpt_path = os.path.join(checkpoint_dir, f"{model_type}_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")


def run_eval(dataset_arg, model_type, checkpoint_dir, extra_args):
    cmd = [sys.executable, os.path.join("scripts", "evaluate.py"),
           "--dataset", dataset_arg,
           "--model_type", model_type,
           "--checkpoint_dir", checkpoint_dir]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {dataset_arg} {model_type}: {proc.stderr}\n{proc.stdout}")
    stdout = proc.stdout
    if "JSON_START" not in stdout or "JSON_END" not in stdout:
        raise RuntimeError(f"Missing JSON markers for {dataset_arg} {model_type}.")
    json_str = stdout.split("JSON_START", 1)[1].split("JSON_END", 1)[0].strip()
    return json.loads(json_str), stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, help="Hybrid variant suffix (e.g., t1, t2, t5a).")
    parser.add_argument("--out", required=True, help="Output JSON path.")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST, help="Baseline manifest JSON.")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset keys to run.")
    parser.add_argument("--baseline_manifest", type=str, default=None, help="Optional baseline hash manifest to pass into evaluate.")
    parser.add_argument("--strict", action="store_true", help="Fail if any checkpoint is missing.")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    manifest = _load_manifest(args.manifest)
    if manifest is not None:
        datasets, base_ckpts, hybrid_map, dataset_args = _resolve_from_manifest(manifest)
    else:
        datasets = list(DEFAULT_DATASETS)
        base_ckpts = DEFAULT_BASE_CHECKPOINTS
        hybrid_map = DEFAULT_HYBRID_DIR_MAP
        dataset_args = {k: k for k in datasets}

    if args.datasets:
        wanted = [d.strip() for d in args.datasets.split(",") if d.strip()]
        datasets = [d for d in datasets if d in wanted]

    if args.baseline_manifest is None:
        default_hashes = os.path.join("outputs", "baselines", "baseline_hashes.json")
        if os.path.exists(default_hashes):
            args.baseline_manifest = default_hashes
    if args.baseline_manifest:
        extra = list(extra) + ["--baseline_manifest", args.baseline_manifest]

    results = []
    logs = []
    for dataset_key in datasets:
        if dataset_key not in base_ckpts:
            raise KeyError(f"Missing baselines for dataset {dataset_key}")
        dataset_arg = dataset_args.get(dataset_key, dataset_key)
        for model_type in ("standard", "precision", "precision_token", "precision_hybrid"):
            if model_type == "precision_hybrid":
                template = hybrid_map.get(dataset_key)
                if not template:
                    raise KeyError(f"Missing hybrid template for {dataset_key}")
                ckpt_dir = template.format(variant=args.variant)
            else:
                ckpt_dir = base_ckpts[dataset_key].get(model_type)
                if not ckpt_dir:
                    raise KeyError(f"Missing checkpoint dir for {dataset_key}:{model_type}")
            if args.strict:
                _verify_checkpoint_dir(ckpt_dir, model_type)
            res, raw = run_eval(dataset_arg, model_type, ckpt_dir, extra)
            if args.strict and res.get("baseline_hash_match") is False:
                raise RuntimeError(f"Baseline hash mismatch for {dataset_key}:{model_type} ({ckpt_dir})")
            res["dataset_key"] = dataset_key
            res["dataset_arg"] = dataset_arg
            res["model_type"] = model_type
            res["checkpoint_dir"] = ckpt_dir
            results.append(res)
            logs.append({"dataset_key": dataset_key, "dataset_arg": dataset_arg, "model_type": model_type, "stdout": raw})
            print(f"OK {dataset_key} {model_type}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"results": results, "manifest": args.manifest}, f, indent=2)
    log_path = os.path.splitext(args.out)[0] + "_raw.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"logs": logs}, f, indent=2)

    print(f"Wrote {args.out} and {log_path}")


if __name__ == "__main__":
    main()
