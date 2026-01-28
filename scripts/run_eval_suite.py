import argparse
import json
import os
import subprocess
import sys

DATASETS = [
    "maestro_test",
    "wikitext_sp_test",
    "shiftmix_test",
    "opportunity_test",
    "opportunity_shifted_test",
    "synthetic_shifted_test",
]

BASE_CHECKPOINTS = {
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

HYBRID_DIR_MAP = {
    "maestro_test": "outputs/checkpoints/maestro_hybrid_{variant}",
    "wikitext_sp_test": "outputs/checkpoints/wikitext2_sp_hybrid_{variant}",
    "shiftmix_test": "outputs/checkpoints/wikitext2_sp_hybrid_{variant}",
    "opportunity_test": "outputs/checkpoints/opportunity_hybrid_{variant}",
    "opportunity_shifted_test": "outputs/checkpoints/opportunity_hybrid_{variant}",
    "synthetic_shifted_test": "outputs/checkpoints/synth_hybrid_{variant}",
}


def run_eval(dataset, model_type, checkpoint_dir, extra_args):
    cmd = [sys.executable, os.path.join("scripts", "evaluate.py"),
           "--dataset", dataset,
           "--model_type", model_type,
           "--checkpoint_dir", checkpoint_dir]
    if model_type == "precision_hybrid" and extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {dataset} {model_type}: {proc.stderr}\n{proc.stdout}")
    stdout = proc.stdout
    if "JSON_START" not in stdout or "JSON_END" not in stdout:
        raise RuntimeError(f"Missing JSON markers for {dataset} {model_type}.")
    json_str = stdout.split("JSON_START", 1)[1].split("JSON_END", 1)[0].strip()
    return json.loads(json_str), stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, help="Hybrid variant suffix (e.g., t1, t2, t5a).")
    parser.add_argument("--out", required=True, help="Output JSON path.")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    results = []
    logs = []
    for dataset in DATASETS:
        for model_type in ("standard", "precision", "precision_token", "precision_hybrid"):
            if model_type == "precision_hybrid":
                ckpt = HYBRID_DIR_MAP[dataset].format(variant=args.variant)
            else:
                ckpt = BASE_CHECKPOINTS[dataset][model_type]
            res, raw = run_eval(dataset, model_type, ckpt, extra)
            res["dataset"] = dataset
            res["model_type"] = model_type
            res["checkpoint_dir"] = ckpt
            if model_type == "precision_hybrid" and extra:
                res["hybrid_args"] = extra
            results.append(res)
            logs.append({"dataset": dataset, "model_type": model_type, "stdout": raw})
            print(f"OK {dataset} {model_type}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
    log_path = os.path.splitext(args.out)[0] + "_raw.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"logs": logs}, f, indent=2)

    print(f"Wrote {args.out} and {log_path}")


if __name__ == "__main__":
    main()
