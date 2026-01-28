import argparse
import hashlib
import json
import os


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=os.path.join("configs", "baseline_manifest.json"))
    parser.add_argument("--out", type=str, default=os.path.join("outputs", "baselines", "baseline_hashes.json"))
    parser.add_argument("--include_hybrid", action="store_true")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8-sig") as f:
        manifest = json.load(f)

    checkpoints = {}
    for dataset_key, entry in manifest.get("datasets", {}).items():
        baselines = entry.get("baselines", {})
        for model_type, ckpt_dir in baselines.items():
            ckpt_path = os.path.join(ckpt_dir, f"{model_type}_best.pt")
            if not os.path.exists(ckpt_path):
                continue
            checkpoints[ckpt_path] = {
                "sha256": sha256_file(ckpt_path),
                "dataset_key": dataset_key,
                "model_type": model_type,
            }
        if args.include_hybrid:
            template = entry.get("hybrid_dir_template")
            if template:
                ckpt_dir = template.format(variant="v1")
                ckpt_path = os.path.join(ckpt_dir, "precision_hybrid_best.pt")
                if os.path.exists(ckpt_path):
                    checkpoints[ckpt_path] = {
                        "sha256": sha256_file(ckpt_path),
                        "dataset_key": dataset_key,
                        "model_type": "precision_hybrid",
                    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "version": 1,
        "manifest": args.manifest,
        "checkpoints": checkpoints,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out} ({len(checkpoints)} checkpoints)")


if __name__ == "__main__":
    main()
