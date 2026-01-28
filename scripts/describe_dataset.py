import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=os.path.join("configs", "baseline_manifest.json"))
    args = parser.parse_args()
    if not os.path.exists(args.manifest):
        raise SystemExit(f"Manifest not found: {args.manifest}")
    with open(args.manifest, "r", encoding="utf-8-sig") as f:
        manifest = json.load(f)
    for key, entry in manifest.get("datasets", {}).items():
        dataset_arg = entry.get("dataset_arg")
        data_path = entry.get("data_path")
        print(f"{key}: dataset_arg={dataset_arg} data_path={data_path}")


if __name__ == "__main__":
    main()
