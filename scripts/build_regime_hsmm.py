import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _sample_dwell(rng: np.random.Generator, min_dwell: int, max_dwell: int, geom_p: float) -> int:
    dwell = min_dwell + int(rng.geometric(geom_p)) - 1
    return int(max(min_dwell, min(max_dwell, dwell)))


def _next_state_regime_0(s_tm1: int, s_tm2: int, n_states: int) -> int:
    return int((s_tm1 + (3 * s_tm2) + 1) % n_states)


def _next_state_regime_1(s_tm1: int, s_tm2: int, n_states: int) -> int:
    return int(((5 * s_tm1) + s_tm2 + 7) % n_states)


def _generate_split(
    total_tokens: int,
    n_states: int,
    tokens_per_state: int,
    min_dwell: int,
    max_dwell: int,
    geom_p: float,
    transition_noise: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    states = np.zeros(total_tokens, dtype=np.uint16)
    regimes = np.zeros(total_tokens, dtype=np.uint8)
    boundaries = np.zeros(total_tokens, dtype=np.uint8)

    regime = int(rng.integers(0, 2))
    dwell = _sample_dwell(rng, min_dwell, max_dwell, geom_p)
    in_seg = 0

    states[0] = int(rng.integers(0, n_states))
    states[1] = int(rng.integers(0, n_states))
    regimes[0] = regime
    regimes[1] = regime
    in_seg = 2

    for t in range(2, total_tokens):
        if in_seg >= dwell:
            regime = 1 - regime
            dwell = _sample_dwell(rng, min_dwell, max_dwell, geom_p)
            in_seg = 0
            boundaries[t] = 1

        s_tm1 = int(states[t - 1])
        s_tm2 = int(states[t - 2])
        if regime == 0:
            nxt = _next_state_regime_0(s_tm1, s_tm2, n_states)
        else:
            nxt = _next_state_regime_1(s_tm1, s_tm2, n_states)
        if rng.random() < transition_noise:
            nxt = int(rng.integers(0, n_states))

        states[t] = nxt
        regimes[t] = regime
        in_seg += 1

    vocab_size = n_states * tokens_per_state
    if vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("vocab_size exceeds uint16 range")
    tokens = (states.astype(np.uint32) * tokens_per_state + rng.integers(0, tokens_per_state, size=total_tokens, dtype=np.uint32)).astype(np.uint16)

    return tokens, boundaries, regimes, states


def _write_bin(path: Path, arr: np.ndarray) -> None:
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(arr.shape[0],))
    mm[:] = arr
    mm.flush()


def _write_npy(path: Path, arr: np.ndarray) -> None:
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=arr.dtype, shape=arr.shape)
    mm[:] = arr
    mm.flush()


def _split_summary(name: str, boundaries: np.ndarray, regimes: np.ndarray) -> dict:
    idx = np.flatnonzero(boundaries == 1)
    if idx.size == 0:
        dwell_stats = {"count": 0, "mean": None, "min": None, "max": None}
    else:
        dwell = np.diff(np.concatenate(([0], idx, [len(boundaries)])))
        dwell_stats = {
            "count": int(dwell.shape[0]),
            "mean": float(dwell.mean()),
            "min": int(dwell.min()),
            "max": int(dwell.max()),
        }
    return {
        "split": name,
        "n_tokens": int(boundaries.shape[0]),
        "boundary_count": int(boundaries.sum()),
        "boundary_rate": float(boundaries.mean()),
        "regime0_frac": float((regimes == 0).mean()),
        "regime1_frac": float((regimes == 1).mean()),
        "dwell": dwell_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "synthetic_regime_hsmm_tokens"))
    p.add_argument("--train_tokens", type=int, default=2_000_000)
    p.add_argument("--val_tokens", type=int, default=300_000)
    p.add_argument("--test_tokens", type=int, default=300_000)
    p.add_argument("--n_states", type=int, default=16)
    p.add_argument("--tokens_per_state", type=int, default=16)
    p.add_argument("--min_dwell", type=int, default=64)
    p.add_argument("--max_dwell", type=int, default=512)
    p.add_argument("--geom_p", type=float, default=0.02, help="Geometric parameter for dwell before truncation.")
    p.add_argument("--transition_noise", type=float, default=0.03, help="State transition corruption probability.")
    p.add_argument("--seed", type=int, default=20260207)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = args.n_states * args.tokens_per_state
    if vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("n_states * tokens_per_state must fit uint16")

    specs = [
        ("train", args.train_tokens, args.seed + 11),
        ("val", args.val_tokens, args.seed + 22),
        ("test", args.test_tokens, args.seed + 33),
    ]

    split_summaries = []
    for split, n_tokens, seed in specs:
        tokens, boundaries, regimes, states = _generate_split(
            total_tokens=n_tokens,
            n_states=args.n_states,
            tokens_per_state=args.tokens_per_state,
            min_dwell=args.min_dwell,
            max_dwell=args.max_dwell,
            geom_p=args.geom_p,
            transition_noise=args.transition_noise,
            seed=seed,
        )
        _write_bin(out_dir / f"{split}.bin", tokens)
        _write_npy(out_dir / f"{split}_labels.npy", boundaries.astype(np.uint8))
        _write_npy(out_dir / f"{split}_regimes.npy", regimes.astype(np.uint8))
        _write_npy(out_dir / f"{split}_states.npy", states.astype(np.uint16))
        split_summaries.append(_split_summary(split, boundaries, regimes))

    meta = {
        "dataset": "synthetic_regime_hsmm_tokens",
        "description": "Hidden-regime recurrence stream with variable dwell and no boundary markers. Labels are boundary indicators for eval only.",
        "vocab_size": vocab_size,
        "n_states": args.n_states,
        "tokens_per_state": args.tokens_per_state,
        "regimes": 2,
        "transition_rules": {
            "regime_0": "s_t = (s_{t-1} + 3*s_{t-2} + 1) mod n_states",
            "regime_1": "s_t = (5*s_{t-1} + s_{t-2} + 7) mod n_states",
        },
        "generation": {
            "min_dwell": args.min_dwell,
            "max_dwell": args.max_dwell,
            "geom_p": args.geom_p,
            "transition_noise": args.transition_noise,
            "seed": args.seed,
        },
        "files": {
            "train": str(out_dir / "train.bin"),
            "val": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
            "train_labels": str(out_dir / "train_labels.npy"),
            "val_labels": str(out_dir / "val_labels.npy"),
            "test_labels": str(out_dir / "test_labels.npy"),
            "train_regimes": str(out_dir / "train_regimes.npy"),
            "val_regimes": str(out_dir / "val_regimes.npy"),
            "test_regimes": str(out_dir / "test_regimes.npy"),
        },
        "splits": split_summaries,
    }
    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
