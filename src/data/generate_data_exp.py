from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def generate_markov_chain(
    vocab_size: int,
    seq_len: int,
    transition_matrix: np.ndarray,
    rng: np.random.Generator,
    start_token: int = 0,
) -> np.ndarray:
    seq = np.zeros(seq_len, dtype=np.int64)
    current_token = start_token
    seq[0] = current_token
    cum_probs = np.cumsum(transition_matrix, axis=1)
    for idx in range(1, seq_len):
        r = rng.random()
        next_token = int(np.searchsorted(cum_probs[current_token], r))
        current_token = min(next_token, vocab_size - 1)
        seq[idx] = current_token
    return seq


def _loss_target_to_k(complexity: float, vocab_size: int) -> int:
    return max(1, int(round(1 + (vocab_size - 1) * complexity)))


def generate_stationary_markov(
    vocab_size: int,
    seq_len: int,
    complexity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if complexity < 0.1:
        matrix = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        for idx in range(vocab_size):
            matrix[idx, (idx + 1) % vocab_size] = 1.0
        return generate_markov_chain(vocab_size, seq_len, matrix, rng)

    matrix = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    k = _loss_target_to_k(complexity, vocab_size)
    for idx in range(vocab_size):
        destinations = rng.choice(vocab_size, k, replace=False)
        probs = rng.random(k)
        probs /= probs.sum()
        matrix[idx, destinations] = probs
    return generate_markov_chain(vocab_size, seq_len, matrix, rng)


def _random_transition_matrix(vocab_size: int, rng: np.random.Generator) -> np.ndarray:
    matrix = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for idx in range(vocab_size):
        destinations = rng.choice(vocab_size, 3, replace=False)
        probs = rng.random(3)
        probs /= probs.sum()
        matrix[idx, destinations] = probs
    return matrix


def generate_changepoint_data(
    vocab_size: int,
    seq_len: int,
    n_changes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    segment_len = seq_len // (n_changes + 1)
    tokens = []
    labels = []
    current_matrix = _random_transition_matrix(vocab_size, rng)
    current_token = 0
    for idx in range(n_changes + 1):
        if idx > 0:
            current_matrix = _random_transition_matrix(vocab_size, rng)
            labels.append(1)
        else:
            labels.append(0)
        segment = generate_markov_chain(vocab_size, segment_len, current_matrix, rng, start_token=current_token)
        tokens.append(segment)
        labels.extend([0] * (len(segment) - 1))
        current_token = int(segment[-1])
    full_tokens = np.concatenate(tokens)
    full_labels = np.array(labels[: len(full_tokens)], dtype=np.uint8)
    return full_tokens, full_labels


def generate_noisy_data(
    base_tokens: np.ndarray,
    vocab_size: int,
    rng: np.random.Generator,
    noise_level: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    noisy_tokens = base_tokens.copy()
    mask = rng.random(len(base_tokens)) < noise_level
    noisy_tokens[mask] = rng.integers(0, vocab_size, size=int(mask.sum()))
    return noisy_tokens, mask


def save_data(tokens: np.ndarray, filename: Path) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(tokens, dtype=np.uint16).tofile(filename)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--seq_len", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)

    tokens, labels = generate_changepoint_data(args.vocab_size, args.seq_len, n_changes=10, rng=rng)
    save_data(tokens, out_dir / "test_changepoint.bin")
    np.save(out_dir / "test_changepoint_labels.npy", labels)

    base_tokens = generate_stationary_markov(args.vocab_size, args.seq_len, complexity=0.3, rng=rng)
    noisy_tokens, mask = generate_noisy_data(base_tokens, args.vocab_size, rng=rng, noise_level=0.2)
    save_data(noisy_tokens, out_dir / "test_noise.bin")
    np.save(out_dir / "test_noise_mask.npy", mask)

    stationary_tokens = generate_stationary_markov(args.vocab_size, args.seq_len, complexity=0.7, rng=rng)
    save_data(stationary_tokens, out_dir / "test_stationary.bin")


if __name__ == "__main__":
    main()
