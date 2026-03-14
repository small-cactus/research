from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

ARC2_MIN_GRID = 2
ARC2_MAX_GRID = 5
ARC2_MAX_TASK_TOKENS = 256
ARC2_TRAIN_PAIRS = (2, 3)


def _arc2_special_tokens(vocab_size: int) -> dict[str, int]:
    names = ["TASK_START", "TASK_END", "TRAIN", "TEST", "PAIR", "INPUT", "OUTPUT"]
    if vocab_size - len(names) < 10:
        raise ValueError("vocab_size too small for ARC2 encoding (need at least 17).")
    base = vocab_size - 1
    return {name: base - i for i, name in enumerate(names)}


def _arc2_make_grid(height: int, width: int, background: int = 0) -> np.ndarray:
    return np.full((height, width), background, dtype=np.uint16)


def _arc2_place_rect(grid: np.ndarray, color: int, rng: random.Random, min_size: int = 1, max_size: int = 3) -> tuple[int, int, int, int]:
    height, width = grid.shape
    rect_h = rng.randint(min_size, min(max_size, height))
    rect_w = rng.randint(min_size, min(max_size, width))
    top = rng.randint(0, height - rect_h)
    left = rng.randint(0, width - rect_w)
    grid[top : top + rect_h, left : left + rect_w] = color
    return top, left, rect_h, rect_w


def _arc2_place_cell(grid: np.ndarray, color: int, rng: random.Random) -> None:
    height, width = grid.shape
    y = 0
    x = 0
    for _ in range(20):
        y = rng.randint(0, height - 1)
        x = rng.randint(0, width - 1)
        if grid[y, x] == 0:
            grid[y, x] = color
            return
    grid[y, x] = color


def _arc2_bbox(grid: np.ndarray, background: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(grid != background)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max() + 1), int(xs.min()), int(xs.max() + 1)


def _arc2_serialize_grid(grid: np.ndarray) -> list[int]:
    height, width = grid.shape
    return [int(height), int(width)] + grid.flatten().astype(int).tolist()


def _arc2_serialize_task(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    test_pair: tuple[np.ndarray, np.ndarray],
    tokens: dict[str, int],
) -> list[int]:
    seq = [tokens["TASK_START"], tokens["TRAIN"]]
    for inp, out in train_pairs:
        seq.extend([tokens["PAIR"], tokens["INPUT"]])
        seq.extend(_arc2_serialize_grid(inp))
        seq.extend([tokens["OUTPUT"]])
        seq.extend(_arc2_serialize_grid(out))
    seq.extend([tokens["TEST"], tokens["PAIR"], tokens["INPUT"]])
    seq.extend(_arc2_serialize_grid(test_pair[0]))
    seq.extend([tokens["OUTPUT"]])
    seq.extend(_arc2_serialize_grid(test_pair[1]))
    seq.append(tokens["TASK_END"])
    return seq


def _arc2_rule_recolor(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    color_from = rng.choice(object_colors)
    other_colors = [color for color in object_colors if color != color_from]
    color_to = rng.choice(other_colors)

    def make_input() -> np.ndarray:
        height = rng.randint(min_size, max_size)
        width = rng.randint(min_size, max_size)
        grid = _arc2_make_grid(height, width)
        _arc2_place_rect(grid, color_from, rng, min_size=1, max_size=3)
        for _ in range(rng.randint(0, 2)):
            _arc2_place_rect(grid, rng.choice(other_colors), rng, min_size=1, max_size=3)
        return grid

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        out = grid.copy()
        out[grid == color_from] = color_to
        return out

    return make_input, apply_rule


def _arc2_rule_flip(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    axis = rng.choice(["h", "v", "rot90"])

    def make_input() -> np.ndarray:
        height = rng.randint(min_size, max_size)
        width = rng.randint(min_size, max_size)
        grid = _arc2_make_grid(height, width)
        for _ in range(rng.randint(1, 3)):
            _arc2_place_rect(grid, rng.choice(object_colors), rng, min_size=1, max_size=3)
        return grid

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        if axis == "h":
            return np.flip(grid, axis=0)
        if axis == "v":
            return np.flip(grid, axis=1)
        return np.rot90(grid, k=1)

    return make_input, apply_rule


def _arc2_rule_translate(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    color = rng.choice(object_colors)
    dx = rng.choice([-2, -1, 1, 2])
    dy = rng.choice([-2, -1, 1, 2])

    def make_input() -> np.ndarray:
        for _ in range(50):
            height = rng.randint(min_size, max_size)
            width = rng.randint(min_size, max_size)
            rect_h = rng.randint(1, min(3, height))
            rect_w = rng.randint(1, min(3, width))
            min_top = max(0, -dy)
            max_top = min(height - rect_h, height - rect_h - dy)
            min_left = max(0, -dx)
            max_left = min(width - rect_w, width - rect_w - dx)
            if min_top <= max_top and min_left <= max_left:
                grid = _arc2_make_grid(height, width)
                top = rng.randint(min_top, max_top)
                left = rng.randint(min_left, max_left)
                grid[top : top + rect_h, left : left + rect_w] = color
                return grid
        fallback = _arc2_make_grid(min_size, min_size)
        fallback[0:1, 0:1] = color
        return fallback

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        ys, xs = np.where(grid == color)
        if len(ys) == 0:
            return grid.copy()
        y0, y1 = int(ys.min()), int(ys.max() + 1)
        x0, x1 = int(xs.min()), int(xs.max() + 1)
        out = _arc2_make_grid(*grid.shape)
        out[y0 + dy : y1 + dy, x0 + dx : x1 + dx] = color
        return out

    return make_input, apply_rule


def _arc2_rule_crop(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    def make_input() -> np.ndarray:
        height = rng.randint(min_size, max_size)
        width = rng.randint(min_size, max_size)
        grid = _arc2_make_grid(height, width)
        rect_h = rng.randint(1, min(3, height))
        rect_w = rng.randint(1, min(3, width))
        top = rng.randint(1 if height - rect_h >= 2 else 0, height - rect_h)
        left = rng.randint(1 if width - rect_w >= 2 else 0, width - rect_w)
        grid[top : top + rect_h, left : left + rect_w] = rng.choice(object_colors)
        if rng.random() < 0.5:
            _arc2_place_rect(grid, rng.choice(object_colors), rng, min_size=1, max_size=2)
        return grid

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        bbox = _arc2_bbox(grid)
        if bbox is None:
            return grid.copy()
        y0, y1, x0, x1 = bbox
        return grid[y0:y1, x0:x1].copy()

    return make_input, apply_rule


def _arc2_rule_count_line(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    color = rng.choice(object_colors)
    count = rng.randint(1, min(max_size, 5))
    orientation = rng.choice(["h", "v"])

    def make_input() -> np.ndarray:
        height = rng.randint(min_size, max_size)
        width = rng.randint(min_size, max_size)
        grid = _arc2_make_grid(height, width)
        for _ in range(count):
            _arc2_place_cell(grid, color, rng)
        return grid

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        total = int(np.sum(grid == color))
        total = max(total, 1)
        if orientation == "h":
            out = _arc2_make_grid(1, total)
            out[0, :total] = color
            return out
        out = _arc2_make_grid(total, 1)
        out[:total, 0] = color
        return out

    return make_input, apply_rule


def _arc2_rule_compose(object_colors: list[int], min_size: int, max_size: int, rng: random.Random):
    flip_axis = rng.choice(["h", "v"])
    color_from = rng.choice(object_colors)
    other_colors = [color for color in object_colors if color != color_from]
    color_to = rng.choice(other_colors)

    def make_input() -> np.ndarray:
        height = rng.randint(min_size, max_size)
        width = rng.randint(min_size, max_size)
        grid = _arc2_make_grid(height, width)
        _arc2_place_rect(grid, color_from, rng, min_size=1, max_size=3)
        for _ in range(rng.randint(0, 2)):
            _arc2_place_rect(grid, rng.choice(other_colors), rng, min_size=1, max_size=3)
        return grid

    def apply_rule(grid: np.ndarray) -> np.ndarray:
        out = np.flip(grid, axis=0 if flip_axis == "h" else 1)
        out[out == color_from] = color_to
        return out

    return make_input, apply_rule


def _arc2_task_generator(
    vocab_size: int,
    rng: random.Random | None = None,
    max_task_tokens: int = ARC2_MAX_TASK_TOKENS,
    return_name: bool = False,
):
    rng = rng or random
    tokens = _arc2_special_tokens(vocab_size)
    object_colors = list(range(1, 10))
    rule_factories = [
        ("recolor", _arc2_rule_recolor),
        ("flip", _arc2_rule_flip),
        ("translate", _arc2_rule_translate),
        ("crop", _arc2_rule_crop),
        ("count_line", _arc2_rule_count_line),
        ("compose", _arc2_rule_compose),
    ]
    while True:
        rule_name, rule_factory = rng.choice(rule_factories)
        make_input, apply_rule = rule_factory(object_colors, ARC2_MIN_GRID, ARC2_MAX_GRID, rng)
        train_pairs = []
        for _ in range(rng.choice(ARC2_TRAIN_PAIRS)):
            inp = make_input()
            train_pairs.append((inp, apply_rule(inp)))
        test_input = make_input()
        task_tokens = _arc2_serialize_task(train_pairs, (test_input, apply_rule(test_input)), tokens)
        if len(task_tokens) <= max_task_tokens:
            if return_name:
                yield task_tokens, rule_name
            else:
                yield task_tokens


def _recursive_sequence_generator(vocab_size: int, rng: random.Random, context_window: int = 128):
    n_pairs = vocab_size // 2
    while True:
        seq: list[int] = []
        stack: list[tuple[int, int]] = []
        valid = True
        while True:
            current_len = len(seq)
            if stack and current_len - stack[0][1] > context_window:
                valid = False
                break
            action = "open" if not stack or rng.random() < 0.45 else "close"
            if action == "open":
                pair_id = rng.randint(0, n_pairs - 1)
                seq.append(pair_id)
                stack.append((pair_id, current_len))
                continue
            pair_id, open_idx = stack.pop()
            if current_len - open_idx > context_window:
                valid = False
                break
            seq.append(pair_id + n_pairs)
            if not stack:
                break
        if valid:
            yield seq


def _probability_profile(complexity: str, shift: str) -> tuple[float, float]:
    if shift == "noise":
        return 1.0, 0.0
    if shift == "associative":
        return 0.5, 0.0
    if complexity == "easy":
        return 0.1, 0.8
    if complexity == "medium":
        return 0.4, 0.3
    return 0.7, 0.1


def generate_synthetic_data(
    vocab_size: int = 32000,
    total_tokens: int = 10_000_000,
    output_file: str | Path = "data.bin",
    complexity: str = "medium",
    shift: str = "normal",
    seed: int = 1337,
    chunk_size: int = 1_000_000,
) -> Path:
    if vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("vocab_size exceeds uint16 capacity.")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    data = np.memmap(output_path, dtype=np.uint16, mode="w+", shape=(total_tokens,))
    recursive_gen = _recursive_sequence_generator(vocab_size, py_rng)
    recursive_buffer: list[int] = []
    arc2_gen = _arc2_task_generator(vocab_size, py_rng)
    arc2_buffer: list[int] = []
    kv_memory: list[tuple[int, int]] = []

    current_idx = 0
    progress = tqdm(total=total_tokens, desc=f"{shift}:{output_path.name}", unit="tok")

    while current_idx < total_tokens:
        size = min(chunk_size, total_tokens - current_idx)
        chunk = np.zeros(size, dtype=np.uint16)

        if shift == "recursive":
            idx = 0
            while idx < size:
                if not recursive_buffer:
                    recursive_buffer = list(next(recursive_gen))
                take = min(len(recursive_buffer), size - idx)
                chunk[idx : idx + take] = recursive_buffer[:take]
                recursive_buffer = recursive_buffer[take:]
                idx += take
        elif shift == "arc2":
            idx = 0
            while idx < size:
                if not arc2_buffer:
                    arc2_buffer = list(next(arc2_gen))
                take = min(len(arc2_buffer), size - idx)
                chunk[idx : idx + take] = arc2_buffer[:take]
                arc2_buffer = arc2_buffer[take:]
                idx += take
        else:
            idx = 0
            prob_random, prob_repeat = _probability_profile(complexity, shift)
            while idx < size:
                mode = py_rng.random()
                remain = size - idx
                if mode < prob_random:
                    length = min(py_rng.randint(10, 100), remain)
                    chunk[idx : idx + length] = np_rng.integers(0, vocab_size, size=length, dtype=np.uint16)
                    idx += length
                    continue

                if mode < prob_random + prob_repeat:
                    if shift == "shifted":
                        if complexity == "easy":
                            seq_len = py_rng.randint(15, 40)
                            repeats = py_rng.randint(5, 20)
                        else:
                            seq_len = py_rng.randint(20, 50)
                            repeats = py_rng.randint(2, 5)
                    else:
                        if complexity == "easy":
                            seq_len = py_rng.randint(3, 10)
                            repeats = py_rng.randint(10, 50)
                        else:
                            seq_len = py_rng.randint(5, 20)
                            repeats = py_rng.randint(2, 5)
                    seq = np_rng.integers(0, vocab_size, size=seq_len, dtype=np.uint16)
                    total_len = min(seq_len * repeats, remain)
                    chunk[idx : idx + total_len] = np.tile(seq, repeats + 1)[:total_len]
                    idx += total_len
                    continue

                if shift == "associative":
                    if remain < 2:
                        chunk[idx : idx + remain] = np_rng.integers(0, vocab_size, size=remain, dtype=np.uint16)
                        idx += remain
                        continue
                    if mode < prob_random or not kv_memory:
                        key = py_rng.randint(0, vocab_size - 1)
                        value = py_rng.randint(0, vocab_size - 1)
                        kv_memory.append((key, value))
                        if len(kv_memory) > 20:
                            kv_memory.pop(0)
                    else:
                        key, value = py_rng.choice(kv_memory)
                    chunk[idx] = key
                    chunk[idx + 1] = value
                    idx += 2
                    continue

                start_value = py_rng.randint(0, vocab_size - 1)
                length = min(py_rng.randint(10, 50), remain)
                step = py_rng.randint(1, 5)
                values = (start_value + np.arange(length) * step) % vocab_size
                chunk[idx : idx + length] = values.astype(np.uint16)
                idx += length

        data[current_idx : current_idx + size] = chunk
        current_idx += size
        progress.update(size)

    data.flush()
    progress.close()
    return output_path


def _write_dataset_meta(
    out_dir: Path,
    *,
    seed: int,
    vocab_size: int,
    complexity: str,
    shift: str,
    train_tokens: int | None,
    val_tokens: int,
) -> None:
    meta = {
        "dataset": "synthetic",
        "seed": seed,
        "vocab_size": vocab_size,
        "complexity": complexity,
        "shift": shift,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tokens", type=int, default=50_000_000, help="Number of training tokens.")
    parser.add_argument("--val_tokens", type=int, default=5_000_000, help="Number of validation or test tokens.")
    parser.add_argument("--vocab_size", type=int, default=4096, help="Vocabulary size.")
    parser.add_argument("--out_dir", type=str, default="data", help="Output directory.")
    parser.add_argument("--complexity", type=str, default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument(
        "--shift",
        type=str,
        default="normal",
        choices=["normal", "shifted", "noise", "recursive", "associative", "arc2"],
    )
    parser.add_argument("--seed", type=int, default=1337, help="Base RNG seed.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.shift == "normal":
        generate_synthetic_data(
            args.vocab_size,
            args.train_tokens,
            out_dir / "train.bin",
            args.complexity,
            shift="normal",
            seed=args.seed,
        )
        generate_synthetic_data(
            args.vocab_size,
            args.val_tokens,
            out_dir / "val.bin",
            args.complexity,
            shift="normal",
            seed=args.seed + 1,
        )
        _write_dataset_meta(
            out_dir,
            seed=args.seed,
            vocab_size=args.vocab_size,
            complexity=args.complexity,
            shift="normal",
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
        )
        return

    name_map = {
        "shifted": "test_shifted.bin",
        "noise": "test_noise.bin",
        "recursive": "test_recursive.bin",
        "associative": "test_associative.bin",
        "arc2": "test_arc2.bin",
    }
    generate_synthetic_data(
        args.vocab_size,
        args.val_tokens,
        out_dir / name_map[args.shift],
        args.complexity,
        shift=args.shift,
        seed=args.seed,
    )
    _write_dataset_meta(
        out_dir,
        seed=args.seed,
        vocab_size=args.vocab_size,
        complexity=args.complexity,
        shift=args.shift,
        train_tokens=None,
        val_tokens=args.val_tokens,
    )


if __name__ == "__main__":
    main()
