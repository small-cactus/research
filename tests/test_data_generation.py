from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.data.generate_data import generate_synthetic_data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GenerateSyntheticDataTests(unittest.TestCase):
    def test_same_seed_produces_identical_normal_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            first = tmp_path / "first.bin"
            second = tmp_path / "second.bin"
            generate_synthetic_data(
                vocab_size=128,
                total_tokens=2048,
                output_file=first,
                complexity="easy",
                shift="normal",
                seed=42,
                chunk_size=256,
            )
            generate_synthetic_data(
                vocab_size=128,
                total_tokens=2048,
                output_file=second,
                complexity="easy",
                shift="normal",
                seed=42,
                chunk_size=256,
            )
            self.assertEqual(_sha256(first), _sha256(second))

    def test_different_seeds_change_shifted_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            first = tmp_path / "seed_a.bin"
            second = tmp_path / "seed_b.bin"
            generate_synthetic_data(
                vocab_size=128,
                total_tokens=2048,
                output_file=first,
                complexity="easy",
                shift="shifted",
                seed=101,
                chunk_size=256,
            )
            generate_synthetic_data(
                vocab_size=128,
                total_tokens=2048,
                output_file=second,
                complexity="easy",
                shift="shifted",
                seed=202,
                chunk_size=256,
            )
            self.assertNotEqual(_sha256(first), _sha256(second))


if __name__ == "__main__":
    unittest.main()
