import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARC2_DIR = os.path.join(ROOT, "scripts", "arc2")
sys.path.insert(0, ROOT)
sys.path.insert(0, ARC2_DIR)

import arc2_precision_analysis as apa

try:
    gen = apa._arc2_benchmark_generator(vocab_size=100, count=1)
    print("Generator found.")
    for i in range(10):
        try:
            tokens, type_name = next(gen)
            print(f"Task {i}: {type_name}")
        except StopIteration:
            break
except AttributeError:
    print("Could not find _arc2_benchmark_generator in module.")
