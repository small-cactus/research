import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.data import generate_data_exp

if __name__ == "__main__":
    generate_data_exp.main()
