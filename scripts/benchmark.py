#!/usr/bin/env python3
"""
Benchmark matrix decomposition methods.

Compares LU, QR, SVD, EVD, and Cholesky decomposition performance across
different matrix sizes.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --sizes 50 100 500 1000 --repeats 5
    python scripts/benchmark.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.decompositions import (
    lu_decompose,
    qr_decompose,
    svd_decompose,
    evd_decompose,
    cholesky_decompose,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def benchmark_one(name: str, func, matrix: np.ndarray, repeats: int) -> float:
    """Run a decomposition multiple times and return median elapsed time."""
    times = []
    for _ in range(repeats):
        m = matrix.copy()
        t0 = time.perf_counter()
        func(m)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[10, 50, 100, 300, 500],
        help="Matrix sizes to benchmark. Default: 10 50 100 300 500",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Repetitions per measurement. Default: 3",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    decompositions = {
        "LU": lu_decompose,
        "QR": qr_decompose,
        "SVD": svd_decompose,
        "EVD": evd_decompose,
        "Cholesky": lambda m: cholesky_decompose(m @ m.T + m.shape[0] * np.eye(m.shape[0])),
    }

    header = f"{'Size':>8}" + "".join(f"{name:>14}" for name in decompositions)
    print(header)
    print("-" * len(header))

    for n in args.sizes:
        A = rng.standard_normal((n, n))
        row = f"{n:>8}"
        for name, func in decompositions.items():
            t = benchmark_one(name, func, A, args.repeats)
            row += f"{t:>13.4f}s"
        print(row)

    print("\nAll times are median of {} runs (seconds).".format(args.repeats))


if __name__ == "__main__":
    main()
