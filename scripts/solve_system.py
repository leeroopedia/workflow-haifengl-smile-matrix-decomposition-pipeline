#!/usr/bin/env python3
"""
Solve a linear system A @ x = b from CSV files.

Reads the coefficient matrix A and right-hand side b from CSV files,
selects the appropriate solver based on matrix properties, and writes
the solution to an output file.

Usage:
    python scripts/solve_system.py --matrix data/A.csv --rhs data/b.csv
    python scripts/solve_system.py --matrix data/A.csv --rhs data/b.csv --method cholesky
    python scripts/solve_system.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.solvers.direct import solve_lu, solve_qr, solve_cholesky, solve_svd
from src.utils.validation import validate_square, validate_positive_definite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SOLVERS = {
    "lu": solve_lu,
    "qr": solve_qr,
    "cholesky": solve_cholesky,
    "svd": solve_svd,
}


def auto_select_solver(A: np.ndarray) -> str:
    """Choose the best solver based on matrix properties."""
    m, n = A.shape
    if m != n:
        return "qr"
    try:
        validate_positive_definite(A)
        return "cholesky"
    except ValueError:
        return "lu"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--matrix", "-A",
        type=str,
        required=True,
        help="Path to CSV file containing coefficient matrix A",
    )
    parser.add_argument(
        "--rhs", "-b",
        type=str,
        required=True,
        help="Path to CSV file containing right-hand side vector b",
    )
    parser.add_argument(
        "--method", "-m",
        choices=["auto", "lu", "qr", "cholesky", "svd"],
        default="auto",
        help="Solver method. 'auto' selects based on matrix properties.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output CSV file for solution. Prints to stdout if omitted.",
    )
    args = parser.parse_args()

    A = np.loadtxt(args.matrix, delimiter=",")
    b = np.loadtxt(args.rhs, delimiter=",")

    if A.ndim == 1:
        A = A.reshape(1, -1)

    logger.info("Matrix A: %s, vector b: %s", A.shape, b.shape)

    if args.method == "auto":
        method = auto_select_solver(A)
        logger.info("Auto-selected solver: %s", method)
    else:
        method = args.method

    solver = SOLVERS[method]
    x = solver(A, b)

    residual = np.linalg.norm(A @ x - b)
    logger.info("Solution residual ||Ax - b||: %.6e", residual)

    if args.output:
        np.savetxt(args.output, x, delimiter=",", fmt="%.12e")
        logger.info("Solution written to %s", args.output)
    else:
        print("Solution x:")
        print(np.array2string(x, precision=8))


if __name__ == "__main__":
    main()
