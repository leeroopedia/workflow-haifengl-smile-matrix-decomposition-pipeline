#!/usr/bin/env python3
"""
Run the full Matrix Decomposition Pipeline.

Demonstrates the end-to-end workflow: construct a matrix, perform operations,
apply decompositions, solve linear systems, and extract results.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --size 100 --decomposition svd
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matrix import construction, operations
from src.decompositions import lu_decompose, qr_decompose, svd_decompose, evd_decompose, cholesky_decompose
from src.solvers.direct import solve_lu, solve_qr, solve_cholesky, solve_svd
from src.utils.display import format_matrix, summary
from src.utils.validation import validate_square, validate_positive_definite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict) -> None:
    """Execute the full matrix decomposition pipeline."""
    n = config.get("matrix_size", 5)
    dtype_str = config.get("dtype", "float64")
    dtype = np.float64 if dtype_str == "float64" else np.float32
    seed = config.get("seed", 42)
    decompositions = config.get("decompositions", ["lu", "qr", "svd", "evd", "cholesky"])

    # ── Step 1: Construct the Matrix ──────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 1: Construct the Matrix")
    logger.info("=" * 60)

    A = construction.randn(n, n, dtype=dtype, seed=seed)
    # Make a symmetric positive-definite matrix for Cholesky
    A_spd = A @ A.T + n * np.eye(n, dtype=dtype)

    logger.info("Generated %d x %d random matrix (dtype=%s)", n, n, dtype_str)
    print("\nMatrix A:")
    print(format_matrix(A))
    print("\nMatrix summary:")
    print(summary(A))

    # ── Step 2: Perform Matrix Operations ─────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("Step 2: Perform Matrix Operations")
    logger.info("=" * 60)

    At = operations.transpose(A)
    AtA = operations.matmul(At, A)
    logger.info("A^T @ A shape: %s", AtA.shape)
    logger.info("Frobenius norm of A: %.6f", operations.frobenius_norm(A))
    logger.info("Trace of A^T @ A: %.6f", operations.trace(AtA))

    # ── Step 3: Apply Matrix Decompositions ───────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("Step 3: Apply Matrix Decompositions")
    logger.info("=" * 60)

    b = np.ones(n, dtype=dtype)

    for decomp_name in decompositions:
        logger.info("")
        logger.info("--- %s Decomposition ---", decomp_name.upper())
        t0 = time.perf_counter()

        if decomp_name == "lu":
            result = lu_decompose(A)
            elapsed = time.perf_counter() - t0
            logger.info("Singular: %s", result.is_singular)
            logger.info("Determinant: %.6e", result.det())

            # Step 4: Solve
            x = result.solve(b)
            residual = np.linalg.norm(A @ x - b)
            logger.info("Solution residual ||Ax - b||: %.6e", residual)

        elif decomp_name == "qr":
            result = qr_decompose(A)
            elapsed = time.perf_counter() - t0
            logger.info("Q shape: %s, R shape: %s", result.Q.shape, result.R.shape)

            x = result.solve(b)
            residual = np.linalg.norm(A @ x - b)
            logger.info("Solution residual ||Ax - b||: %.6e", residual)

        elif decomp_name == "svd":
            result = svd_decompose(A)
            elapsed = time.perf_counter() - t0

            # Step 5: Extract results
            logger.info("Singular values: %s", np.array2string(result.s, precision=4))
            logger.info("Rank: %d", result.rank())
            logger.info("Condition number: %.4e", result.condition())
            logger.info("L2 norm: %.6f", result.norm())

            x = result.solve(b)
            residual = np.linalg.norm(A @ x - b)
            logger.info("Solution residual ||Ax - b||: %.6e", residual)

        elif decomp_name == "evd":
            result = evd_decompose(A)
            elapsed = time.perf_counter() - t0
            sorted_result = result.sort()
            logger.info("Eigenvalues (sorted): %s",
                        np.array2string(sorted_result.wr, precision=4))

        elif decomp_name == "cholesky":
            try:
                validate_positive_definite(A_spd)
                result = cholesky_decompose(A_spd)
                elapsed = time.perf_counter() - t0
                logger.info("Determinant: %.6e", result.det())
                logger.info("Log-determinant: %.6f", result.logdet())

                x = result.solve(b)
                residual = np.linalg.norm(A_spd @ x - b)
                logger.info("Solution residual ||Ax - b||: %.6e", residual)
            except ValueError as e:
                elapsed = time.perf_counter() - t0
                logger.warning("Cholesky skipped: %s", e)

        else:
            logger.warning("Unknown decomposition: %s", decomp_name)
            continue

        logger.info("Elapsed: %.4f seconds", elapsed)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--size", "-n",
        type=int,
        default=5,
        help="Matrix size (n x n). Default: 5",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float64",
        help="Scalar type. Default: float64",
    )
    parser.add_argument(
        "--decomposition", "-d",
        nargs="+",
        choices=["lu", "qr", "svd", "evd", "cholesky"],
        default=["lu", "qr", "svd", "evd", "cholesky"],
        help="Decompositions to run. Default: all",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default: 42",
    )
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = {
            "matrix_size": args.size,
            "dtype": args.dtype,
            "decompositions": args.decomposition,
            "seed": args.seed,
        }

    run_pipeline(config)


if __name__ == "__main__":
    main()
