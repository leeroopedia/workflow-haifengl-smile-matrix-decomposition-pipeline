"""
Direct linear system solvers via matrix decompositions.

These functions combine decomposition and solve into single convenience calls,
mirroring the pattern of computing a decomposition in Smile and then calling
its ``solve()`` method.
"""

import logging

import numpy as np

from src.decompositions.lu import lu_decompose
from src.decompositions.qr import qr_decompose
from src.decompositions.cholesky import cholesky_decompose
from src.decompositions.svd import svd_decompose

logger = logging.getLogger(__name__)


def solve_lu(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A @ x = b via LU decomposition.

    Mirrors Smile's ``A.lu().solve(b)`` pipeline.

    Args:
        A: Square coefficient matrix (n x n).
        b: Right-hand side vector or matrix.

    Returns:
        Solution x.
    """
    logger.info("Solving via LU decomposition")
    result = lu_decompose(A)
    return result.solve(b)


def solve_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the least-squares problem min ||b - A @ x|| via QR.

    Mirrors Smile's ``A.qr().solve(b)`` pipeline.

    Args:
        A: Coefficient matrix (m x n), possibly rectangular.
        b: Right-hand side vector or matrix.

    Returns:
        Least-squares solution x.
    """
    logger.info("Solving via QR decomposition")
    result = qr_decompose(A)
    return result.solve(b)


def solve_cholesky(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A @ x = b via Cholesky decomposition.

    Mirrors Smile's ``A.cholesky().solve(b)`` pipeline. Requires A to be
    symmetric positive-definite.

    Args:
        A: Symmetric positive-definite matrix (n x n).
        b: Right-hand side vector or matrix.

    Returns:
        Solution x.
    """
    logger.info("Solving via Cholesky decomposition")
    result = cholesky_decompose(A)
    return result.solve(b)


def solve_svd(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the least-squares problem min ||b - A @ x|| via SVD.

    Mirrors Smile's ``A.svd().solve(b)`` pipeline.

    Args:
        A: Coefficient matrix (m x n).
        b: Right-hand side vector.

    Returns:
        Least-squares solution x.
    """
    logger.info("Solving via SVD")
    result = svd_decompose(A)
    return result.solve(b)
