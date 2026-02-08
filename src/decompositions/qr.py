"""
QR decomposition.

Mirrors Smile's ``DenseMatrix.qr() -> QR`` and ``QR.solve()``. Internally
uses LAPACK dgeqrf (factorization) and dormqr/dtrtrs (solve) via SciPy.

The QR decomposition factorises a matrix A as Q @ R where Q is orthogonal
and R is upper-triangular.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QRResult:
    """Result of a QR decomposition.

    Mirrors Smile's ``QR`` record which holds the QR matrix and tau vector.

    Attributes:
        Q: Orthogonal matrix (m x m) or economy-size (m x min(m,n)).
        R: Upper-triangular matrix (min(m,n) x n) or (m x n).
    """

    Q: np.ndarray
    R: np.ndarray

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve the least-squares problem min ||b - A @ x|| via QR.

        Mirrors Smile's ``QR.solve(double[] b)`` and ``QR.solve(DenseMatrix B)``.

        Args:
            b: Right-hand side vector (1D) or matrix (2D).

        Returns:
            Least-squares solution.
        """
        # Q^T @ b
        qtb = self.Q.T @ b
        # Solve R @ x = Q^T @ b
        n = self.R.shape[1]
        if b.ndim == 1:
            return la.solve_triangular(self.R[:n, :n], qtb[:n])
        else:
            return la.solve_triangular(self.R[:n, :n], qtb[:n, :])


def qr_decompose(
    matrix: np.ndarray,
    mode: str = "economic",
) -> QRResult:
    """Compute the QR decomposition of a matrix.

    Mirrors Smile's ``DenseMatrix.qr() -> QR`` which calls LAPACK dgeqrf.

    Args:
        matrix: Input matrix of shape (m, n).
        mode: ``'economic'`` for thin QR, ``'full'`` for full QR.

    Returns:
        QRResult containing Q and R factors.

    Example:
        >>> import numpy as np
        >>> from src.decompositions.qr import qr_decompose
        >>> A = np.array([[1., 2.], [3., 4.], [5., 6.]])
        >>> result = qr_decompose(A)
        >>> x = result.solve(np.array([1., 2., 3.]))
    """
    logger.info("Computing QR decomposition of %s matrix (mode=%s)", matrix.shape, mode)

    if mode == "economic":
        Q, R = la.qr(matrix, mode="economic")
    else:
        Q, R = la.qr(matrix)

    logger.info("QR decomposition complete: Q=%s, R=%s", Q.shape, R.shape)
    return QRResult(Q=Q, R=R)
