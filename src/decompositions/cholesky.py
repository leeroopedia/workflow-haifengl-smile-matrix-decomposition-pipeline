"""
Cholesky decomposition.

Mirrors Smile's ``DenseMatrix.cholesky() -> Cholesky`` and associated
solve/inverse methods. Internally uses LAPACK dpotrf (factorization)
and dpotrs (solve) via SciPy.

Applicable only to symmetric positive-definite matrices. Roughly twice as
fast as LU for solving linear systems with such matrices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CholeskyResult:
    """Result of a Cholesky decomposition.

    Mirrors Smile's ``Cholesky`` record which holds the triangular factor.

    Attributes:
        L: Lower-triangular Cholesky factor such that A = L @ L.T.
    """

    L: np.ndarray

    def det(self) -> float:
        """Compute the determinant from the Cholesky factor.

        Mirrors Smile's ``Cholesky.det()``. Since det(A) = det(L)^2 and
        det(L) = product of diagonal elements.

        Returns:
            Matrix determinant.
        """
        d = np.prod(np.diag(self.L))
        return float(d * d)

    def logdet(self) -> float:
        """Compute the log-determinant.

        Mirrors Smile's ``Cholesky.logdet()``.

        Returns:
            Natural log of the determinant.
        """
        return float(2.0 * np.sum(np.log(np.diag(self.L))))

    def inverse(self) -> np.ndarray:
        """Compute the matrix inverse via Cholesky.

        Mirrors Smile's ``Cholesky.inverse()``.

        Returns:
            Inverse of the original matrix.
        """
        n = self.L.shape[0]
        return self.solve(np.eye(n, dtype=self.L.dtype))

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve A @ x = b using the Cholesky factorization.

        Mirrors Smile's ``Cholesky.solve(double[] b)`` and
        ``Cholesky.solve(DenseMatrix B)``.

        Args:
            b: Right-hand side vector (1D) or matrix (2D).

        Returns:
            Solution vector or matrix.
        """
        return la.cho_solve((self.L, True), b)


def cholesky_decompose(matrix: np.ndarray) -> CholeskyResult:
    """Compute the Cholesky decomposition A = L @ L.T.

    Mirrors Smile's ``DenseMatrix.cholesky() -> Cholesky`` which calls
    LAPACK dpotrf.

    Args:
        matrix: Symmetric positive-definite matrix of shape (n, n).

    Returns:
        CholeskyResult containing the lower-triangular factor L.

    Raises:
        numpy.linalg.LinAlgError: If the matrix is not positive-definite.

    Example:
        >>> import numpy as np
        >>> from src.decompositions.cholesky import cholesky_decompose
        >>> A = np.array([[4., 2.], [2., 3.]])
        >>> result = cholesky_decompose(A)
        >>> x = result.solve(np.array([1., 2.]))
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Cholesky requires a square matrix, got shape {matrix.shape}")

    logger.info("Computing Cholesky decomposition of %s matrix", matrix.shape)
    L = la.cholesky(matrix, lower=True)
    logger.info("Cholesky decomposition complete")
    return CholeskyResult(L=L)
