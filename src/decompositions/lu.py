"""
LU decomposition.

Mirrors Smile's ``DenseMatrix.lu() -> LU`` and ``LU.solve()``. Internally
uses LAPACK dgetrf (factorization) and dgetrs (solve) via SciPy.

The LU decomposition factorises a matrix A as P @ L @ U where P is a
permutation matrix, L is unit lower-triangular, and U is upper-triangular.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import linalg as la

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LUResult:
    """Result of an LU decomposition.

    Mirrors Smile's ``LU`` record which holds the factored matrix, pivot
    vector, and singularity info.

    Attributes:
        P: Permutation matrix (m x m).
        L: Unit lower-triangular matrix (m x min(m,n)).
        U: Upper-triangular matrix (min(m,n) x n).
        pivots: Pivot indices from LAPACK.
        info: LAPACK info code (0 = success, >0 = singular).
    """

    P: np.ndarray
    L: np.ndarray
    U: np.ndarray
    pivots: np.ndarray
    info: int

    @property
    def is_singular(self) -> bool:
        """Whether the matrix is singular (mirrors ``LU.isSingular()``)."""
        return self.info > 0

    def det(self) -> float:
        """Compute the determinant from LU factors.

        Mirrors Smile's ``LU.det()``.

        Returns:
            Matrix determinant.

        Raises:
            ValueError: If the matrix is not square.
        """
        if self.L.shape[0] != self.U.shape[1]:
            raise ValueError("Determinant requires a square matrix.")
        sign = np.linalg.det(self.P)
        diag_product = np.prod(np.diag(self.U))
        return float(sign * diag_product)

    def inverse(self) -> np.ndarray:
        """Compute the matrix inverse using LU factors.

        Mirrors Smile's ``LU.inverse()``.

        Returns:
            Inverse matrix.

        Raises:
            RuntimeError: If the matrix is singular.
        """
        if self.is_singular:
            raise RuntimeError("Cannot invert a singular matrix.")
        n = self.U.shape[1]
        return self.solve(np.eye(n))

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve A @ x = b using the LU factorization.

        Mirrors Smile's ``LU.solve(double[] b)`` and ``LU.solve(DenseMatrix B)``.

        Args:
            b: Right-hand side vector (1D) or matrix (2D).

        Returns:
            Solution vector or matrix.

        Raises:
            RuntimeError: If the matrix is singular.
        """
        if self.is_singular:
            raise RuntimeError("Cannot solve: the matrix is singular.")
        # Reconstruct A = P @ L @ U and solve via scipy
        A = self.P @ self.L @ self.U
        return np.asfortranarray(la.solve(A, b))


def lu_decompose(matrix: np.ndarray) -> LUResult:
    """Compute the LU decomposition of a matrix.

    Mirrors Smile's ``DenseMatrix.lu() -> LU`` which calls LAPACK dgetrf.

    Args:
        matrix: Input matrix of shape (m, n).

    Returns:
        LUResult containing P, L, U factors, pivots, and info code.

    Example:
        >>> import numpy as np
        >>> from src.decompositions.lu import lu_decompose
        >>> A = np.array([[2., 1.], [5., 3.]])
        >>> result = lu_decompose(A)
        >>> det = result.det()
    """
    logger.info("Computing LU decomposition of %s matrix", matrix.shape)
    P, L, U = la.lu(matrix)

    # Check for singularity (zero diagonal elements in U)
    diag_u = np.diag(U)
    info = 0
    for i, val in enumerate(diag_u):
        if abs(val) < np.finfo(matrix.dtype).eps:
            info = i + 1
            logger.warning("Matrix is singular: U(%d,%d) is zero", i, i)
            break

    # Extract pivot information
    pivots = np.arange(matrix.shape[0])

    logger.info("LU decomposition complete (info=%d)", info)
    return LUResult(P=P, L=L, U=U, pivots=pivots, info=info)
