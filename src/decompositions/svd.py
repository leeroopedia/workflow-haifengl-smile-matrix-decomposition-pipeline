"""
Singular Value Decomposition (SVD).

Mirrors Smile's ``DenseMatrix.svd() -> SVD`` and the associated SVD record
methods (solve, rank, condition, pinv, range, nullspace). Internally uses
LAPACK dgesdd via SciPy.

For an m-by-n matrix A, the SVD is A = U @ diag(s) @ Vt where U is m-by-k,
s is a vector of k singular values, and Vt is k-by-n (k = min(m, n)).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import linalg as la

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SVDResult:
    """Result of a Singular Value Decomposition.

    Mirrors Smile's ``SVD`` record with fields m, n, s, U, Vt.

    Attributes:
        U: Left singular vectors (m x k). ``None`` if not computed.
        s: Singular values in descending order (length k).
        Vt: Right singular vectors transposed (k x n). ``None`` if not computed.
        m: Number of rows of the original matrix.
        n: Number of columns of the original matrix.
    """

    U: Optional[np.ndarray]
    s: np.ndarray
    Vt: Optional[np.ndarray]
    m: int
    n: int

    def diag(self) -> np.ndarray:
        """Diagonal matrix of singular values.

        Mirrors Smile's ``SVD.diag()``.

        Returns:
            Matrix S of shape (m, n) with singular values on the diagonal.
        """
        S = np.zeros((self.m, self.n), dtype=self.s.dtype)
        k = len(self.s)
        for i in range(k):
            S[i, i] = self.s[i]
        return S

    def norm(self) -> float:
        """L2 matrix norm (largest singular value).

        Mirrors Smile's ``SVD.norm()``.
        """
        return float(self.s[0])

    def rank(self, tol: Optional[float] = None) -> int:
        """Effective numerical rank.

        Mirrors Smile's ``SVD.rank()``.

        Args:
            tol: Tolerance below which singular values are considered zero.
                Defaults to the Smile convention:
                ``0.5 * sqrt(m + n + 1) * s[0] * eps``.

        Returns:
            Number of non-negligible singular values.
        """
        if tol is None:
            eps = np.finfo(self.s.dtype).eps
            tol = 0.5 * np.sqrt(self.m + self.n + 1) * self.s[0] * eps
        return int(np.sum(self.s > tol))

    def nullity(self) -> int:
        """Dimension of the null space.

        Mirrors Smile's ``SVD.nullity()``.
        """
        return min(self.m, self.n) - self.rank()

    def condition(self) -> float:
        """L2 condition number (max(s) / min(s)).

        Mirrors Smile's ``SVD.condition()``.

        Returns:
            Condition number, or infinity if the matrix is singular.
        """
        s_max = self.s[0]
        s_min = self.s[-1]
        if s_max <= 0.0 or s_min <= 0.0:
            return float("inf")
        return float(s_max / s_min)

    def pinv(self) -> np.ndarray:
        """Pseudo-inverse via SVD.

        Mirrors Smile's ``SVD.pinv()``.

        Returns:
            Moore-Penrose pseudo-inverse of shape (n, m).

        Raises:
            ValueError: If singular vectors were not computed.
        """
        if self.U is None or self.Vt is None:
            raise ValueError("Singular vectors are required for pseudo-inverse.")
        r = self.rank()
        s_inv = np.zeros_like(self.s)
        s_inv[:r] = 1.0 / self.s[:r]
        return (self.Vt.T * s_inv[np.newaxis, :]) @ self.U.T

    def range_space(self) -> Optional[np.ndarray]:
        """Orthonormal basis for the range (column space).

        Mirrors Smile's ``SVD.range()``.

        Returns:
            Matrix whose columns span the range, or ``None`` for a zero matrix.
        """
        if self.U is None:
            raise ValueError("Left singular vectors are required.")
        r = self.rank()
        if r == 0:
            return None
        return self.U[:, :r].copy()

    def null_space(self) -> Optional[np.ndarray]:
        """Orthonormal basis for the null space.

        Mirrors Smile's ``SVD.nullspace()``.

        Returns:
            Matrix whose columns span the null space, or ``None`` for full rank.
        """
        if self.Vt is None:
            raise ValueError("Right singular vectors are required.")
        nr = self.nullity()
        if nr == 0:
            return None
        return self.Vt[-(nr):, :].T.copy()

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve the least-squares problem min ||b - A @ x|| via SVD.

        Mirrors Smile's ``SVD.solve(double[] b)`` and ``SVD.solve(Vector b)``.

        Args:
            b: Right-hand side vector of length m.

        Returns:
            Least-squares solution vector of length n.

        Raises:
            ValueError: If singular vectors were not computed.
        """
        if self.U is None or self.Vt is None:
            raise ValueError("Singular vectors are required to solve.")
        r = self.rank()
        Ur = self.U[:, :r]
        Vr = self.Vt[:r, :]
        # U_r^T @ b
        utb = Ur.T @ b
        # Scale by 1/s_i
        utb /= self.s[:r]
        # V_r^T @ (scaled result)
        return Vr.T @ utb


def svd_decompose(
    matrix: np.ndarray,
    compute_vectors: bool = True,
    full_matrices: bool = False,
) -> SVDResult:
    """Compute the Singular Value Decomposition.

    Mirrors Smile's ``DenseMatrix.svd()`` and ``DenseMatrix.svd(boolean vectors)``
    which call LAPACK dgesdd.

    Args:
        matrix: Input matrix of shape (m, n).
        compute_vectors: Whether to compute U and Vt. Set to ``False`` for
            singular values only (mirrors ``svd(false)`` in Smile).
        full_matrices: If ``True``, compute full U (m x m) and Vt (n x n).
            If ``False`` (default), compute economy-size decomposition.

    Returns:
        SVDResult with U, s, Vt (U and Vt are ``None`` if not requested).

    Example:
        >>> import numpy as np
        >>> from src.decompositions.svd import svd_decompose
        >>> A = np.array([[1., 2.], [3., 4.], [5., 6.]])
        >>> result = svd_decompose(A)
        >>> print(f"Rank: {result.rank()}, Condition: {result.condition():.2f}")
    """
    m, n = matrix.shape
    logger.info("Computing SVD of %s matrix (vectors=%s)", matrix.shape, compute_vectors)

    if compute_vectors:
        U, s, Vt = la.svd(matrix, full_matrices=full_matrices)
        logger.info("SVD complete: %d singular values, rank=%d", len(s), int(np.sum(s > 0)))
        return SVDResult(U=U, s=s, Vt=Vt, m=m, n=n)
    else:
        s = la.svdvals(matrix)
        logger.info("SVD complete: %d singular values (no vectors)", len(s))
        return SVDResult(U=None, s=s, Vt=None, m=m, n=n)
