"""
Eigenvalue Decomposition (EVD).

Mirrors Smile's ``DenseMatrix.eigen() -> EVD`` and the EVD record methods
(sort, diag). Internally uses LAPACK dgeev (general) or dsyev (symmetric)
via SciPy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import linalg as la
from scipy.sparse import issparse
from scipy.sparse.linalg import eigsh

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EVDResult:
    """Result of an eigenvalue decomposition.

    Mirrors Smile's ``EVD`` record with fields wr, wi, Vl, Vr.

    Attributes:
        wr: Real parts of eigenvalues.
        wi: Imaginary parts of eigenvalues (``None`` for symmetric matrices).
        Vl: Left eigenvectors (``None`` if not requested).
        Vr: Right eigenvectors (``None`` if not requested).
    """

    wr: np.ndarray
    wi: Optional[np.ndarray]
    Vl: Optional[np.ndarray]
    Vr: Optional[np.ndarray]

    def diag(self) -> np.ndarray:
        """Block diagonal eigenvalue matrix.

        Mirrors Smile's ``EVD.diag()``. For real eigenvalues, this is a
        standard diagonal matrix. For complex eigenvalues, 2x2 blocks appear
        on the diagonal.

        Returns:
            Block diagonal matrix.
        """
        D = np.diag(self.wr.copy())
        if self.wi is not None:
            n = len(self.wr)
            for i in range(n):
                w_imag = self.wi[i]
                if w_imag > 0 and i + 1 < n:
                    D[i, i + 1] = w_imag
                elif w_imag < 0 and i - 1 >= 0:
                    D[i, i - 1] = w_imag
        return D

    def sort(self) -> EVDResult:
        """Sort eigenvalues in descending order by magnitude.

        Mirrors Smile's ``EVD.sort()``.

        Returns:
            New EVDResult with sorted eigenvalues and reordered eigenvectors.
        """
        if self.wi is not None:
            magnitudes = self.wr ** 2 + self.wi ** 2
        else:
            magnitudes = self.wr ** 2

        order = np.argsort(-magnitudes)

        wr_sorted = self.wr[order]
        wi_sorted = self.wi[order] if self.wi is not None else None
        Vl_sorted = self.Vl[:, order] if self.Vl is not None else None
        Vr_sorted = self.Vr[:, order] if self.Vr is not None else None

        return EVDResult(wr=wr_sorted, wi=wi_sorted, Vl=Vl_sorted, Vr=Vr_sorted)


def evd_decompose(
    matrix: np.ndarray,
    left_vectors: bool = False,
    right_vectors: bool = True,
    symmetric: bool = False,
) -> EVDResult:
    """Compute the eigenvalue decomposition.

    Mirrors Smile's ``DenseMatrix.eigen()`` and ``DenseMatrix.eigen(boolean vl, boolean vr)``.
    Uses LAPACK dgeev for general matrices and dsyev for symmetric matrices.

    Args:
        matrix: Square input matrix of shape (n, n).
        left_vectors: Whether to compute left eigenvectors.
        right_vectors: Whether to compute right eigenvectors.
        symmetric: If ``True``, use the symmetric eigensolver (faster, real
            eigenvalues guaranteed).

    Returns:
        EVDResult with eigenvalues and optionally eigenvectors.

    Raises:
        ValueError: If the matrix is not square.

    Example:
        >>> import numpy as np
        >>> from src.decompositions.evd import evd_decompose
        >>> A = np.array([[4., 1.], [2., 3.]])
        >>> result = evd_decompose(A)
        >>> sorted_result = result.sort()
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"EVD requires a square matrix, got shape {matrix.shape}")

    logger.info("Computing eigenvalue decomposition of %s matrix (symmetric=%s)", matrix.shape, symmetric)

    if symmetric:
        eigenvalues, eigenvectors = la.eigh(matrix)
        logger.info("Symmetric EVD complete: %d eigenvalues", len(eigenvalues))
        return EVDResult(
            wr=eigenvalues,
            wi=None,
            Vl=eigenvectors if left_vectors else None,
            Vr=eigenvectors if right_vectors else None,
        )
    else:
        if left_vectors:
            eigenvalues, Vl, Vr = la.eig(matrix, left=True, right=True)
        elif right_vectors:
            eigenvalues, Vr = la.eig(matrix, left=False, right=True)
            Vl = None
        else:
            eigenvalues = la.eigvals(matrix)
            Vl = None
            Vr = None

        wr = eigenvalues.real.astype(matrix.dtype)
        wi = eigenvalues.imag.astype(matrix.dtype)
        # If all imaginary parts are zero, set wi to None
        if np.allclose(wi, 0):
            wi = None

        if Vl is not None:
            Vl = Vl.real.astype(matrix.dtype)
        if Vr is not None:
            Vr = Vr.real.astype(matrix.dtype)

        logger.info("General EVD complete: %d eigenvalues", len(wr))
        return EVDResult(wr=wr, wi=wi, Vl=Vl, Vr=Vr)


def sparse_evd(
    matrix,
    k: int = 6,
    which: str = "LM",
    tol: float = 0.0,
) -> EVDResult:
    """Compute a few eigenvalues/vectors of a large sparse symmetric matrix.

    Mirrors Smile's ``ARPACK.syev(Matrix A, SymmOption which, int nev)``
    which uses ARPACK for iterative eigenvalue computation.

    Args:
        matrix: Sparse or dense symmetric matrix.
        k: Number of eigenvalues to compute.
        which: Which eigenvalues to find:
            - ``'LM'``: Largest magnitude (Smile's ``SymmOption.LM``)
            - ``'SM'``: Smallest magnitude (Smile's ``SymmOption.SM``)
            - ``'LA'``: Largest algebraic (Smile's ``SymmOption.LA``)
            - ``'SA'``: Smallest algebraic (Smile's ``SymmOption.SA``)
            - ``'BE'``: Both ends (Smile's ``SymmOption.BE``)
        tol: Convergence tolerance (0 = machine precision).

    Returns:
        EVDResult with *k* eigenvalues and eigenvectors.
    """
    logger.info("Computing sparse EVD: k=%d, which=%s", k, which)
    eigenvalues, eigenvectors = eigsh(matrix, k=k, which=which, tol=tol)
    logger.info("Sparse EVD complete: %d eigenvalues", len(eigenvalues))
    return EVDResult(wr=eigenvalues, wi=None, Vl=None, Vr=eigenvectors)
