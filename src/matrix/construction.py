"""
Matrix construction utilities.

Mirrors the factory methods from Smile's DenseMatrix class (DenseMatrix.of,
DenseMatrix.zeros, DenseMatrix.eye, DenseMatrix.rand, DenseMatrix.randn) and
provides additional constructors for sparse, symmetric, and banded matrices.

All matrices are returned as NumPy ndarrays (dense) or SciPy sparse matrices,
which are backed by BLAS/LAPACK routines for high-performance computation.
"""

from typing import Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse


def from_array(
    data: ArrayLike,
    dtype: np.dtype = np.float64,
    order: str = "F",
) -> np.ndarray:
    """Construct a dense matrix from a 2D array.

    Mirrors Smile's ``DenseMatrix.of(double[][] A)`` and
    ``DenseMatrix.of(float[][] A)``.

    Args:
        data: 2D array-like of numerical values.
        dtype: Scalar type. Use ``np.float64`` (default) or ``np.float32``.
        order: Memory layout. ``'F'`` (Fortran/column-major) for BLAS
            compatibility, ``'C'`` for row-major.

    Returns:
        Dense matrix as a NumPy ndarray.

    Raises:
        ValueError: If *data* is not 2-dimensional.
    """
    arr = np.array(data, dtype=dtype, order=order)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D")
    return arr


def zeros(m: int, n: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """Create an m-by-n zero matrix.

    Mirrors Smile's ``DenseMatrix.zeros(ScalarType, int, int)``.

    Args:
        m: Number of rows.
        n: Number of columns.
        dtype: Scalar type (float64 or float32).

    Returns:
        Zero matrix of shape (m, n).
    """
    return np.zeros((m, n), dtype=dtype, order="F")


def ones(m: int, n: int, dtype: np.dtype = np.float64) -> np.ndarray:
    """Create an m-by-n matrix of ones.

    Args:
        m: Number of rows.
        n: Number of columns.
        dtype: Scalar type.

    Returns:
        Matrix of ones with shape (m, n).
    """
    return np.ones((m, n), dtype=dtype, order="F")


def eye(n: int, m: Optional[int] = None, dtype: np.dtype = np.float64) -> np.ndarray:
    """Create an identity (or rectangular identity) matrix.

    Mirrors Smile's ``DenseMatrix.eye(ScalarType, int)`` and
    ``DenseMatrix.eye(ScalarType, int, int)``.

    Args:
        n: Number of rows (and columns if *m* is ``None``).
        m: Number of columns. Defaults to *n* (square identity).
        dtype: Scalar type.

    Returns:
        Identity matrix.
    """
    if m is None:
        m = n
    return np.eye(n, m, dtype=dtype, order="F")


def rand(
    m: int,
    n: int,
    dtype: np.dtype = np.float64,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Create a matrix with uniform random entries in [0, 1).

    Mirrors Smile's ``DenseMatrix.rand(ScalarType, int, int)``.

    Args:
        m: Number of rows.
        n: Number of columns.
        dtype: Scalar type.
        seed: Random seed for reproducibility.

    Returns:
        Random matrix with entries drawn from U(0, 1).
    """
    rng = np.random.default_rng(seed)
    return np.asfortranarray(rng.random((m, n)).astype(dtype))


def randn(
    m: int,
    n: int,
    dtype: np.dtype = np.float64,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Create a matrix with standard normal random entries.

    Mirrors Smile's ``DenseMatrix.randn(ScalarType, int, int)``.

    Args:
        m: Number of rows.
        n: Number of columns.
        dtype: Scalar type.
        seed: Random seed for reproducibility.

    Returns:
        Random matrix with entries drawn from N(0, 1).
    """
    rng = np.random.default_rng(seed)
    return np.asfortranarray(rng.standard_normal((m, n)).astype(dtype))


def diag(values: ArrayLike, dtype: np.dtype = np.float64) -> np.ndarray:
    """Create a diagonal matrix from a 1D array of values.

    Args:
        values: Diagonal entries.
        dtype: Scalar type.

    Returns:
        Square diagonal matrix.
    """
    return np.diag(np.asarray(values, dtype=dtype)).copy(order="F")


def sparse_csc(
    data: ArrayLike,
    row_indices: ArrayLike,
    col_pointers: ArrayLike,
    shape: tuple[int, int],
    dtype: np.dtype = np.float64,
) -> sparse.csc_matrix:
    """Construct a sparse matrix in Compressed Sparse Column (CSC) format.

    Mirrors Smile's ``SparseMatrix`` which uses CSC storage.

    Args:
        data: Non-zero values.
        row_indices: Row indices for each non-zero value.
        col_pointers: Column pointer array (length = ncols + 1).
        shape: Matrix shape as (m, n).
        dtype: Scalar type.

    Returns:
        Sparse CSC matrix.
    """
    return sparse.csc_matrix(
        (np.asarray(data, dtype=dtype), np.asarray(row_indices), np.asarray(col_pointers)),
        shape=shape,
    )


def symmetric(data: ArrayLike, dtype: np.dtype = np.float64) -> np.ndarray:
    """Create a symmetric matrix from a square array.

    Takes the lower triangle and mirrors it to the upper triangle, ensuring
    exact symmetry. Mirrors Smile's ``SymmMatrix`` optimized storage.

    Args:
        data: Square array-like. Only the lower triangle is used.
        dtype: Scalar type.

    Returns:
        Symmetric matrix.

    Raises:
        ValueError: If *data* is not square.
    """
    arr = np.array(data, dtype=dtype)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {arr.shape}")
    lower = np.tril(arr)
    return np.asfortranarray(lower + lower.T - np.diag(np.diag(lower)))


def banded(
    ab: ArrayLike,
    m: int,
    kl: int,
    ku: int,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Reconstruct a dense matrix from its banded storage.

    Mirrors Smile's ``BandMatrix`` optimized storage for banded matrices.

    Args:
        ab: Band storage array of shape ``(kl + ku + 1, n)`` in LAPACK
            banded format.
        m: Number of rows of the full matrix.
        kl: Number of sub-diagonals.
        ku: Number of super-diagonals.
        dtype: Scalar type.

    Returns:
        Full dense matrix reconstructed from the band storage.
    """
    ab_arr = np.asarray(ab, dtype=dtype)
    n = ab_arr.shape[1]
    full = np.zeros((m, n), dtype=dtype, order="F")
    for j in range(n):
        for i_band in range(kl + ku + 1):
            i = i_band - ku + j
            if 0 <= i < m:
                full[i, j] = ab_arr[i_band, j]
    return full
