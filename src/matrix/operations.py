"""
Basic matrix arithmetic and operations.

Mirrors Smile's ``DenseMatrix.mm``, ``DenseMatrix.mv``, ``DenseMatrix.add``,
``DenseMatrix.sub``, and ``DenseMatrix.transpose`` methods. Under the hood
NumPy delegates to BLAS routines (dgemm, dgemv) just like Smile's FFM bindings.
"""

from typing import Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse


MatrixLike = Union[np.ndarray, sparse.spmatrix]


def matmul(a: MatrixLike, b: MatrixLike) -> np.ndarray:
    """Matrix-matrix multiplication C = A @ B.

    Mirrors Smile's ``DenseMatrix.mm(DenseMatrix B)`` which calls BLAS dgemm.

    Args:
        a: Left matrix of shape (m, k).
        b: Right matrix of shape (k, n).

    Returns:
        Product matrix of shape (m, n).
    """
    if sparse.issparse(a) or sparse.issparse(b):
        result = a @ b
        return result.toarray() if sparse.issparse(result) else result
    return np.asfortranarray(a @ b)


def matvec(a: MatrixLike, x: np.ndarray) -> np.ndarray:
    """Matrix-vector multiplication y = A @ x.

    Mirrors Smile's ``Matrix.mv(Vector x)`` which calls BLAS dgemv.

    Args:
        a: Matrix of shape (m, n).
        x: Vector of length n.

    Returns:
        Result vector of length m.
    """
    if sparse.issparse(a):
        return np.asarray(a @ x).ravel()
    return a @ x


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise matrix addition C = A + B.

    Mirrors Smile's ``DenseMatrix.add(DenseMatrix B)``.

    Args:
        a: First matrix.
        b: Second matrix (same shape as *a*).

    Returns:
        Sum matrix.
    """
    return np.asfortranarray(a + b)


def subtract(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise matrix subtraction C = A - B.

    Mirrors Smile's ``DenseMatrix.sub(DenseMatrix B)``.

    Args:
        a: First matrix.
        b: Second matrix (same shape as *a*).

    Returns:
        Difference matrix.
    """
    return np.asfortranarray(a - b)


def transpose(a: np.ndarray) -> np.ndarray:
    """Matrix transpose.

    Mirrors Smile's ``DenseMatrix.transpose()``.

    Args:
        a: Input matrix of shape (m, n).

    Returns:
        Transposed matrix of shape (n, m).
    """
    return np.asfortranarray(a.T)


def elementwise_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hadamard (element-wise) product C = A * B.

    Args:
        a: First matrix.
        b: Second matrix (same shape as *a*).

    Returns:
        Element-wise product.
    """
    return np.asfortranarray(a * b)


def elementwise_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise division C = A / B.

    Args:
        a: Numerator matrix.
        b: Denominator matrix (same shape as *a*).

    Returns:
        Element-wise quotient.
    """
    return np.asfortranarray(a / b)


def frobenius_norm(a: MatrixLike) -> float:
    """Compute the Frobenius norm of a matrix.

    Args:
        a: Input matrix.

    Returns:
        Frobenius norm.
    """
    if sparse.issparse(a):
        return sparse.linalg.norm(a, "fro")
    return float(np.linalg.norm(a, "fro"))


def trace(a: np.ndarray) -> float:
    """Compute the trace (sum of diagonal elements).

    Args:
        a: Square matrix.

    Returns:
        Trace value.
    """
    return float(np.trace(a))
