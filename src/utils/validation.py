"""
Matrix validation utilities.

Helper functions for checking matrix properties before applying
decompositions that have structural requirements (square, symmetric,
positive-definite).
"""

import numpy as np


def validate_square(matrix: np.ndarray) -> None:
    """Raise ValueError if the matrix is not square.

    Args:
        matrix: Input matrix.

    Raises:
        ValueError: If not square.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {matrix.shape}")


def validate_symmetric(matrix: np.ndarray, tol: float = 1e-10) -> None:
    """Raise ValueError if the matrix is not symmetric within tolerance.

    Args:
        matrix: Input matrix.
        tol: Tolerance for symmetry check.

    Raises:
        ValueError: If not symmetric.
    """
    validate_square(matrix)
    if not np.allclose(matrix, matrix.T, atol=tol):
        max_diff = np.max(np.abs(matrix - matrix.T))
        raise ValueError(
            f"Matrix is not symmetric (max asymmetry: {max_diff:.2e}, tol: {tol:.2e})"
        )


def validate_positive_definite(matrix: np.ndarray) -> None:
    """Raise ValueError if the matrix is not symmetric positive-definite.

    Uses eigenvalue check: all eigenvalues must be positive.

    Args:
        matrix: Input matrix.

    Raises:
        ValueError: If not positive-definite.
    """
    validate_symmetric(matrix)
    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.any(eigenvalues <= 0):
        min_eig = float(np.min(eigenvalues))
        raise ValueError(
            f"Matrix is not positive-definite (min eigenvalue: {min_eig:.6e})"
        )


def validate_dimensions_match(
    a: np.ndarray, b: np.ndarray, operation: str = "operation"
) -> None:
    """Raise ValueError if matrix dimensions are incompatible.

    Args:
        a: First matrix.
        b: Second matrix.
        operation: Description for the error message.

    Raises:
        ValueError: If shapes are incompatible.
    """
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"Incompatible dimensions for {operation}: "
            f"{a.shape} and {b.shape}"
        )
