"""
Display and formatting utilities for matrices and decomposition results.
"""

import numpy as np
from scipy.sparse import issparse


def format_matrix(
    matrix: np.ndarray,
    precision: int = 4,
    max_rows: int = 10,
    max_cols: int = 10,
) -> str:
    """Format a matrix for display with truncation for large matrices.

    Args:
        matrix: Input matrix.
        precision: Number of decimal places.
        max_rows: Max rows to display before truncating.
        max_cols: Max columns to display before truncating.

    Returns:
        Formatted string representation.
    """
    if issparse(matrix):
        matrix = matrix.toarray()

    m, n = matrix.shape
    truncate_rows = m > max_rows
    truncate_cols = n > max_cols

    display_rows = min(m, max_rows)
    display_cols = min(n, max_cols)

    lines = []
    lines.append(f"Matrix ({m} x {n}):")

    for i in range(display_rows):
        row_vals = [f"{matrix[i, j]:.{precision}f}" for j in range(display_cols)]
        if truncate_cols:
            row_vals.append("...")
        lines.append("  [" + ", ".join(row_vals) + "]")

    if truncate_rows:
        lines.append("  ...")

    return "\n".join(lines)


def summary(matrix: np.ndarray) -> str:
    """Generate a statistical summary of a matrix.

    Args:
        matrix: Input matrix (dense).

    Returns:
        Multi-line summary string.
    """
    if issparse(matrix):
        matrix = matrix.toarray()

    lines = [
        f"Shape:      {matrix.shape}",
        f"Dtype:      {matrix.dtype}",
        f"Min:        {matrix.min():.6e}",
        f"Max:        {matrix.max():.6e}",
        f"Mean:       {matrix.mean():.6e}",
        f"Std:        {matrix.std():.6e}",
        f"Frob norm:  {np.linalg.norm(matrix, 'fro'):.6e}",
    ]
    if matrix.shape[0] == matrix.shape[1]:
        is_symm = np.allclose(matrix, matrix.T)
        lines.append(f"Symmetric:  {is_symm}")
        lines.append(f"Trace:      {np.trace(matrix):.6e}")

    return "\n".join(lines)
