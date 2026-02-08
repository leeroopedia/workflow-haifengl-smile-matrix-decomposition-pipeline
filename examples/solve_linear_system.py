#!/usr/bin/env python3
"""
Example: Solving Linear Systems with Different Decompositions.

Demonstrates solving A @ x = b using each decomposition method and compares
the residuals and numerical properties. This mirrors the Smile workflow of
constructing a matrix, decomposing it, and solving the resulting system.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matrix.construction import randn, eye
from src.decompositions import lu_decompose, qr_decompose, svd_decompose, cholesky_decompose
from src.solvers.direct import solve_lu, solve_qr, solve_cholesky, solve_svd


def main():
    n = 4
    rng = np.random.default_rng(123)

    # Create a well-conditioned system
    A = rng.standard_normal((n, n))
    # Make symmetric positive-definite for Cholesky
    A_spd = A @ A.T + n * np.eye(n)

    # Known solution
    x_true = np.array([1.0, 2.0, 3.0, 4.0])
    b = A @ x_true
    b_spd = A_spd @ x_true

    print("=" * 60)
    print("Solving A @ x = b with known solution x = [1, 2, 3, 4]")
    print("=" * 60)

    # LU
    print("\n--- LU Decomposition ---")
    lu_result = lu_decompose(A)
    x_lu = lu_result.solve(b)
    print(f"Solution:   {np.array2string(x_lu, precision=8)}")
    print(f"Residual:   {np.linalg.norm(A @ x_lu - b):.2e}")
    print(f"Error:      {np.linalg.norm(x_lu - x_true):.2e}")
    print(f"Determinant: {lu_result.det():.6f}")

    # QR
    print("\n--- QR Decomposition ---")
    qr_result = qr_decompose(A)
    x_qr = qr_result.solve(b)
    print(f"Solution:   {np.array2string(x_qr, precision=8)}")
    print(f"Residual:   {np.linalg.norm(A @ x_qr - b):.2e}")
    print(f"Error:      {np.linalg.norm(x_qr - x_true):.2e}")

    # SVD
    print("\n--- SVD ---")
    svd_result = svd_decompose(A)
    x_svd = svd_result.solve(b)
    print(f"Solution:   {np.array2string(x_svd, precision=8)}")
    print(f"Residual:   {np.linalg.norm(A @ x_svd - b):.2e}")
    print(f"Error:      {np.linalg.norm(x_svd - x_true):.2e}")
    print(f"Rank:       {svd_result.rank()}")
    print(f"Condition:  {svd_result.condition():.2f}")

    # Cholesky (using SPD matrix)
    print("\n--- Cholesky Decomposition (SPD system) ---")
    chol_result = cholesky_decompose(A_spd)
    x_chol = chol_result.solve(b_spd)
    print(f"Solution:   {np.array2string(x_chol, precision=8)}")
    print(f"Residual:   {np.linalg.norm(A_spd @ x_chol - b_spd):.2e}")
    print(f"Error:      {np.linalg.norm(x_chol - x_true):.2e}")
    print(f"Determinant: {chol_result.det():.6f}")
    print(f"Log-det:    {chol_result.logdet():.6f}")

    # Convenience solvers
    print("\n--- Convenience Solver Comparison ---")
    for name, solver, matrix, rhs in [
        ("solve_lu", solve_lu, A, b),
        ("solve_qr", solve_qr, A, b),
        ("solve_svd", solve_svd, A, b),
        ("solve_cholesky", solve_cholesky, A_spd, b_spd),
    ]:
        x = solver(matrix, rhs)
        err = np.linalg.norm(x - x_true)
        print(f"  {name:18s}  error = {err:.2e}")


if __name__ == "__main__":
    main()
