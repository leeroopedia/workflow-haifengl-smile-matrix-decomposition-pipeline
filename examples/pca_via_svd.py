#!/usr/bin/env python3
"""
Example: Principal Component Analysis via SVD.

Demonstrates how to use the SVD decomposition from this pipeline to perform
PCA on a dataset, extracting principal components, explained variance, and
projecting data into a lower-dimensional space.

This mirrors a common use case from Smile's documentation where SVD results
feed directly into dimensionality reduction algorithms.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matrix.construction import from_array
from src.decompositions.svd import svd_decompose


def main():
    # Generate sample data: 100 points in 5 dimensions
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 5))
    # Add correlation structure
    X[:, 1] = 0.8 * X[:, 0] + 0.2 * X[:, 1]
    X[:, 2] = 0.5 * X[:, 0] + 0.5 * X[:, 2]

    # Center the data
    X_centered = X - X.mean(axis=0)
    A = from_array(X_centered)

    print("Data shape:", A.shape)
    print()

    # Compute SVD
    result = svd_decompose(A, compute_vectors=True)

    # Singular values and explained variance
    singular_values = result.s
    explained_variance = (singular_values ** 2) / (A.shape[0] - 1)
    explained_ratio = explained_variance / explained_variance.sum()

    print("Singular values:", np.array2string(singular_values, precision=4))
    print("Explained variance ratio:", np.array2string(explained_ratio, precision=4))
    print(f"Cumulative variance (first 2 PCs): {explained_ratio[:2].sum():.1%}")
    print()

    # Project to 2D
    n_components = 2
    X_projected = A @ result.Vt[:n_components, :].T

    print(f"Projected data shape: {X_projected.shape}")
    print(f"First 5 projected points:")
    for i in range(5):
        print(f"  [{X_projected[i, 0]:+.4f}, {X_projected[i, 1]:+.4f}]")

    # Reconstruction error
    X_reconstructed = X_projected @ result.Vt[:n_components, :]
    reconstruction_error = np.linalg.norm(X_centered - X_reconstructed, "fro")
    print(f"\nReconstruction error (Frobenius): {reconstruction_error:.4f}")

    # Matrix properties from SVD
    print(f"\nMatrix rank: {result.rank()}")
    print(f"Condition number: {result.condition():.2f}")


if __name__ == "__main__":
    main()
