# Smile Matrix Decomposition Pipeline

> Construct matrices, apply decompositions (LU, QR, SVD, EVD, Cholesky), solve linear systems, and extract results — a Python port of Smile's BLAS/LAPACK-backed tensor module.

## Overview

### What is this?

A numerical linear algebra pipeline that walks through the five core steps of matrix decomposition workflows: constructing matrices, performing arithmetic, factoring via standard decompositions, solving linear systems using those factors, and extracting actionable results (eigenvalues, singular values, rank, condition number). It is a Python implementation inspired by the [Smile](https://github.com/haifengl/smile) (Statistical Machine Intelligence and Learning Engine) Java library's `smile.tensor` package.

### Why use this?

Matrix decompositions are the fundamental building blocks behind PCA, least-squares regression, spectral clustering, signal processing, and dozens of other algorithms. Without a structured workflow, practitioners often re-implement these steps ad-hoc, leading to numerical issues, mismatched solvers, and hard-to-debug pipelines. This project provides:

- **Decomposition result objects** that carry metadata (rank, condition number, singularity) alongside the factors
- **Auto-selection logic** that picks the right solver (Cholesky for SPD, QR for overdetermined, LU for general)
- **Clear API mapping** to Smile's Java tensor module, useful for teams porting JVM codebases to Python

### When to use this?

Use this workflow when you need to:

- Solve linear systems (Ax = b) and want to pick the numerically best decomposition
- Perform dimensionality reduction via SVD (e.g., PCA)
- Compute eigenvalues/eigenvectors for spectral analysis
- Benchmark decomposition performance at different matrix sizes
- Understand how Smile's Java decompositions map to NumPy/SciPy

**Example use cases:**
- Solving systems of equations in physics or engineering simulations
- PCA for feature extraction in machine learning preprocessing
- Condition number analysis to diagnose numerical instability
- Benchmarking BLAS/LAPACK performance across matrix sizes

---

## Quick Start

### Prerequisites

- Python 3.10+
- NumPy and SciPy (backed by system BLAS/LAPACK)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haifengl-smile-matrix-decomposition-pipeline.git
cd workflow-haifengl-smile-matrix-decomposition-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with default settings (5x5 matrix, all decompositions)
python scripts/run_pipeline.py

# Run with a larger matrix and specific decompositions
python scripts/run_pipeline.py --size 100 --decomposition svd cholesky

# Use a YAML config file
python scripts/run_pipeline.py --config config/pipeline_config.yaml

# Benchmark decomposition performance
python scripts/benchmark.py --sizes 50 100 500 1000
```

---

## Project Structure

```
workflow-haifengl-smile-matrix-decomposition-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # Default pipeline parameters
├── src/
│   ├── __init__.py
│   ├── matrix/                     # Step 1-2: Construction & operations
│   │   ├── __init__.py
│   │   ├── construction.py         # DenseMatrix.of, zeros, eye, rand, randn
│   │   └── operations.py           # mm, mv, add, sub, transpose
│   ├── decompositions/             # Step 3: Matrix decompositions
│   │   ├── __init__.py
│   │   ├── lu.py                   # LU decomposition (LAPACK dgetrf)
│   │   ├── qr.py                   # QR decomposition (LAPACK dgeqrf)
│   │   ├── svd.py                  # SVD (LAPACK dgesdd)
│   │   ├── evd.py                  # Eigenvalue decomposition (LAPACK dgeev)
│   │   └── cholesky.py             # Cholesky decomposition (LAPACK dpotrf)
│   ├── solvers/                    # Step 4: Linear system solvers
│   │   ├── __init__.py
│   │   ├── direct.py               # solve_lu, solve_qr, solve_cholesky, solve_svd
│   │   └── iterative.py            # BiCGSTAB for sparse systems
│   └── utils/                      # Validation and display helpers
│       ├── __init__.py
│       ├── validation.py           # Matrix property checks
│       └── display.py              # Formatting and summary
├── scripts/
│   ├── run_pipeline.py             # Main entry point: full 5-step workflow
│   ├── solve_system.py             # Solve A@x=b from CSV files
│   └── benchmark.py                # Performance comparison across sizes
├── examples/
│   ├── pca_via_svd.py              # PCA using SVD decomposition
│   └── solve_linear_system.py      # Compare all solvers on one system
└── tests/
    ├── __init__.py
    ├── test_decompositions.py      # 20 tests for all 5 decompositions
    └── test_matrix.py              # 18 tests for construction & operations
```

**Why this structure?** This is a numerical computing pipeline, so the code is organized by the workflow steps: `matrix/` for construction and arithmetic (Steps 1-2), `decompositions/` for factorizations (Step 3), `solvers/` for linear system solving (Step 4), and `utils/` for cross-cutting concerns. The `scripts/` directory provides CLI entry points, while `examples/` demonstrates applied use cases.

---

## Configuration

The pipeline can be configured via CLI flags or a YAML config file.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `matrix_size` | Dimensions of the square matrix (n x n) | `5` |
| `dtype` | Scalar precision: `float64` or `float32` | `float64` |
| `seed` | Random seed for reproducibility | `42` |
| `decompositions` | List of decompositions to run | all five |
| `solver.method` | Solver strategy: `auto`, `lu`, `qr`, `cholesky`, `svd` | `auto` |
| `solver.tol` | Convergence tolerance for iterative solvers | `1e-10` |
| `solver.max_iter` | Max iterations for iterative solvers | `500` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows Smile's five-step matrix decomposition workflow:

**Step 1 — Construct the Matrix:** Build a dense matrix from arrays, or generate special matrices (identity, random, diagonal, symmetric, banded, sparse CSC).

```python
from src.matrix.construction import randn, eye, symmetric

A = randn(100, 100, seed=42)       # Random 100x100 matrix
I = eye(100)                        # Identity matrix
S = symmetric([[4, 1], [1, 3]])     # Symmetric matrix
```

**Step 2 — Perform Matrix Operations:** Matrix multiply, transpose, add, and compute norms using BLAS-backed routines.

```python
from src.matrix.operations import matmul, transpose, frobenius_norm

AtA = matmul(transpose(A), A)       # A^T @ A
norm = frobenius_norm(A)             # Frobenius norm
```

**Step 3 — Apply Decomposition:** Choose the right factorization for your problem.

```python
from src.decompositions import svd_decompose, cholesky_decompose

svd = svd_decompose(A)              # General matrix
chol = cholesky_decompose(AtA)      # Symmetric positive-definite
```

**Step 4 — Solve Linear Systems:** Use decomposition factors to solve Ax = b.

```python
import numpy as np
b = np.ones(100)
x = svd.solve(b)                    # Least-squares solution
x = chol.solve(b)                   # Direct solution (SPD)
```

**Step 5 — Extract Results:** Get eigenvalues, singular values, rank, condition number, pseudo-inverse.

```python
print(svd.rank())                    # Numerical rank
print(svd.condition())               # Condition number
pinv = svd.pinv()                    # Pseudo-inverse
```

### Advanced Options

```bash
# Solve a system from CSV files with auto-selected method
python scripts/solve_system.py -A matrix.csv -b rhs.csv --method auto

# Benchmark with custom sizes and repetitions
python scripts/benchmark.py --sizes 10 100 1000 --repeats 10

# Run specific decomposition
python scripts/run_pipeline.py -n 50 -d svd evd --dtype float32
```

---

## Smile API Mapping

Each module maps directly to Smile's Java API:

| Smile Java API | Python Equivalent |
|---|---|
| `DenseMatrix.of(double[][])` | `construction.from_array(data)` |
| `DenseMatrix.zeros(type, m, n)` | `construction.zeros(m, n)` |
| `DenseMatrix.eye(type, n)` | `construction.eye(n)` |
| `DenseMatrix.rand(type, m, n)` | `construction.rand(m, n)` |
| `DenseMatrix.mm(B)` | `operations.matmul(A, B)` |
| `DenseMatrix.transpose()` | `operations.transpose(A)` |
| `DenseMatrix.lu()` | `lu_decompose(A)` |
| `DenseMatrix.qr()` | `qr_decompose(A)` |
| `DenseMatrix.svd()` | `svd_decompose(A)` |
| `DenseMatrix.eigen()` | `evd_decompose(A)` |
| `DenseMatrix.cholesky()` | `cholesky_decompose(A)` |
| `LU.solve(b)` | `lu_result.solve(b)` |
| `SVD.rank()` | `svd_result.rank()` |
| `SVD.condition()` | `svd_result.condition()` |
| `SVD.pinv()` | `svd_result.pinv()` |
| `ARPACK.syev(A, which, nev)` | `sparse_evd(A, k, which)` |
| `BiconjugateGradient.solve(A, b, x)` | `biconjugate_gradient(A, b)` |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

All 38 tests cover matrix construction, arithmetic operations, and all five decomposition algorithms including edge cases (singular matrices, non-SPD rejection).

### Code Style

The project uses type hints throughout and follows NumPy docstring conventions. Each module includes docstrings that reference the corresponding Smile Java source location.

---

## References

- [Smile (Statistical Machine Intelligence and Learning Engine)](https://github.com/haifengl/smile) — the original Java library
- [Smile Documentation](https://haifengl.github.io/) — official docs
- [LAPACK Users' Guide](https://www.netlib.org/lapack/lug/) — underlying Fortran routines
- [SciPy Linear Algebra](https://docs.scipy.org/doc/scipy/reference/linalg.html) — Python LAPACK bindings

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The original Smile library is licensed under the GNU General Public License v3.
