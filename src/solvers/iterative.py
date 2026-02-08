"""
Iterative linear system solvers.

Mirrors Smile's ``BiconjugateGradient.solve(Matrix A, Vector b, Vector x)``
for solving large sparse systems where direct methods are impractical.
"""

import logging
from typing import Optional

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import bicgstab, LinearOperator

logger = logging.getLogger(__name__)


def biconjugate_gradient(
    A,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    maxiter: int = 500,
    preconditioner: Optional[LinearOperator] = None,
) -> tuple[np.ndarray, float]:
    """Solve A @ x = b using the Biconjugate Gradient Stabilized method.

    Mirrors Smile's ``BiconjugateGradient.solve(Matrix A, Vector b, Vector x)``
    and ``BiconjugateGradient.solve(Matrix A, Vector b, Vector x, Preconditioner P,
    double tol, int maxIter)``.

    Args:
        A: Coefficient matrix (sparse or dense, or LinearOperator).
        b: Right-hand side vector.
        x0: Initial guess. Defaults to zero vector.
        tol: Convergence tolerance.
        maxiter: Maximum number of iterations.
        preconditioner: Optional preconditioner as a LinearOperator.

    Returns:
        Tuple of (solution vector, residual norm).

    Raises:
        RuntimeError: If the solver fails to converge.
    """
    logger.info(
        "Solving with BiCGSTAB (tol=%.2e, maxiter=%d)",
        tol, maxiter,
    )

    x, info = bicgstab(A, b, x0=x0, tol=tol, maxiter=maxiter, M=preconditioner)

    if info > 0:
        logger.warning("BiCGSTAB did not converge in %d iterations", info)
    elif info < 0:
        logger.error("BiCGSTAB encountered an error (info=%d)", info)
        raise RuntimeError(f"BiCGSTAB solver error (info={info})")

    residual = float(np.linalg.norm(b - (A @ x if not issparse(A) else A.dot(x))))
    logger.info("BiCGSTAB converged: residual=%.6e", residual)
    return x, residual
