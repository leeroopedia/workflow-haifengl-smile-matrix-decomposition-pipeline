"""Matrix construction and basic operations."""

from .construction import (
    from_array,
    zeros,
    ones,
    eye,
    rand,
    randn,
    diag,
    sparse_csc,
    symmetric,
    banded,
)
from .operations import (
    matmul,
    matvec,
    add,
    subtract,
    transpose,
    elementwise_multiply,
    elementwise_divide,
    frobenius_norm,
    trace,
)

__all__ = [
    "from_array",
    "zeros",
    "ones",
    "eye",
    "rand",
    "randn",
    "diag",
    "sparse_csc",
    "symmetric",
    "banded",
    "matmul",
    "matvec",
    "add",
    "subtract",
    "transpose",
    "elementwise_multiply",
    "elementwise_divide",
    "frobenius_norm",
    "trace",
]
