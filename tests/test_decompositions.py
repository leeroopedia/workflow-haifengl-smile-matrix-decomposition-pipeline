"""Tests for matrix decomposition algorithms."""

import numpy as np
import pytest

from src.decompositions.lu import lu_decompose
from src.decompositions.qr import qr_decompose
from src.decompositions.svd import svd_decompose
from src.decompositions.evd import evd_decompose
from src.decompositions.cholesky import cholesky_decompose


@pytest.fixture
def square_matrix():
    rng = np.random.default_rng(42)
    return rng.standard_normal((5, 5))


@pytest.fixture
def spd_matrix():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((5, 5))
    return A @ A.T + 5 * np.eye(5)


@pytest.fixture
def rectangular_matrix():
    rng = np.random.default_rng(42)
    return rng.standard_normal((8, 5))


class TestLU:
    def test_decompose(self, square_matrix):
        result = lu_decompose(square_matrix)
        # P @ L @ U should reconstruct A
        reconstructed = result.P @ result.L @ result.U
        np.testing.assert_allclose(reconstructed, square_matrix, atol=1e-12)

    def test_solve(self, square_matrix):
        b = np.ones(5)
        result = lu_decompose(square_matrix)
        x = result.solve(b)
        np.testing.assert_allclose(square_matrix @ x, b, atol=1e-10)

    def test_determinant(self, square_matrix):
        result = lu_decompose(square_matrix)
        expected = np.linalg.det(square_matrix)
        np.testing.assert_allclose(result.det(), expected, rtol=1e-10)


class TestQR:
    def test_decompose(self, square_matrix):
        result = qr_decompose(square_matrix)
        reconstructed = result.Q @ result.R
        np.testing.assert_allclose(reconstructed, square_matrix, atol=1e-12)

    def test_orthogonality(self, square_matrix):
        result = qr_decompose(square_matrix)
        QtQ = result.Q.T @ result.Q
        np.testing.assert_allclose(QtQ, np.eye(QtQ.shape[0]), atol=1e-12)

    def test_solve(self, square_matrix):
        b = np.ones(5)
        result = qr_decompose(square_matrix)
        x = result.solve(b)
        np.testing.assert_allclose(square_matrix @ x, b, atol=1e-10)


class TestSVD:
    def test_decompose(self, square_matrix):
        result = svd_decompose(square_matrix)
        reconstructed = result.U @ result.diag() @ result.Vt
        np.testing.assert_allclose(reconstructed, square_matrix, atol=1e-12)

    def test_singular_values_descending(self, square_matrix):
        result = svd_decompose(square_matrix)
        assert all(result.s[i] >= result.s[i + 1] for i in range(len(result.s) - 1))

    def test_rank(self, square_matrix):
        result = svd_decompose(square_matrix)
        assert result.rank() == 5

    def test_condition(self, square_matrix):
        result = svd_decompose(square_matrix)
        assert result.condition() > 1.0

    def test_solve(self, square_matrix):
        b = np.ones(5)
        result = svd_decompose(square_matrix)
        x = result.solve(b)
        np.testing.assert_allclose(square_matrix @ x, b, atol=1e-8)

    def test_pseudoinverse(self, square_matrix):
        result = svd_decompose(square_matrix)
        pinv = result.pinv()
        # A @ A^+ @ A = A
        np.testing.assert_allclose(
            square_matrix @ pinv @ square_matrix, square_matrix, atol=1e-10
        )


class TestEVD:
    def test_decompose(self, square_matrix):
        result = evd_decompose(square_matrix)
        assert len(result.wr) == 5

    def test_symmetric(self, spd_matrix):
        result = evd_decompose(spd_matrix, symmetric=True)
        # All eigenvalues should be real and positive for SPD
        assert np.all(result.wr > 0)
        assert result.wi is None

    def test_sort(self, square_matrix):
        result = evd_decompose(square_matrix)
        sorted_result = result.sort()
        magnitudes = sorted_result.wr ** 2
        if sorted_result.wi is not None:
            magnitudes += sorted_result.wi ** 2
        # Should be in descending order of magnitude
        assert all(magnitudes[i] >= magnitudes[i + 1] - 1e-10
                   for i in range(len(magnitudes) - 1))


class TestCholesky:
    def test_decompose(self, spd_matrix):
        result = cholesky_decompose(spd_matrix)
        reconstructed = result.L @ result.L.T
        np.testing.assert_allclose(reconstructed, spd_matrix, atol=1e-12)

    def test_solve(self, spd_matrix):
        b = np.ones(5)
        result = cholesky_decompose(spd_matrix)
        x = result.solve(b)
        np.testing.assert_allclose(spd_matrix @ x, b, atol=1e-10)

    def test_determinant(self, spd_matrix):
        result = cholesky_decompose(spd_matrix)
        expected = np.linalg.det(spd_matrix)
        np.testing.assert_allclose(result.det(), expected, rtol=1e-8)

    def test_logdet(self, spd_matrix):
        result = cholesky_decompose(spd_matrix)
        expected = np.log(np.linalg.det(spd_matrix))
        np.testing.assert_allclose(result.logdet(), expected, rtol=1e-8)

    def test_not_spd_raises(self):
        A = np.array([[1., 2.], [2., 1.]])  # not positive-definite
        with pytest.raises(np.linalg.LinAlgError):
            cholesky_decompose(A)
