"""Tests for matrix construction and operations."""

import numpy as np
import pytest

from src.matrix.construction import (
    from_array, zeros, ones, eye, rand, randn, diag, symmetric,
)
from src.matrix.operations import (
    matmul, matvec, add, subtract, transpose,
    elementwise_multiply, frobenius_norm, trace,
)


class TestConstruction:
    def test_from_array(self):
        data = [[1, 2], [3, 4]]
        m = from_array(data)
        assert m.shape == (2, 2)
        assert m.dtype == np.float64
        np.testing.assert_array_equal(m, [[1, 2], [3, 4]])

    def test_from_array_not_2d(self):
        with pytest.raises(ValueError, match="2D"):
            from_array([1, 2, 3])

    def test_zeros(self):
        m = zeros(3, 4)
        assert m.shape == (3, 4)
        np.testing.assert_array_equal(m, 0)

    def test_ones(self):
        m = ones(2, 3)
        np.testing.assert_array_equal(m, 1)

    def test_eye(self):
        m = eye(3)
        np.testing.assert_array_equal(m, np.eye(3))

    def test_eye_rectangular(self):
        m = eye(3, 5)
        assert m.shape == (3, 5)

    def test_rand_shape(self):
        m = rand(4, 5, seed=42)
        assert m.shape == (4, 5)
        assert np.all(m >= 0) and np.all(m < 1)

    def test_randn_shape(self):
        m = randn(4, 5, seed=42)
        assert m.shape == (4, 5)

    def test_diag(self):
        m = diag([1, 2, 3])
        expected = np.diag([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(m, expected)

    def test_symmetric(self):
        data = [[4, 1, 2], [0, 3, 1], [0, 0, 5]]
        m = symmetric(data)
        np.testing.assert_allclose(m, m.T)

    def test_symmetric_not_square(self):
        with pytest.raises(ValueError, match="square"):
            symmetric([[1, 2, 3], [4, 5, 6]])


class TestOperations:
    def test_matmul(self):
        a = np.array([[1., 2.], [3., 4.]])
        b = np.array([[5., 6.], [7., 8.]])
        result = matmul(a, b)
        expected = a @ b
        np.testing.assert_allclose(result, expected)

    def test_matvec(self):
        a = np.array([[1., 2.], [3., 4.]])
        x = np.array([1., 1.])
        result = matvec(a, x)
        np.testing.assert_allclose(result, [3., 7.])

    def test_add(self):
        a = np.ones((2, 2))
        b = np.ones((2, 2)) * 2
        np.testing.assert_allclose(add(a, b), 3 * np.ones((2, 2)))

    def test_subtract(self):
        a = np.ones((2, 2)) * 3
        b = np.ones((2, 2))
        np.testing.assert_allclose(subtract(a, b), 2 * np.ones((2, 2)))

    def test_transpose(self):
        a = np.array([[1., 2., 3.], [4., 5., 6.]])
        result = transpose(a)
        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result, a.T)

    def test_frobenius_norm(self):
        a = np.eye(3)
        np.testing.assert_allclose(frobenius_norm(a), np.sqrt(3.0))

    def test_trace(self):
        a = np.diag([1., 2., 3.])
        assert trace(a) == 6.0
