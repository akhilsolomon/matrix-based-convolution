"""
test_conv.py
============

Basic unit tests for conv.py.

Run with:
    python -m unittest test_conv.py
or simply:
    python test_conv.py
"""

import unittest
import numpy as np

from conv import convolve, direct_convolution, matrix_convolution


class TestConvolutionEquivalence(unittest.TestCase):

    def _check(self, x_shape, w_shape, stride, padding, seed=42):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(x_shape)
        w = rng.standard_normal(w_shape)
        bias = rng.standard_normal(w_shape[0])

        result = convolve(x, w, stride=stride, padding=padding, bias=bias)
        self.assertTrue(
            result.matches,
            f"Direct and matrix-based convolutions disagree "
            f"(max abs diff={result.max_abs_diff})",
        )
        self.assertEqual(result.output_direct.shape, result.output_matrix.shape)

    def test_1d_no_padding_stride1(self):
        self._check((2, 10), (3, 2, 3), stride=1, padding=0)

    def test_1d_with_padding_and_stride(self):
        self._check((3, 20), (5, 3, 4), stride=2, padding=1)

    def test_2d_basic(self):
        self._check((3, 12, 12), (6, 3, 3, 3), stride=1, padding=1)

    def test_2d_strided(self):
        self._check((4, 16, 16), (8, 4, 4, 4), stride=2, padding=0)

    def test_3d_volume(self):
        self._check((2, 9, 9, 9), (4, 2, 3, 3, 3), stride=2, padding=1)

    def test_4d_generic(self):
        self._check((2, 6, 6, 6, 6), (3, 2, 2, 2, 2, 2), stride=1, padding=0)

    def test_single_channel_single_filter(self):
        self._check((1, 7), (1, 1, 3), stride=1, padding=0)

    def test_no_bias(self):
        x = np.random.default_rng(0).standard_normal((3, 10, 10))
        w = np.random.default_rng(1).standard_normal((4, 3, 3, 3))
        out_d = direct_convolution(x, w, stride=1, padding=1)
        out_m = matrix_convolution(x, w, stride=1, padding=1)
        self.assertTrue(np.allclose(out_d, out_m, atol=1e-8))


if __name__ == "__main__":
    unittest.main()
