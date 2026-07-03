"""
conv.py
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence, Tuple, Union

import numpy as np

IntOrTuple = Union[int, Sequence[int]]



# Helpers

def _normalize(value: IntOrTuple, ndim: int, name: str) -> Tuple[int, ...]:
    """Turn an int or a sequence into a tuple of length `ndim`."""
    if isinstance(value, (int, np.integer)):
        return tuple([int(value)] * ndim)
    value = tuple(int(v) for v in value)
    if len(value) != ndim:
        raise ValueError(
            f"{name} must have length {ndim} (one per spatial dimension), "
            f"got {len(value)}"
        )
    return value


def pad_input(x: np.ndarray, padding: Tuple[int, ...]) -> np.ndarray:
    """Zero-pad the spatial dimensions of x. x shape = (C_in, *spatial)."""
    pad_width = [(0, 0)] + [(p, p) for p in padding]  # no padding on channel axis
    if all(p == 0 for p in padding):
        return x
    return np.pad(x, pad_width, mode="constant", constant_values=0)


def output_spatial_shape(
    in_shape: Tuple[int, ...],
    kernel_shape: Tuple[int, ...],
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
) -> Tuple[int, ...]:
    """Compute output spatial dimensions for a convolution."""
    out_shape = []
    for in_d, k_d, s_d, p_d in zip(in_shape, kernel_shape, stride, padding):
        num = in_d + 2 * p_d - k_d
        if num < 0:
            raise ValueError(
                f"Kernel size {k_d} is larger than padded input size "
                f"{in_d + 2 * p_d} along one dimension."
            )
        if num % s_d != 0:
            raise ValueError(
                "Convolution parameters do not evenly divide the input: "
                f"(in={in_d}, pad={p_d}, kernel={k_d}, stride={s_d})."
            )
        out_shape.append(num // s_d + 1)
    return tuple(out_shape)


def _check_shapes(x: np.ndarray, w: np.ndarray) -> Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]:
    """Validate that x and w agree on number of input channels / dims."""
    if w.ndim != x.ndim + 1:
        raise ValueError(
            "Filter must have one more axis than the input "
            "(C_out, C_in, *kernel_dims) vs (C_in, *spatial_dims). "
            f"Got x.ndim={x.ndim}, w.ndim={w.ndim}."
        )
    c_in_x = x.shape[0]
    c_out, c_in_w = w.shape[0], w.shape[1]
    if c_in_x != c_in_w:
        raise ValueError(
            f"Input channel mismatch: x has {c_in_x} channels, "
            f"filter expects {c_in_w}."
        )
    spatial_in = x.shape[1:]
    kernel_shape = w.shape[2:]
    return c_out, c_in_x, spatial_in, kernel_shape


# --------------------------------------------------------------------------
# 1) Direct (naive) N-D convolution -- the reference implementation
# --------------------------------------------------------------------------

def direct_convolution(
    x: np.ndarray,
    w: np.ndarray,
    stride: IntOrTuple = 1,
    padding: IntOrTuple = 0,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """
    Naive sliding-window convolution (cross-correlation), for N spatial
    dimensions.

    Parameters
    ----------
    x : ndarray, shape (C_in, *spatial_dims)
    w : ndarray, shape (C_out, C_in, *kernel_dims)
    stride : int or tuple of int, per spatial dimension
    padding : int or tuple of int, per spatial dimension
    bias : optional ndarray, shape (C_out,)

    Returns
    -------
    y : ndarray, shape (C_out, *out_spatial_dims)
    """
    ndim = x.ndim - 1
    stride = _normalize(stride, ndim, "stride")
    padding = _normalize(padding, ndim, "padding")

    c_out, c_in, spatial_in, kernel_shape = _check_shapes(x, w)

    x_padded = pad_input(x, padding)
    out_shape = output_spatial_shape(spatial_in, kernel_shape, stride, padding)

    y = np.zeros((c_out,) + out_shape, dtype=np.result_type(x, w))

    # Iterate over every output spatial position.
    for out_idx in itertools.product(*[range(o) for o in out_shape]):
        # Compute the start of the receptive field for this output position.
        starts = [out_idx[d] * stride[d] for d in range(ndim)]
        slices = tuple(
            slice(starts[d], starts[d] + kernel_shape[d]) for d in range(ndim)
        )
        # patch shape: (C_in, *kernel_dims)
        patch = x_padded[(slice(None),) + slices]

        for oc in range(c_out):
            # sum over C_in and all kernel dims -> single scalar
            y[(oc,) + out_idx] = np.sum(patch * w[oc])

    if bias is not None:
        y += bias.reshape((-1,) + (1,) * ndim)

    return y


# 2) Matrix-based (im2col) N-D convolution

def im2col(
    x: np.ndarray,
    kernel_shape: Tuple[int, ...],
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """
    Transform an input feature map into its "column matrix" representation
    for matrix-multiplication-based convolution.

    x : ndarray, shape (C_in, *spatial_dims)

    Returns
    -------
    col : ndarray, shape (C_in * prod(kernel_shape), num_output_positions)
          Every column of `col` is one flattened receptive-field patch,
          flattened in (C_in, *kernel_dims) order so it lines up exactly
          with how the filter is flattened in `filter_to_matrix`.
    out_shape : tuple, the output spatial shape corresponding to these
                columns (needed to reshape the result back to N-D later).
    """
    ndim = x.ndim - 1
    c_in = x.shape[0]
    spatial_in = x.shape[1:]

    x_padded = pad_input(x, padding)
    out_shape = output_spatial_shape(spatial_in, kernel_shape, stride, padding)
    num_positions = int(np.prod(out_shape))
    patch_size = c_in * int(np.prod(kernel_shape))

    col = np.empty((patch_size, num_positions), dtype=x.dtype)

    for col_idx, out_idx in enumerate(itertools.product(*[range(o) for o in out_shape])):
        starts = [out_idx[d] * stride[d] for d in range(ndim)]
        slices = tuple(
            slice(starts[d], starts[d] + kernel_shape[d]) for d in range(ndim)
        )
        patch = x_padded[(slice(None),) + slices]  # (C_in, *kernel_dims)
        col[:, col_idx] = patch.reshape(-1)  # flatten in (C_in, *kernel_dims) order

    return col, out_shape


def filter_to_matrix(w: np.ndarray) -> np.ndarray:
    """
    Transform a filter/kernel tensor into its matrix representation.

    w : ndarray, shape (C_out, C_in, *kernel_dims)

    Returns
    -------
    w_mat : ndarray, shape (C_out, C_in * prod(kernel_dims))
            Row `oc` is filter `oc` flattened in (C_in, *kernel_dims) order,
            matching the column layout produced by `im2col`.
    """
    c_out = w.shape[0]
    return w.reshape(c_out, -1)


def matrix_convolution(
    x: np.ndarray,
    w: np.ndarray,
    stride: IntOrTuple = 1,
    padding: IntOrTuple = 0,
    bias: np.ndarray | None = None,
    return_matrices: bool = False,
):
    """
    Matrix-multiplication-based convolution (im2col / "unfold" method), for
    N spatial dimensions.

    Steps
    -----
    1. Transform x -> column matrix (im2col).
    2. Transform w -> filter matrix (reshape).
    3. y_mat = w_mat @ x_col           (a single GEMM)
    4. Reshape y_mat back to (C_out, *out_spatial_dims).

    Returns
    -------
    y : ndarray, shape (C_out, *out_spatial_dims)
    (optionally) x_col, w_mat, y_mat  if return_matrices=True
    """
    ndim = x.ndim - 1
    stride = _normalize(stride, ndim, "stride")
    padding = _normalize(padding, ndim, "padding")

    c_out, c_in, spatial_in, kernel_shape = _check_shapes(x, w)

    x_col, out_shape = im2col(x, kernel_shape, stride, padding)
    w_mat = filter_to_matrix(w)

    y_mat = w_mat @ x_col  # (C_out, num_output_positions)  <-- the core GEMM

    if bias is not None:
        y_mat = y_mat + bias.reshape(-1, 1)

    y = y_mat.reshape((c_out,) + out_shape)

    if return_matrices:
        return y, x_col, w_mat, y_mat
    return y


# 3) Convenience wrapper: run both methods and verify they agree

@dataclass
class ConvolutionResult:
    output_direct: np.ndarray
    output_matrix: np.ndarray
    x_col: np.ndarray
    w_mat: np.ndarray
    matches: bool
    max_abs_diff: float


def convolve(
    x: np.ndarray,
    w: np.ndarray,
    stride: IntOrTuple = 1,
    padding: IntOrTuple = 0,
    bias: np.ndarray | None = None,
    atol: float = 1e-8,
    rtol: float = 1e-5,
) -> ConvolutionResult:
    """
    Run BOTH the direct convolution and the matrix-based convolution on the
    same input/filter and verify that they produce the same result.
    """
    out_direct = direct_convolution(x, w, stride=stride, padding=padding, bias=bias)
    out_matrix, x_col, w_mat, _ = matrix_convolution(
        x, w, stride=stride, padding=padding, bias=bias, return_matrices=True
    )

    matches = bool(np.allclose(out_direct, out_matrix, atol=atol, rtol=rtol))
    max_abs_diff = float(np.max(np.abs(out_direct - out_matrix)))

    return ConvolutionResult(
        output_direct=out_direct,
        output_matrix=out_matrix,
        x_col=x_col,
        w_mat=w_mat,
        matches=matches,
        max_abs_diff=max_abs_diff,
    )
