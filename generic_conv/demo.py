"""
demo.py
"""

import os
import numpy as np

from conv import convolve

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def run_case(name, x_shape, w_shape, stride, padding, seed=0):
    """
    x_shape : (C_in, *spatial_dims)
    w_shape : (C_out, C_in, *kernel_dims)
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(x_shape)
    w = rng.standard_normal(w_shape)
    bias = rng.standard_normal(w_shape[0])

    result = convolve(x, w, stride=stride, padding=padding, bias=bias)

    print(f"--- {name} ---")
    print(f"  input shape (C_in, *spatial) : {x.shape}")
    print(f"  filter shape (C_out, C_in, *kernel): {w.shape}")
    print(f"  stride={stride}  padding={padding}")
    print(f"  output shape (direct)  : {result.output_direct.shape}")
    print(f"  output shape (matrix)  : {result.output_matrix.shape}")
    print(f"  im2col column matrix shape : {result.x_col.shape}")
    print(f"  filter matrix shape        : {result.w_mat.shape}")
    print(f"  MATCH: {result.matches}   (max abs diff = {result.max_abs_diff:.3e})")
    print()

    return x, w, bias, result


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    report_lines = []
    report_lines.append("Generic N-D Convolution: Direct vs Matrix-Based Verification Report")
    report_lines.append("=" * 72)
    report_lines.append("")

    npz_data = {}
    all_match = True

    cases = [
        # name, x_shape (C_in,*spatial), w_shape (C_out,C_in,*kernel), stride, padding
        ("1D signal",  (3, 20),        (5, 3, 4),        2, 1),
        ("2D image",   (3, 16, 16),    (8, 3, 3, 3),     1, 1),
        ("3D volume",  (2, 9, 9, 9),   (4, 2, 3, 3, 3),  2, 1),
        ("4D generic", (2, 6, 6, 6, 6),(3, 2, 2, 2, 2, 2), 1, 0),
    ]

    for name, x_shape, w_shape, stride, padding in cases:
        x, w, bias, result = run_case(name, x_shape, w_shape, stride, padding)

        all_match = all_match and result.matches

        report_lines.append(f"Case: {name}")
        report_lines.append(f"  Input shape (C_in, *spatial)        : {x.shape}")
        report_lines.append(f"  Filter shape (C_out, C_in, *kernel) : {w.shape}")
        report_lines.append(f"  stride = {stride}, padding = {padding}")
        report_lines.append(f"  Output shape                        : {result.output_direct.shape}")
        report_lines.append(f"  im2col matrix shape (C_in*k, L)      : {result.x_col.shape}")
        report_lines.append(f"  filter matrix shape (C_out, C_in*k)  : {result.w_mat.shape}")
        report_lines.append(f"  Direct == Matrix-based output?       : {result.matches}")
        report_lines.append(f"  Max absolute difference              : {result.max_abs_diff:.3e}")
        report_lines.append("")

        key = name.replace(" ", "_")
        npz_data[f"{key}_input"] = x
        npz_data[f"{key}_filter"] = w
        npz_data[f"{key}_bias"] = bias
        npz_data[f"{key}_output_direct"] = result.output_direct
        npz_data[f"{key}_output_matrix"] = result.output_matrix

    report_lines.append("=" * 72)
    report_lines.append(f"OVERALL RESULT: {'ALL CASES MATCH' if all_match else 'MISMATCH DETECTED'}")

    # Save the numeric arrays (inputs, filters, outputs) for inspection.
    npz_path = os.path.join(OUTPUT_DIR, "convolution_outputs.npz")
    np.savez(npz_path, **npz_data)

    # Save the human-readable report.
    report_path = os.path.join(OUTPUT_DIR, "comparison_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))

    print("=" * 72)
    print(f"Saved numeric arrays to : {npz_path}")
    print(f"Saved text report to    : {report_path}")
    print(f"OVERALL RESULT: {'ALL CASES MATCH' if all_match else 'MISMATCH DETECTED'}")


if __name__ == "__main__":
    main()
