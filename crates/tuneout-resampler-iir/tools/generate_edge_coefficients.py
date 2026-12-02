"""Generate the upsampling and downsampling edge corrections from the normalized modal prototype.

Run with Python, NumPy and SciPy. Frequencies are fractions of the lower
Nyquist frequency and time is measured in lower-rate samples.
"""

import argparse
import ast
from pathlib import Path
import re

import numpy as np
from scipy.fft import dct
from scipy.special import betainc, betaincinv, i0, roots_legendre


SRC = Path(__file__).resolve().parents[1] / "src"
SUPPORT = 13230
SEGMENTS = 52
TERMS = 24
STOP_ORDER = 16
PASS_ORDER = 12


def rust_array(source, name):
    data = re.search(rf"\b{name}\s*:[^=]+?=\s*&?(\[.*?\]);", source, re.S)
    return np.asarray(ast.literal_eval(data.group(1)))


def parent_response(frequencies, modes, intervals):
    """Fourier integrals of the even modal kernel and its finite intervals."""
    response = np.zeros_like(frequencies)
    for sign in (-1, 1):
        w = sign * 1j * np.pi * frequencies
        for sr, sr_lo, si, si_lo, cr, cr_lo, ci, ci_lo in modes:
            pole = ((sr + 1j * si) + w) + (sr_lo + 1j * si_lo)
            residue = (cr + 1j * ci) + (cr_lo + 1j * ci_lo)
            response -= (residue / pole).real
        for start, end, sr, si, cr, ci in intervals:
            pole = (sr + 1j * si) + w
            integral = np.expm1(pole * (end - start)) / pole
            response += ((cr + 1j * ci) * np.exp(w * start) * integral).real
    return response


def upsampling_response(f, shoulder):
    """Positive edge of a Kaiser-windowed sinc with a soft passband shoulder."""
    half_length = 10500
    beta = 14
    cutoff = 1 - 1 / 2450
    nodes, weights = roots_legendre(384)
    t = (nodes + 1) / 2
    window = i0(beta * np.sqrt(1 - t * t)) / i0(beta)
    # Integrate the window transform from the half-amplitude point at cutoff.
    phase = np.pi * half_length * (f[:, None] - cutoff) * t
    response = 0.5 - np.sin(phase) @ (weights * window / (2 * np.pi * t))
    response = 0.91 * response + 0.09 * shoulder
    # Join to unity below the transition and suppress the window sidelobes above it.
    pass_join = betainc(6, 6, np.clip((f - 0.9978) / 0.00082, 0, 1))
    stop_join = betainc(6, 6, np.clip((1.00127 - f) / 0.00109, 0, 1))
    return (1 + pass_join * (response - 1)) * stop_join


def transition_edges(passband, scale, stop_order, pass_order, attenuation):
    stop, passed = betaincinv(stop_order, pass_order, [10 ** (-attenuation / 20), 1 - 1e-7])
    width = scale * (1 - passband) / (passed - stop)
    return width, 1 + width * stop


def correction_spectrum(quadrature, direction):
    model = (SRC / "normalized_model.rs").read_text()
    passband = float(re.search(r"const PASSBAND: f64 = ([\d.]+);", model).group(1))
    scale = 1.0 if direction == "downsampling" else 0.49
    width, upper = transition_edges(passband, scale, STOP_ORDER, PASS_ORDER, 108)
    knots = [0.985, 0.995, upper - width, upper, 1.005, 1.015]
    if direction == "downsampling":
        soft_width, soft_upper = transition_edges(passband, 0.989, 5, 7, 113)
        knots.extend([soft_upper - soft_width, soft_upper])
    knots.sort()
    x, w = roots_legendre(quadrature)
    f = np.concatenate([a + (x + 1) * (b - a) / 2 for a, b in zip(knots, knots[1:])])
    weights = np.concatenate([w * (b - a) / 2 for a, b in zip(knots, knots[1:])])
    modes = rust_array(model, "MODES")
    intervals = rust_array((SRC / "late_tail_coefficients.rs").read_text(), "MODES")
    # Same Fejer weighting as cosine_shape.rs. The independent compact
    # stopband correction stays in the FIR prefix.
    parent = sum(weight / 640 * parent_response(f + offset / 12288, modes, intervals)
                 for offset, weight in zip(range(-3, 4), [9, 18, 27, 532, 27, 18, 9]))
    target = betainc(STOP_ORDER, PASS_ORDER, np.clip((upper - f) / width, 0, 1))
    if direction == "downsampling":
        # A convex blend of monotone transitions preserves unity and zero
        # at the endpoints while softening the curvature between them.
        soft = betainc(5, 7, np.clip((soft_upper - f) / soft_width, 0, 1))
        target = (target + soft) / 2
    else:
        target = upsampling_response(f, target)
    blend = betainc(10, 10, np.clip((f - 0.985) / 0.010, 0, 1))
    blend *= betainc(10, 10, np.clip((1.015 - f) / 0.010, 0, 1))
    return np.pi * (f - 1), weights * blend * (target - parent)


def envelope(times, spectrum, taper_fraction):
    """Inverse transform about the Nyquist carrier, tapered to existing support."""
    omega, weights = spectrum
    values = np.concatenate([
        np.exp(1j * t[:, None] * omega) @ weights for t in np.array_split(times, 16)
    ])
    taper = np.clip((1 - times / SUPPORT) / taper_fraction, 0, 1)
    return values * betainc(10, 10, taper)


def coefficient_table(spectrum, check_spectrum, taper_fraction):
    span = SUPPORT / SEGMENTS
    nodes = np.cos(np.pi * (np.arange(TERMS) + 0.5) / TERMS)
    times = (np.arange(SEGMENTS)[:, None] + (1 + nodes) / 2) * span
    samples = envelope(times.ravel(), spectrum, taper_fraction).reshape(times.shape)
    rows = dct(samples, type=2, axis=1) / TERMS
    rows[:, 0] /= 2

    # Check held-out points including all joins against finer quadrature.
    for_check = np.linspace(0, SUPPORT, SEGMENTS * 31 + 1)
    index = np.minimum((for_check / span).astype(int), SEGMENTS - 1)
    x = 2 * (for_check / span - index) - 1
    actual = np.polynomial.chebyshev.chebval(x, rows[index].T, tensor=False)
    error = np.max(abs(actual - envelope(for_check, check_spectrum, taper_fraction)))
    if error > 2e-15:
        raise ValueError(f"maximum envelope error {error:g}")

    lines = ["//! Generated by tools/generate_edge_coefficients.py.",
             f"pub(super) static ROWS: [[(f64, f64); {TERMS}]; {SEGMENTS}] = ["]
    for row in rows:
        lines.append("    [")
        lines.extend(f"        ({float(z.real)!r}, {float(z.imag)!r})," for z in row)
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SRC)
    args = parser.parse_args()
    for direction in ("downsampling", "upsampling"):
        spectrum = correction_spectrum(512, direction)
        check = correction_spectrum(768, direction)
        taper_fraction = 0.35 if direction == "upsampling" else 0.25
        output = args.output_dir / f"{direction}_edge_coefficients.rs"
        output.write_text(coefficient_table(spectrum, check, taper_fraction), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
