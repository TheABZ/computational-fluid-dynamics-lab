"""Explicit diffusion with fixed zero boundary values and constant diffusivity."""

from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np


@dataclass(frozen=True)
class Solution:
    field: np.ndarray
    steps: int
    dt: float
    fourier_sum: float


def _field(values):
    u = np.array(values, dtype=float, copy=True)
    if u.ndim not in (1, 2) or min(u.shape) < 3:
        raise ValueError("Use a 1D or 2D grid with at least three nodes per axis.")
    if not np.isfinite(u).all():
        raise ValueError("All initial values must be finite.")
    for axis in range(u.ndim):
        if not np.allclose(u.take([0, -1], axis=axis), 0, rtol=0, atol=1e-12):
            raise ValueError("This solver requires zero boundary values.")
    u[[0, -1]] = 0
    if u.ndim == 2:
        u[:, [0, -1]] = 0
    return u


def _advance(u, out, weights):
    """One forward Euler step. Only read from u, only write to out."""
    if u.ndim == 1:
        centre = u[1:-1]
        out[1:-1] = centre + weights[0] * (u[:-2] - 2 * centre + u[2:])
    else:
        ry, rx = weights  # NumPy indexes rows (y) before columns (x).
        centre = u[1:-1, 1:-1]
        out[1:-1, 1:-1] = (
            centre
            + rx * (u[1:-1, :-2] - 2 * centre + u[1:-1, 2:])
            + ry * (u[:-2, 1:-1] - 2 * centre + u[2:, 1:-1])
        )


def solve(initial, final_time, alpha=1.0, fourier_sum=0.4):
    """Evolve to final_time, shortening the uniform time step to hit it exactly.

    Each axis spans [0, 1], including both end points. The requested sum of
    alpha * dt / dx_i**2 is an upper bound, at most 0.5 for explicit stability.
    """
    if not isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite.")
    if not isfinite(final_time) or final_time < 0:
        raise ValueError("final_time must be nonnegative and finite.")
    if not 0 < fourier_sum <= 0.5:
        raise ValueError("fourier_sum must lie in (0, 0.5].")
    u = _field(initial)
    if final_time == 0:
        return Solution(u, 0, 0.0, 0.0)

    rates = alpha * (np.array(u.shape, dtype=float) - 1) ** 2
    steps = max(1, ceil(final_time * rates.sum() / fourier_sum))
    dt = final_time / steps
    weights = dt * rates
    out = np.zeros_like(u)
    for _ in range(steps):
        _advance(u, out, weights)
        u, out = out, u
    return Solution(u, steps, dt, float(weights.sum()))


def sine_mode(n, dim, time=0.0, alpha=1.0):
    """Exact fundamental mode at time t, with n intervals per axis."""
    if dim not in (1, 2) or not isinstance(n, int) or n < 2:
        raise ValueError("Use dimension 1 or 2 and at least two intervals.")
    wave = np.sin(np.pi * np.linspace(0, 1, n + 1))
    wave[[0, -1]] = 0
    initial = wave if dim == 1 else np.outer(wave, wave)
    return initial * np.exp(-alpha * dim * np.pi**2 * time)


def stability_trace(dim, fourier_sum, n=32, steps=40):
    """Deliberately probe stability on the highest resolvable sine mode.

    Unlike solve(), this isolated diagnostic allows a step above the bound.
    The return values are measured and predicted peak amplitudes by step.
    """
    if dim not in (1, 2) or n < 2 or steps < 1 or not 0 < fourier_sum <= 1:
        raise ValueError("Invalid stability experiment settings.")
    theta = np.pi * (n - 1) / n
    wave = np.sin(theta * np.arange(n + 1))
    wave[[0, -1]] = 0
    u = wave if dim == 1 else np.outer(wave, wave)
    u /= np.max(np.abs(u))
    out = np.zeros_like(u)
    weights = np.full(dim, fourier_sum / dim)
    measured = [1.0]
    for _ in range(steps):
        _advance(u, out, weights)
        u, out = out, u
        measured.append(float(np.max(np.abs(u))))
    gain = 1 - 4 * fourier_sum * np.sin(theta / 2) ** 2
    return np.array(measured), abs(gain) ** np.arange(steps + 1)
