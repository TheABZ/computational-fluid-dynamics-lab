"""Run the three experiments and export plain CSV files alongside plots."""

import csv
from math import log2

import numpy as np

from .diffusion import sine_mode, solve, stability_trace


def errors(field, exact):
    """Grid-weighted L2 and maximum errors on a unit domain with zero edges."""
    diff = field - exact
    volume = 1 / np.prod(np.array(field.shape) - 1)
    return float(np.sqrt(volume * np.sum(diff**2))), float(np.max(np.abs(diff)))


def benchmark(dim, n=64, time=0.05, alpha=1.0, fourier_sum=0.4):
    initial = sine_mode(n, dim)
    result = solve(initial, time, alpha, fourier_sum)
    exact = sine_mode(n, dim, time, alpha)
    return initial, result, exact


def convergence(grids=(16, 32, 64, 128)):
    """Keep the final time and Fourier sum fixed as the grid is refined."""
    for dim in (1, 2):
        previous = None
        for n in grids:
            _, result, exact = benchmark(dim, n)
            l2, peak = errors(result.field, exact)
            order = ""
            if previous is not None:
                old_n, old_l2 = previous
                order = log2(old_l2 / l2) / log2(n / old_n)
            yield (dim, n, 1 / n, result.steps, result.dt, result.fourier_sum,
                   l2, peak, order)
            previous = n, l2


def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def run_case(dim, destination, n, time, alpha, fourier_sum):
    from .plots import plot_case

    initial, result, exact = benchmark(dim, n, time, alpha, fourier_sum)
    x = np.linspace(0, 1, n + 1)
    name = "heat_1d" if dim == 1 else "diffusion_2d"
    coords = [x] if dim == 1 else list(np.meshgrid(x, x))
    data = coords + [initial, result.field, exact, result.field - exact]
    header = ("x" if dim == 1 else "x y") + " initial numerical exact signed_error"
    save_csv(destination / f"{name}.csv", header, zip(*(a.flat for a in data)))
    plot_case(destination / f"{name}.png", x, initial, result.field, exact, time)
    l2, peak = errors(result.field, exact)
    print(f"{dim}D: {result.steps} steps, dt={result.dt:.6g}, "
          f"S={result.fourier_sum:.4g}, L2={l2:.6g}, max={peak:.6g}")


def run_analysis(destination):
    from .plots import plot_analysis

    rows = list(convergence())
    save_csv(destination / "convergence.csv",
             "dimension intervals h steps dt fourier_sum l2 linf order", rows)
    print("dim    N       L2 error      order")
    for dim, n, _, _, _, _, l2, _, order in rows:
        label = f"{order:.4f}" if order != "" else "  -"
        print(f"{dim:3d} {n:4d}      {l2:.4e}    {label}")
    traces = {}
    records = []
    for dim in (1, 2):
        for s in (0.4, 0.6):
            measured, predicted = stability_trace(dim, s)
            traces[dim, s] = measured
            records.extend((dim, s, k, a, b)
                           for k, (a, b) in enumerate(zip(measured, predicted)))
    save_csv(destination / "stability.csv",
             "dimension fourier_sum step peak predicted_peak", records)
    plot_analysis(destination / "analysis.png", rows, traces)
