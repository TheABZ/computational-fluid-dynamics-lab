"""Headless plots for terminals, notebooks and remote machines."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, RED = "#15304b", "#007d76", "#be412d"
plt.rcParams.update({
    "font.size": 10, "text.color": NAVY, "axes.labelcolor": NAVY,
    "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.edgecolor": "#8da2b1", "legend.frameon": False,
    "axes.grid": True, "grid.alpha": 0.22, "axes.axisbelow": True,
})


def finish(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_case(path, x, initial, field, exact, time):
    error = field - exact
    if field.ndim == 1:
        fig, (ax, err) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
        ax.plot(x, initial, "--", color="#718494", label="Initial")
        ax.plot(x, exact, lw=2, color=NAVY, label="Exact")
        ax.plot(x, field, "o", ms=4, mfc="white", mec=TEAL,
                markevery=max(1, len(x) // 16), label="Numerical")
        ax.set(title=f"Temperature at t = {time:g}", xlabel="Position x",
               ylabel="Temperature", ylim=(-0.02, 1.08))
        ax.legend(fontsize=8)
        err.plot(x, error, lw=2, color=RED)
        err.fill_between(x, 0, error, color=RED, alpha=0.1)
        err.set(title="Signed error", xlabel="Position x", ylabel="Numerical − exact")
        err.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
        bound = max(np.abs(error).max(), 1e-16)
        for ax, data, title, cmap, low, high in (
            (axes[0], initial, "Initial temperature", "viridis", 0, 1),
            (axes[1], field, f"Numerical at t = {time:g}", "viridis", 0, 1),
            (axes[2], error, "Numerical − exact", "RdBu_r", -bound, bound),
        ):
            ax.grid(False)
            mesh = ax.pcolormesh(x, x, data, shading="auto", cmap=cmap,
                                 vmin=low, vmax=high)
            ax.set(title=title, xlabel="x", ylabel="y", aspect="equal",
                   xlim=(0, 1), ylim=(0, 1))
            bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.12,
                               fraction=0.06, aspect=25)
            bar.formatter.set_powerlimits((-2, 2))
    finish(fig, path)


def plot_analysis(path, rows, traces):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for dim, colour in ((1, NAVY), (2, TEAL)):
        n, error = np.array([(r[1], r[6]) for r in rows if r[0] == dim]).T
        left.loglog(n, error, "o-", color=colour, lw=2, label=f"{dim}D")
    left.loglog(n, 1.5 / n**2, "--", color="#77818b", label="Second order")
    left.set(title="Error under grid refinement", xlabel="Intervals per axis",
             ylabel="Grid-weighted L² error")
    left.set_xticks(n, [str(int(k)) for k in n])
    left.minorticks_off()
    left.legend(fontsize=9)
    # For the chosen mode both dimensions have identical amplification at equal S.
    for s, colour in ((0.4, TEAL), (0.6, RED)):
        right.semilogy(traces[1, s], color=colour, lw=2, label=f"S = {s:g}")
        right.semilogy(traces[2, s], "o", ms=4, markevery=4, mfc="white", mec=colour)
    right.set(title="Highest frequency mode", xlabel="Time step",
              ylabel="Peak amplitude (1D line, 2D circles)")
    right.legend(fontsize=9)
    finish(fig, path)
