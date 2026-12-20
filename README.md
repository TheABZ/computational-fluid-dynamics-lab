# Computational Fluid Dynamics Lab

How much more accurate is a diffusion simulation when you halve the grid spacing? In these two benchmarks, the error falls by about a factor of four. The trade-off is that the explicit solver also needs four times as many time steps.

This Python lab starts with heat conduction in a rod, extends it to a square plate and tests when the numerical solution can be trusted. All quantities are dimensionless. The current experiments isolate diffusion. Fluid velocity, advection, pressure and rotation are future extensions.

![Grid convergence and the growth or decay of a high-frequency disturbance](reference/analysis.png)

## Run the lab

Use Python 3.10 or later and run the commands from the repository root. The reference run used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8. If you downloaded a ZIP, extract it and open the folder containing this README.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m cfdlab
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m cfdlab
```

Open `results/` to see three PNG figures and four CSV files. Each run replaces the corresponding files in that folder. Use `--out` to keep separate experiments. On Windows, use `.\.venv\Scripts\python.exe` in place of `python` below unless your environment is active.

| Command | Experiment | Outputs |
| --- | --- | --- |
| `python -m cfdlab 1` | Heat equation on a rod | `heat_1d.png`, `heat_1d.csv` |
| `python -m cfdlab 2` | Diffusion on a plate | `diffusion_2d.png`, `diffusion_2d.csv` |
| `python -m cfdlab 3` | Convergence and stability | `analysis.png`, `convergence.csv`, `stability.csv` |
| `python -m cfdlab --help` | Parameter descriptions | Terminal help |

## 1. How quickly does a rod cool?

Both ends are held at zero temperature. The initial profile is a sine wave with a peak of one at the midpoint. For constant diffusivity $\alpha$, the exact solution is

$$
u_t = \alpha u_{xx}, \qquad u(x,t)=\sin(\pi x)\exp(-\alpha\pi^2 t), \quad 0\leq x\leq 1.
$$

The solver takes a forward Euler step in time and uses central differences in space. For $r_x = \alpha\Delta t/\Delta x^2$, each interior node updates according to

$$
u_i^{k+1}=u_i^k + r_x(u_{i-1}^k - 2u_i^k + u_{i+1}^k).
$$

The code reads the old field and writes into a separate array, so a neighbour updated earlier in the step cannot affect the result.

![The computed and exact temperatures overlap, while the error panel reveals the discrepancy](reference/heat_1d.png)

**Try this first.** Run both commands, then compare the signed error at the midpoint. The temperature profiles look almost identical, so use the error plot or the CSV.

```bash
python -m cfdlab 1 --n 32 --out results/coarse
python -m cfdlab 1 --n 64 --out results/fine
```

## 2. What changes on a plate?

On the unit square, all four edges stay at zero. Each interior node exchanges heat with its four nearest neighbours. The exact solution now decays twice as quickly in the exponent because both spatial derivatives contribute.

$$
u_t=\alpha(u_{xx}+u_{yy}), \qquad u(x,y,t)=\sin(\pi x)\sin(\pi y)\exp(-2\alpha\pi^2 t).
$$

![Initial plate, numerical temperature at t=0.05 and signed error](reference/diffusion_2d.png)

The two temperature panels share a colour scale. The error panel uses its own scale centred on zero. The CSV reports numerical minus exact temperature at each node.

```bash
python -m cfdlab 2 --n 80 --alpha 0.5 --time 0.1 --sum 0.4 --out results/plate
```

For stages 1 and 2, defaults are 64 intervals per axis (65 nodes), final time 0.05, diffusivity 1 and a maximum Fourier sum of 0.4. The solver chooses an integer step count and adjusts the time step to land on the requested final time.

## 3. Can we trust the solution?

### Grid convergence

Stage 3 uses fixed settings for reproducibility. It doubles the number of intervals per axis from 16 to 128, keeping $\alpha=1$, $t=0.05$ and the Fourier sum at 0.4. The grid-weighted error and observed order are

$$
E_h=\sqrt{h^d\sum_i (u_i-u_{\mathrm{exact},i})^2}, \qquad
p=\log_2(E_h/E_{h/2}).
$$

Here $d$ is the number of dimensions, and the sum includes every node. Boundary errors are zero.

| Intervals per axis | 1D error | 1D order | 2D error | 2D order |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 9.6437e-4 | — | 8.3169e-4 | — |
| 32 | 2.3993e-4 | 2.0070 | 2.0709e-4 | 2.0058 |
| 64 | 5.9910e-5 | 2.0017 | 5.1721e-5 | 2.0014 |
| 128 | 1.4973e-5 | 2.0004 | 1.2927e-5 | 2.0004 |

[Inspect the full convergence data](reference/convergence.csv), including time steps and maximum errors. The observed order approaches two because $\Delta t$ decreases in proportion to $h^2$. Forward Euler alone remains first order in time.

### Stability

Define $S=\sum_j \alpha\Delta t/\Delta x_j^2$. The solver enforces $0<S\leq 1/2$. On a uniform square grid this means $\alpha\Delta t/h^2\leq 1/4$ in each direction. At fixed spacing the 2D run therefore takes twice as many steps as the 1D run.

A separate diagnostic starts with the highest-frequency sine mode on 32 intervals per axis. This exposes instability quickly. For $\theta=31\pi/32$, the predicted amplitude after $k$ steps is $|1-4S\sin^2(\theta/2)|^k$.

| Fourier sum | Initial peak | Measured peak after 40 steps | Outcome |
| ---: | ---: | ---: | --- |
| 0.4 | 1 | 1.0331e-9 | Decay |
| 0.6 | 1 | 5.9330e5 | Growth |

Compare the [measured and predicted amplitudes](reference/stability.csv). The two dimensions agree because this experiment uses the same frequency in every direction and the same total Fourier sum. The unstable run is intentionally confined to this diagnostic.

## Make your first change

Try a second sine mode. It starts with a positive and a negative lobe. Predict how fast it should disappear, then run this from the project root in a Python session.

```python
import numpy as np
from cfdlab.diffusion import solve

x = np.linspace(0, 1, 65)
initial = np.sin(2 * np.pi * x)
result = solve(initial, final_time=0.01)
exact = initial * np.exp(-4 * np.pi**2 * 0.01)
print("Maximum error", np.max(np.abs(result.field - exact)))
```

Repeat with 129 nodes. Record the node count, time step and error. Then try adding the second mode to the first. Does the shorter wave decay more quickly?

## Where to work

- [Solver and boundary conditions](cfdlab/diffusion.py) — edit the stencil in `_advance` or pass a custom zero-boundary array to `solve`. Rows are y and columns are x.
- [Experiments](cfdlab/experiments.py) — change the grid sequence, error norms or CSV exports.
- [Plots](cfdlab/plots.py) and [command-line interface](cfdlab/__main__.py) — customise the figures and options.
- [Tests](tests/test_diffusion.py) — check individual steps, boundary values, different grid spacings, analytical solutions, stability and observed order.
- [Reference results](reference/) — compare your changes against the original run. Generated results stay out of Git by default.

Possible next experiments include a fixed-grid time refinement study, lid-driven cavity flow and rotating convection. Each introduces new checks beyond these diffusion benchmarks.
