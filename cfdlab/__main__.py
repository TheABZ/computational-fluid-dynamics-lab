"""Command-line entry point: python -m cfdlab --help."""

import argparse
from pathlib import Path

from .experiments import run_analysis, run_case


def main():
    parser = argparse.ArgumentParser(description="Run diffusion experiments.",
                                     epilog="Stage 3 always uses fixed benchmark settings.")
    parser.add_argument("stage", nargs="?", default="all", choices=["1", "2", "3", "all"])
    parser.add_argument("--out", type=Path, default=Path("results"))
    group = parser.add_argument_group("stage 1 and 2 settings")
    group.add_argument("--n", type=int, default=64, help="intervals per axis (64)")
    group.add_argument("--time", type=float, default=0.05, help="end time (0.05)")
    group.add_argument("--alpha", type=float, default=1.0, help="diffusivity (1)")
    group.add_argument("--sum", dest="fourier_sum", type=float, default=0.4,
                       help="maximum Fourier sum in (0, 0.5] (0.4)")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    try:
        for dim in (1, 2):
            if args.stage in ("all", str(dim)):
                run_case(dim, args.out, args.n, args.time, args.alpha, args.fourier_sum)
        if args.stage in ("all", "3"):
            run_analysis(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved CSV files and figures in {args.out.resolve()}")


if __name__ == "__main__":
    main()
