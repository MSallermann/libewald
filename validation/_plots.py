"""PNG and CSV output for the independent kernel validation scripts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def output_prefix(description: str, name: str) -> Path:
    """Read an optional output prefix without changing the validation settings."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output", type=Path, default=Path("validation/results") / name,
        help="output filename prefix; .png and .csv are appended",
    )
    return parser.parse_args().output


def _figure():
    """Use a headless plotting backend and consistent two-panel figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    return plt, figure, axes


def _save(plt, figure, prefix: Path, rows: list[dict]) -> None:
    """Write the plotted measurements and close the figure."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path, png_path = Path(f"{prefix}.csv"), Path(f"{prefix}.png")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure.savefig(png_path, dpi=180)
    plt.close(figure)
    print(f"Wrote {png_path} and {csv_path}")


def finite_difference_plot(
    prefix: Path, title: str, comparison: str, steps: np.ndarray,
    differences: list[float], richardson: list[float], reference: float,
) -> None:
    """Plot centered differences and Richardson estimates at the finer step h.

    Richardson at h combines the centered results at 2h and h. Reference slopes
    are guides normalized to the first error, not fitted convergence orders.
    """
    differences, richardson = np.asarray(differences), np.asarray(richardson)
    fine_steps = steps[1:]
    errors = np.abs(differences - reference)
    richardson_errors = np.abs(richardson - reference)
    plt, figure, (values_axis, error_axis) = _figure()
    values_axis.plot(steps, differences, "o-", label=comparison, color="#3565A3")
    values_axis.plot(fine_steps, richardson, "s-", label="Richardson", color="#008477")
    values_axis.axhline(reference, color="#333333", linestyle="--", label="Analytical Ewald")
    values_axis.set_xscale("log")
    values_axis.set_ylabel("Tensor contraction")
    values_axis.set_title("Agreement with the analytical kernel")
    # Exact zero errors have no logarithm: leave them out instead of inventing a floor.
    error_axis.loglog(steps, np.where(errors > 0, errors, np.nan), "o-",
                      label=comparison, color="#3565A3")
    error_axis.loglog(fine_steps, np.where(richardson_errors > 0, richardson_errors, np.nan),
                      "s-", label="Richardson", color="#008477")
    if errors[0] > 0:
        error_axis.loglog(steps, errors[0] * (steps / steps[0])**2, ":",
                          color="#3565A3", label=r"$h^2$ guide")
    if richardson_errors[0] > 0:
        error_axis.loglog(fine_steps, richardson_errors[0] * (fine_steps / fine_steps[0])**4,
                          ":", color="#008477", label=r"$h^4$ guide")
    error_axis.set_ylabel("Absolute contraction error")
    error_axis.set_title("Finite-difference convergence")
    for axis in (values_axis, error_axis):
        axis.set_xlabel("Step h (Richardson combines 2h and h)")
        axis.set_xticks(steps, [f"{h:g}" for h in steps])
        axis.set_xticks([], minor=True)
        axis.invert_xaxis()
        axis.legend(fontsize=9)
    figure.suptitle(title, fontsize=15)
    rows = [
        {"method": method, "step": float(h), "value": float(value),
         "reference": reference, "absolute_error": float(abs(value - reference))}
        for method, hs, values in (
            ("centered", steps, differences), ("richardson", fine_steps, richardson)
        )
        for h, value in zip(hs, values)
    ]
    _save(plt, figure, prefix, rows)


def coulomb_plot(
    prefix: Path, kappas: np.ndarray, compensated: list[np.ndarray],
    coulomb: np.ndarray, extrapolated: np.ndarray,
    tail_changes: list[float], image_cutoffs: list[int],
) -> None:
    """Show compensated Yukawa convergence and the extrapolated zero-screening limit.

    Tail changes compare two finite image cubes; they are convergence indicators,
    not rigorous bounds on the omitted infinite tail.
    """
    compensated = np.asarray(compensated)
    differences = compensated - coulomb
    extrapolation_error = float(np.max(np.abs(extrapolated - coulomb)))
    plt, figure, (values_axis, error_axis) = _figure()
    colors = ("#3565A3", "#008477")
    for particle in range(len(coulomb)):
        color = colors[particle % len(colors)]
        values_axis.plot(kappas**2, differences[:, particle], "o-", color=color,
                         label=f"Particle {particle}")
        values_axis.plot(0, extrapolated[particle] - coulomb[particle], "D", color=color)
    values_axis.axhline(0, color="#333333", linestyle="--", label="Coulomb Ewald")
    values_axis.plot([], [], "D", color="#666666", label=r"Extrapolated $\kappa\to0$")
    values_axis.set_xlabel(r"Squared screening parameter $\kappa^2$")
    values_axis.set_ylabel("Compensated Yukawa − Coulomb potential")
    values_axis.set_title(r"Self-term compensation: $\phi_Y-\kappa q$")
    values_axis.legend(fontsize=9)
    errors = np.max(np.abs(differences), axis=1)
    error_axis.loglog(kappas, errors, "o-", color="#3565A3", label="Compensated potential error")
    tails = np.asarray(tail_changes)
    error_axis.loglog(kappas, np.where(tails > 0, tails, np.nan), "s-", color="#008477",
                     label="Change on adding 3 image shells")
    error_axis.loglog(kappas, errors[0] * (kappas / kappas[0])**2, ":",
                     color="#3565A3", label=r"$\kappa^2$ guide")
    if extrapolation_error > 0:
        error_axis.axhline(extrapolation_error, color="#D98116", linestyle="--",
                          label=r"$\kappa\to0$ extrapolation error")
    error_axis.set_xticks(kappas, [f"{k:g}" for k in kappas])
    error_axis.invert_xaxis()
    error_axis.set_xlabel(r"Screening parameter $\kappa$")
    error_axis.set_ylabel("Maximum absolute potential difference")
    error_axis.set_title("Screening and image-sum convergence")
    error_axis.legend(fontsize=8)
    figure.suptitle("Coulomb charges against direct Yukawa lattice sums", fontsize=15)
    rows = []
    for kappa, values, tail, cutoff in zip(kappas, compensated, tail_changes, image_cutoffs):
        for particle, value in enumerate(values):
            rows.append({
                "method": "compensated_yukawa", "kappa": float(kappa),
                "image_half_width": cutoff, "max_tail_change": tail,
                "particle": particle, "value": float(value),
                "coulomb": float(coulomb[particle]),
                "absolute_error": float(abs(value - coulomb[particle])),
            })
    for particle, value in enumerate(extrapolated):
        rows.append({
            "method": "extrapolated", "kappa": 0.0,
            "image_half_width": None, "max_tail_change": None,
            "particle": particle, "value": float(value),
            "coulomb": float(coulomb[particle]),
            "absolute_error": float(abs(value - coulomb[particle])),
        })
    _save(plt, figure, prefix, rows)
