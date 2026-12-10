"""Minimal direct-Ewald evaluation through the public Python API."""

import numpy as np

import libewald as ew


def main() -> None:
    cell = np.eye(3) * 6.0
    positions = np.array([[1.0, 1.0, 1.0], [3.0, 2.0, 2.0]])
    charges = np.array([1.0, -1.0])

    executor = ew.Executor(threads=2)
    kernels = [ew.CoulombPotentialKernel(0.8)]
    plan = ew.PreparedPlan(cell, kernels, 4.0, 5.0, executor)
    workspace = plan.make_workspace(executor)

    potential = np.empty(2)
    plan.evaluate_into(positions, charges, [potential], workspace, executor)

    print(f"Potential: {potential[0]:.9g}, {potential[1]:.9g}")


if __name__ == "__main__":
    main()
