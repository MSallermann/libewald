"""Capabilities exposed by the currently loaded libewald extension."""

import numpy as np
import libewald as ew


DTYPES = (np.float32, np.float64)
REPRESENTATION_NAMES = ("cartesian", "symmetric", "tesseral")


def supports_multipole(*, representation, dtype, backend="openmp", derivative_order=0):
    try:
        ew.MultipoleKernel(
            0.8,
            0,
            derivative_order=derivative_order,
            representation=representation,
            dtype=dtype,
            backend=backend,
        )
    except NotImplementedError:
        return False
    return True


def supports_scalar(*, dtype, backend="openmp"):
    try:
        ew.CoulombPotentialKernel(0.8, dtype=dtype, backend=backend)
    except NotImplementedError:
        return False
    return True


CPU_DTYPES = tuple(
    dtype
    for dtype in DTYPES
    if supports_scalar(dtype=dtype)
    or any(supports_multipole(representation=representation, dtype=dtype)
           for representation in REPRESENTATION_NAMES)
)
REPRESENTATIONS = tuple(
    representation
    for representation in REPRESENTATION_NAMES
    if any(supports_multipole(representation=representation, dtype=dtype)
           for dtype in DTYPES)
)
TEST_REPRESENTATION = next(
    (representation for representation in ("symmetric", "tesseral", "cartesian")
     if representation in REPRESENTATIONS),
    None,
)
TEST_DTYPE = np.float64 if np.float64 in CPU_DTYPES else (
    CPU_DTYPES[0] if CPU_DTYPES else np.float64
)
