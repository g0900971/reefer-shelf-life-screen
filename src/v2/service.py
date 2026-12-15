"""Exact Wasserstein service breakdown radius (Xie 2021; Chen, Kuhn & Wiesemann 2024)."""

from __future__ import annotations

import numpy as np


def wasserstein_service_breakdown_radius(arrivals: np.ndarray, deadline: float,
                                         violation_probability: float) -> float:
    """Return the exact W1 radius at which service can first fail.

    The ground metric is standard L1 delay-hours, and an arrival exactly at the
    deadline is treated conservatively as having zero distance to lateness. For
    ``q = N * violation_probability`` the radius is the weighted sum of the ``q``
    smallest distances to the late-arrival set, divided by ``N``.
    """
    values = np.asarray(arrivals, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("arrivals must be a nonempty one-dimensional array")
    if not 0.0 < violation_probability < 1.0:
        raise ValueError("violation_probability must lie strictly between 0 and 1")
    distances = np.sort(np.maximum(float(deadline) - values, 0.0))
    mass = values.size * float(violation_probability)
    whole = int(np.floor(mass))
    fraction = mass - whole
    weighted_sum = float(distances[:whole].sum())
    if fraction > 0.0:
        weighted_sum += fraction * float(distances[whole])
    return weighted_sum / values.size
