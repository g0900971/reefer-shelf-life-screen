"""R5: threshold-search helpers of src/v2/r4.py and the monotonicity they assume."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2.calibration import DelayParams
from src.v2.products import Economics, dragon_fruit
from src.v2.r2 import corridor_samples, network_draw
from src.v2.r4 import (Sim, cell_summary, corridor_sims, deadline, is_monotone_nonincreasing, last_feasible,
                       min_cap_for, score, setter, tail_stats)


def test_last_feasible_and_censoring():
    assert last_feasible([12, 18, 24, 30], [True, True, False, False]) == 18
    assert last_feasible([12, 18, 24], [False, True, True]) == -np.inf          # infeasible at the first level
    assert last_feasible([12, 18, 24], [True, True, True]) == 24                # censored at the ceiling
    assert last_feasible([0.0, 0.05], [True, False]) == 0.0
    with pytest.raises(ValueError):
        last_feasible([24, 12], [True, True])


def test_monotonicity_check():
    assert is_monotone_nonincreasing([True, True, False, False])
    assert not is_monotone_nonincreasing([True, False, True])


def _toy_sim(z, e=None):
    z = np.sort(np.asarray(z, float))
    e = np.sort(np.asarray(e if e is not None else np.zeros(len(z)), float))
    return Sim("t", "direct", "int", 0.73, z, np.concatenate([[0.0], np.cumsum(z)]), e, 0.0, 0.0)


def test_min_cap_for_meets_both_limits_exactly():
    rng = np.random.default_rng(0)
    sim = _toy_sim(rng.gamma(4.0, 60.0, 20_000))
    econ = Economics()
    cap = min_cap_for(sim, econ, tol=0.05)
    assert (sim.z > cap).mean() <= econ.beta + 1e-12
    assert tail_stats(sim, cap, econ.alpha)[0] <= econ.gamma_h + 1e-9
    lower = cap - 0.5     # just below: at least one limit fails
    assert (sim.z > lower).mean() > econ.beta or tail_stats(sim, lower, econ.alpha)[0] > econ.gamma_h


def test_setter_labels():
    base = dict(Feasible=False, Binds_service=True, Binds_es=False, Binds_breach=False)
    assert setter(base) == "service"
    assert setter(dict(base, Binds_service=False, Binds_es=True)) == "quality"
    assert setter(dict(base, Feasible=True)) == "none"


@pytest.mark.parametrize("axis", ["wait", "origin"])
def test_feasibility_is_monotone_in_the_scanned_quantity(axis):
    """The scans assume feasibility never returns once lost; check on a small population."""
    econ, product = Economics(), dragon_fruit()
    feas = []
    levels = (24.0, 72.0, 168.0, 300.0) if axis == "wait" else (0.0, 0.5, 1.0, 2.0)
    for lv in levels:
        p = (DelayParams(headway_rule="fixed", headway=lv, origin_headway=lv) if axis == "wait"
             else DelayParams(headway_rule="fixed", headway=168.0, origin_headway=168.0,
                              origin_roll_p_normal=0.2 * lv, origin_roll_p_congested=min(1.0, 0.42 * lv)))
        sims, _ = corridor_sims("C2", p, 20261116, 20_000, product, econ, (0.73,))
        pols = [score(s, 432.0, deadline("buyer", "C2", s, p, 72.0), econ, product.value_usd) for s in sims]
        feas.append(cell_summary(pols)["Feasible"])
    assert is_monotone_nonincreasing(feas)
