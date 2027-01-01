"""Numerical checks of the structural properties stated as Propositions 1-5 in the paper."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from src.v2.calibration import DelayParams
from src.v2.gates import cp_lower, cp_upper
from src.v2.policy import INT, STD, Policy, Trigger, evaluate
from src.v2.products import Economics, dragon_fruit
from src.v2.r2 import corridor_samples, network_draw, policy_of

SEED, N = 20261116, 20_000


def _samples(corridor="C5", **kw):
    p = DelayParams(**{**dict(headway_rule="fixed", headway=168.0, origin_headway=168.0,
                              origin_roll_p_normal=0.10, origin_roll_p_congested=0.21), **kw})
    return corridor_samples(corridor, p, SEED, network_draw(p, SEED, N))


def _routes(samples):
    direct = next(s for s in samples.values() if not s.model.is_hub)
    hub = next(s for s in samples.values() if s.model.is_hub)
    return direct, hub


def test_prop1_allowance_changes_the_promise_and_not_the_cargo():
    econ, product = Economics(), dragon_fruit()
    for s in _routes(_samples()):
        for cooling in ("std", "int", "miss"):
            base = policy_of(s.model, cooling)
            if base is None:
                continue
            a, b = evaluate(s.model, base, s.X, product, econ), evaluate(s.model, replace(base, steps=7), s.X, product, econ)
            assert np.array_equal(a.z, b.z) and np.array_equal(a.excess, b.excess) and np.array_equal(a.elapsed, b.elapsed)
            assert np.allclose(a.arrival - b.arrival, 7 * econ.allowance_step_h)       # only the lateness score moves
            assert np.allclose(b.cost - a.cost, 7 * econ.allowance_price_per_step)     # and the price of the allowance


def test_prop2_feeder_lateness_is_absorbed_by_the_hub_dwell():
    _, hub = _routes(_samples())
    m = hub.model
    late = np.flatnonzero(m.signal != 0)                       # coordinates that make up the lateness S at the hub
    assert len(late) and np.allclose(m.A[:, late].sum(axis=0), 0.0)   # transit time is unchanged by S given M_h
    X = hub.X.copy()
    X[:, late[0]] += 5.0                                       # five hours later at the hub, same sailings missed
    assert np.allclose(m.hours(X).sum(axis=1), m.hours(hub.X).sum(axis=1))
    econ, product = Economics(), dragon_fruit()
    for cooling in ("std", "int"):                             # constant setpoint: damage unchanged as well
        pol = policy_of(m, cooling)
        assert np.allclose(evaluate(m, pol, X, product, econ).z, evaluate(m, pol, hub.X, product, econ).z)


def test_prop3_monotone_in_origin_miss_probability_decay_ratio_and_wait():
    econ = Economics()
    lo, hi = _samples(origin_roll_p_normal=0.05, origin_roll_p_congested=0.105), _samples(origin_roll_p_normal=0.20, origin_roll_p_congested=0.42)
    for rid in lo:                                             # every route: more origin misses never shorten a voyage
        pol = policy_of(lo[rid].model, "int")
        a = evaluate(lo[rid].model, pol, lo[rid].X, dragon_fruit(), econ)
        b = evaluate(hi[rid].model, pol, hi[rid].X, dragon_fruit(), econ)
        assert np.all(b.elapsed >= a.elapsed - 1e-9) and np.all(b.z >= a.z - 1e-9)
    for s in _routes(_samples()):                              # every route: a larger decay ratio never lowers damage
        pol = policy_of(s.model, "int")
        a = evaluate(s.model, pol, s.X, dragon_fruit(ratio=0.60), econ)
        b = evaluate(s.model, pol, s.X, dragon_fruit(ratio=0.86), econ)
        assert np.array_equal(a.elapsed, b.elapsed) and np.all(b.z >= a.z - 1e-9)
    d48, _ = _routes(_samples(headway=48.0, origin_headway=48.0))
    d168, _ = _routes(_samples())
    pol = policy_of(d48.model, "int")                          # direct routes: a longer wait never shortens a voyage
    a, b = evaluate(d48.model, pol, d48.X, dragon_fruit(), econ), evaluate(d168.model, pol, d168.X, dragon_fruit(), econ)
    assert np.all(b.elapsed >= a.elapsed - 1e-9) and np.all(b.z >= a.z - 1e-9)


@pytest.mark.parametrize("pre", [STD, INT])
def test_prop4_constant_intensive_dominates_the_trigger(pre):
    econ, product = Economics(), dragon_fruit()
    _, hub = _routes(_samples())
    m = hub.model
    trig = evaluate(m, Policy(m.route_id, pre, Trigger("miss", 1e9, True), 0), hub.X, product, econ)
    const = evaluate(m, policy_of(m, "int"), hub.X, product, econ)
    assert trig.fire.any() and not trig.fire.all()
    assert np.array_equal(trig.elapsed, const.elapsed)         # same voyage
    assert np.all(const.z <= trig.z + 1e-9)                    # never more damage
    assert np.all(const.excess <= trig.excess + 1e-9)
    hours_std = (trig.z - product.ratio * trig.elapsed) / (1.0 - product.ratio)      # hours the trigger spends at the standard setpoint
    spoil = lambda o: np.minimum(econ.pi_z(product) * o.excess, product.value_usd)
    fee = econ.setpoint_fee_usd * (trig.fire != bool(pre))
    saving = (econ.cool_int_per_day(product) - econ.cool_std_per_day) / 24.0 * hours_std
    assert np.allclose(trig.cost - const.cost, spoil(trig) - spoil(const) + fee - saving)   # the cost identity


@pytest.mark.parametrize("n", [250, 1000, 4000])
def test_prop5_exact_tests_pass_a_failing_policy_at_most_five_percent_of_the_time(n):
    k = np.arange(n + 1)
    for p in (0.90, 0.94, 0.9499):                             # true on-time probability below the requirement
        passes = np.array([cp_lower(int(i), n) >= 0.95 for i in k])
        assert stats.binom.pmf(k, n, p)[passes].sum() <= 0.05 + 1e-12
    for b in (0.1001, 0.11, 0.15):                             # true breach probability above the limit
        passes = np.array([cp_upper(int(i), n) <= 0.10 for i in k])
        assert stats.binom.pmf(k, n, b)[passes].sum() <= 0.05 + 1e-12


def test_prop3_shippability_is_monotone_on_every_stored_corridor_cell():
    """The remark after Proposition 3: no violation on the 156,800 corridor-cells of the case study."""
    import glob
    from pathlib import Path

    import pandas as pd
    root = Path(__file__).resolve().parents[1] / "results" / "v2"
    files = sorted(glob.glob(str(root / "*" / "cells.csv.gz")))
    dims = ["Buffer", "Mode", "h", "po", "Corridor", "r", "Cap", "Deadline", "Freight_delta"]
    total = 0
    for f in files:
        d = pd.read_csv(f, dtype={"h": str})
        total += len(d)
        for axis, sign in (("h", -1), ("po", -1), ("r", -1), ("Cap", +1)):
            x = d[d.h.isin(["24", "48", "72", "120", "168"])].copy() if axis == "h" else d.copy()
            x["_a"] = x[axis].astype(float) * (-sign)      # ordered so that acceptability may only be lost
            others = [c for c in dims if c != axis]
            for col in ("Feasible", "Dir_Acceptable", "Hub_Acceptable"):
                regained = x.sort_values("_a").groupby(others)[col].apply(
                    lambda s: bool((np.diff(s.astype(int).to_numpy()) > 0).any()))
                assert not regained.any(), (f, axis, col)
    assert total == 156_800


def test_illustrations_quoted_with_the_propositions():
    """The worked numbers in the text: the wait example after Proposition 3 and the pass probabilities after Proposition 5."""
    from src.v2.generator import endogenous_misses
    p = DelayParams()
    short = np.array([p.mct - 100.0])                           # arrives 100 h too late to connect
    assert 60.0 * endogenous_misses(short, p, 60.0)[0] == 120.0     # sailings 60 h apart: two missed
    assert 100.0 * endogenous_misses(short, p, 100.0)[0] == 100.0   # sailings 100 h apart: one missed
    k = np.arange(1001)
    passes = np.array([cp_lower(int(i), 1000) >= 0.95 for i in k])
    prob = lambda t: stats.binom.pmf(k, 1000, t)[passes].sum()   # noqa: E731
    assert round(prob(0.94), 3) == 0.001 and round(prob(0.945), 3) == 0.008


@pytest.mark.parametrize("wait,share_max", [(24.0, 0.031), (48.0, 0.006), (168.0, 0.0)])
def test_prop2_transit_formula_in_the_scenario_generator(wait, share_max):
    """Equation (4) with the drawn departure deviation, its condition, and the excess when the condition fails."""
    p = DelayParams(headway_rule="fixed", headway=wait, origin_headway=wait,
                    origin_roll_p_normal=0.10, origin_roll_p_congested=0.21)
    draw = network_draw(p, SEED, N)
    for cid in ("C1", "C2", "C3", "C4", "C5"):
        for s in corridor_samples(cid, p, SEED, draw).values():
            m = s.model
            if not m.is_hub:
                continue
            delta = draw.components[f"dep:{m.spec.legs[1]}"]                 # departure deviation as drawn
            S, B = m.signal_of(s.X), p.buffer_for(m.spec.hub)
            Mh, Mo = s.X[:, m.m_index], s.X[:, m.mo_index]
            rhs = m.nominal_total() + wait * (Mo + Mh) + delta + s.X[:, 3] + s.X[:, 4]
            T = m.hours(s.X).sum(axis=1)
            holds = B + delta - S + 2 * wait >= m.mct                        # the condition of the proposition
            assert np.allclose(T[holds], rhs[holds])
            short = m.mct - (B + delta - S + 2 * wait)
            assert np.allclose((T - rhs)[~holds], short[~holds]) and np.all(short[~holds] > 0)
            assert (~holds).mean() <= share_max
