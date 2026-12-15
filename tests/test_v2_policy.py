"""Instance-v2 policy evaluation: trigger logic with M, direct routes, losses, catalog."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2.policy import (DIRECT_TRIGGER, INT, STD, Policy, Trigger, es_alpha, evaluate, fire,
                           second_stage, trigger_catalog)
from tests.v2_fixtures import (tiny_direct_route, tiny_direct_support, tiny_econ, tiny_hub_route,
                               tiny_hub_support, tiny_product)


def _x(o, f, dep, on, d, m):
    return np.array([o, f, dep, on, d, m], float)


def test_trigger_fires_on_delay_or_miss():
    route = tiny_hub_route()
    X = np.vstack([_x(1, 1, 0, 0, 0, 0),     # S = 2  <= tau, no miss  -> std
                   _x(2, 2, 0, 0, 0, 0),     # S = 4  >  tau           -> int
                   _x(0, 0, 0, 0, 0, 1),     # miss                    -> int
                   _x(1.5, 1.5, 0, 0, 0, 0)])  # S = tau exactly (strict) -> std
    trig = Trigger("delay_or_miss", 3.0, True)
    assert fire(route, trig, X).tolist() == [False, True, True, False]
    assert fire(route, Trigger("miss", 1e9, True), X).tolist() == [False, False, True, False]
    assert fire(route, Trigger("never", 1e9, False), X).tolist() == [False] * 4
    assert fire(route, Trigger("always", -1e9, True), X).tolist() == [True] * 4


def test_direct_route_has_no_hub_action():
    route, product, econ = tiny_direct_route(), tiny_product(), tiny_econ()
    X = np.array([[1.0, 2.0, 3.0]])
    assert not fire(route, DIRECT_TRIGGER, X).any()
    for u in (STD, INT):
        o = evaluate(route, Policy("toy-direct", u, DIRECT_TRIGGER, 0), X, product, econ)
        hours = 10 + 1 + 60 + 2 + 10 + 3
        assert o.z[0] == pytest.approx(hours * (product.ratio if u else 1.0))
        loss = second_stage(route, X, u, np.array([1 - u]), product, econ)   # post action ignored
        assert loss.fee[0] == 0.0 and loss.z[0] == pytest.approx(o.z[0])


def test_second_stage_hand_computation():
    route, product, econ = tiny_hub_route(), tiny_product(cap_h=90.0, value=1000.0), tiny_econ(y_ref_h=5.0)
    x = _x(2, 3, 1, 4, 1, 0)                 # S = 5; hub dwell = 12 + 1 - 5 = 8
    H = np.array([12.0, 23.0, 8.0, 34.0, 11.0])
    loss = second_stage(route, x[None], STD, np.array([INT]), product, econ)
    assert np.allclose(loss.hours[0], H)
    z = 12 + 23 + product.ratio * (8 + 34 + 11)
    assert loss.z[0] == pytest.approx(z)
    cool = (econ.cool_std_per_day * 35 + econ.cool_int_per_day(product) * 53) / 24.0
    assert loss.cooling[0] == pytest.approx(cool)
    assert loss.fee[0] == econ.setpoint_fee_usd          # std -> int at the hub
    excess = max(z - 90.0, 0.0)
    assert loss.spoil[0] == pytest.approx(min(econ.pi_z(product) * excess, product.value_usd))
    # no setpoint change when pre and post agree
    assert second_stage(route, x[None], INT, np.array([INT]), product, econ).fee[0] == 0.0


def test_spoilage_is_capped_at_cargo_value():
    route, product, econ = tiny_direct_route(), tiny_product(cap_h=50.0, value=777.0), tiny_econ()
    loss = second_stage(route, np.array([[0.0, 30.0, 0.0]]), STD, np.array([STD]), product, econ)
    assert loss.excess[0] > econ.y_ref_h
    assert loss.spoil[0] == pytest.approx(777.0)


def test_late_feeder_that_connects_does_not_lengthen_the_voyage():
    route = tiny_hub_route()
    base = route.hours(_x(0, 0, 0, 0, 0, 0)[None]).sum()
    late = route.hours(_x(3, 4, 0, 0, 0, 0)[None]).sum()
    assert late == pytest.approx(base)
    rolled = route.hours(_x(3, 4, 0, 0, 0, 1)[None]).sum()
    assert rolled == pytest.approx(base + route.weights[route.m_index])


def test_allowance_changes_promise_not_physics():
    route, product, econ = tiny_hub_route(), tiny_product(), tiny_econ()
    X = np.vstack([_x(1, 2, 0, 1, 0, 0), _x(0, 0, 0, 0, 0, 1)])
    trig = Trigger("delay_or_miss", 2.0, True)
    a = evaluate(route, Policy("r", STD, trig, 0), X, product, econ)
    b = evaluate(route, Policy("r", STD, trig, 3), X, product, econ)
    assert np.array_equal(a.z, b.z) and np.array_equal(a.elapsed, b.elapsed)
    assert np.allclose(b.arrival, a.arrival - 36.0)
    assert np.allclose(b.cost - a.cost, 3 * econ.allowance_price_per_step)


def test_catalog_boundaries_are_support_relative_and_midgaps_change_behaviour():
    route, support = tiny_hub_route(), tiny_hub_support()
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-3, 5, 30), rng.uniform(-3, 6, 30), np.zeros(30), np.zeros(30),
                         np.zeros(30), (rng.random(30) < 0.2).astype(float)])
    cat = trigger_catalog(route, X, support)
    kinds = [t.kind for t in cat]
    assert kinds[:3] == ["never", "always", "miss"]
    s_lo, s_hi = support.signal_range(route)
    by = {t.kind: t for t in cat[:3]}
    assert by["always"].tau < s_lo and by["never"].tau > s_hi and by["miss"].tau > s_hi
    # constant behaviour holds on the whole support, not just on training data
    corners = np.array([[support.lo[0], support.lo[1], 0, 0, 0, 0], [support.hi[0], support.hi[1], 0, 0, 0, 0]])
    assert fire(route, by["always"], corners).all() and not fire(route, by["never"], corners).any()
    m0 = X[:, 5] < 0.5
    atoms = np.unique(np.round(route.signal_of(X[m0]), 9))
    mids = [t for t in cat if t.kind == "delay_or_miss"]
    assert len(mids) == len(atoms) - 1
    patterns = {tuple(fire(route, t, X)) for t in mids}
    patterns |= {tuple(fire(route, by["always"], X)), tuple(fire(route, by["miss"], X))}
    assert len(patterns) == len(atoms) + 1      # every training activation pattern exactly once
    assert trigger_catalog(tiny_direct_route(), X[:, :3], tiny_direct_support()) == [DIRECT_TRIGGER]


def test_es_alpha_values():
    y = np.arange(10, dtype=float)              # top 10% of 10 = largest value
    assert es_alpha(y, 0.9) == pytest.approx(9.0)
    y = np.arange(30, dtype=float)
    assert es_alpha(y, 0.9) == pytest.approx((29 + 28 + 27) / 3)
    eta = np.linspace(-5, 40, 9001)            # Rockafellar-Uryasev minimum agrees
    ru = np.min(eta[:, None] + np.maximum(y[None, :] - eta[:, None], 0).mean(axis=1, keepdims=True) / 0.1)
    assert ru == pytest.approx(es_alpha(y, 0.9), abs=1e-6)
