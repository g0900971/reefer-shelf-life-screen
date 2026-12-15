"""Revision-r2 parameters: origin rolls, re-protection delay, contract deadline, ratio > 1,
shelf life, and the configuration-equals-calibration guard."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.v2 import setups
from src.v2.calibration import DelayParams
from src.v2.generator import (draw_network, endogenous_misses, origin_misses, role_rng,
                              route_coordinates, calibrate_roll)
from src.v2.instance import build_corridor, contract_deadline, corridor_by_id, draw_roles, RoleSizes
from src.v2.network import LEGS, WEEK_H, candidate_routes
from src.v2.products import Economics, dragon_fruit
from src.v2.routes import build_route_model, build_support, hub_headway, origin_headway


def fake_searoute(a: str, b: str) -> float:
    return 1000.0


SUBMITTED = dict(headway_rule="fixed", origin_roll=False, origin_roll_p_normal=0.0, origin_roll_p_congested=0.0)


def _spec(corridor: str, hub: bool):
    return next(s for s in candidate_routes(corridor_by_id(corridor), searoute_fn=fake_searoute)
                if (s.hub is not None) == hub)


# ----------------------------------------------------------------------------- defaults unchanged
def test_submitted_structure_still_available():
    p = DelayParams(**SUBMITTED)
    assert Economics(deadline_rule="training_p75").deadline_rule == "training_p75"
    d = build_route_model(_spec("C2", False), p, fake_searoute)
    h = build_route_model(_spec("C2", True), p, fake_searoute)
    assert d.n_coords == 3 and h.n_coords == 6 and d.mo_index is None and h.headway == 168.0
    draw = draw_network(50, role_rng(1, "truth"), p)
    assert not any(k.startswith("oroll:") for k in draw.components)


def test_origin_roll_draw_keeps_common_random_numbers():
    p0 = DelayParams(**SUBMITTED)
    p1 = DelayParams(origin_roll=True, origin_roll_p_normal=0.1, origin_roll_p_congested=0.2)
    a = draw_network(500, role_rng(3, "truth"), p0)
    b = draw_network(500, role_rng(3, "truth"), p1)
    for k, v in a.components.items():
        np.testing.assert_array_equal(v, b.components[k])
    assert {k for k in b.components if k.startswith("oroll:")} == {
        f"oroll:{k}" for k, v in LEGS.items() if v.origin in ("CLI", "HPH")}


# ----------------------------------------------------------------------------- origin roll distribution
def test_origin_miss_distribution():
    rng = np.random.default_rng(0)
    n = 400_000
    p = DelayParams(origin_roll=True, origin_roll_p_normal=0.10, origin_roll_p_congested=0.30,
                    extra_roll_normal=0.2, extra_roll_congested=0.4)
    for cong, p1, b in ((False, 0.10, 0.2), (True, 0.30, 0.4)):
        m = origin_misses(rng.random(n), rng.random(n), np.full(n, cong), p)
        assert set(np.unique(m)) <= {0, 1, 2}
        assert np.mean(m >= 1) == pytest.approx(p1, abs=3e-3)
        assert np.mean(m == 2) == pytest.approx(p1 * b, abs=3e-3)
    zero = DelayParams(origin_roll=True, origin_roll_p_normal=0.0, origin_roll_p_congested=0.0)
    assert origin_misses(rng.random(100), rng.random(100), np.ones(100, bool), zero).sum() == 0


def test_origin_roll_validation():
    with pytest.raises(ValueError):
        DelayParams(origin_roll=False, origin_roll_p_normal=0.1)            # probabilities need the flag
    with pytest.raises(ValueError):
        DelayParams(origin_roll=True, origin_roll_p_congested=1.5)
    with pytest.raises(ValueError):
        DelayParams(headway_rule="weekly")
    with pytest.raises(ValueError):
        DelayParams(headway=0.0)


def test_origin_roll_shifts_origin_dwell_on_every_route():
    p = DelayParams(origin_roll=True, origin_roll_p_normal=0.3, origin_roll_p_congested=0.5, origin_headway=100.0,
                    headway_rule="fixed")
    draw = draw_network(20_000, role_rng(5, "truth"), p)
    for hub in (False, True):
        spec = _spec("C4", hub)
        m = build_route_model(spec, p, fake_searoute)
        assert m.coord_names[-1] == "M_o" and m.mo_index == m.n_coords - 1 and m.signal[m.mo_index] == 0
        rolls = calibrate_roll(m, p, 5, n=5_000) if hub else None
        X = route_coordinates(m, draw, p, rolls)
        H = m.hours(X)
        mo = X[:, m.mo_index]
        np.testing.assert_allclose(H[:, 0], m.h0[0] + X[:, 0] + 100.0 * mo)
        assert 0.3 < np.mean(mo >= 1) < 0.5
        # the hub connection is unaffected by an origin roll (re-booked through)
        if hub:
            p_no = replace(p, origin_roll=False, origin_roll_p_normal=0.0, origin_roll_p_congested=0.0)
            m0 = build_route_model(spec, p_no, fake_searoute)
            X0 = route_coordinates(m0, draw, p_no, rolls)
            np.testing.assert_array_equal(X0, X[:, :-1])
        sup = build_support(m, [X], p)
        assert sup.lo[m.mo_index] == 0 and sup.hi[m.mo_index] == p.max_missed
        assert m.missed_any(X).mean() >= np.mean(mo >= 1)


# ----------------------------------------------------------------------------- h_wait
def test_per_leg_reprotection_rule():
    assert LEGS["HKG-BUS"].reprotection_hours("same") == WEEK_H / 4 == 42.0
    assert LEGS["KHH-TYO"].reprotection_hours("same") == 168.0 and LEGS["KHH-TYO"].reprotection_hours("all") == 84.0
    assert LEGS["CLI-BUS"].reprotection_hours("same") == 168.0 and LEGS["CLI-BUS"].reprotection_hours("all") == 84.0
    assert LEGS["CLI-TYO"].reprotection_hours("same") == 168.0   # JID excluded (10 d vs 7 d)
    assert LEGS["CLI-SHA"].reprotection_hours("all") == 168.0
    with pytest.raises(ValueError):
        LEGS["CLI-SHA"].reprotection_hours("weekly")
    per = DelayParams(headway_rule="per_leg_all")
    fixed = DelayParams(headway=48.0, origin_headway=72.0, headway_rule="fixed")
    hub = _spec("C2", True)
    assert hub_headway(hub, per) == 42.0 and hub_headway(hub, fixed) == 48.0
    assert origin_headway(_spec("C2", False), per) == 84.0 and origin_headway(hub, fixed) == 72.0
    assert origin_headway(_spec("C2", False), DelayParams(headway_rule="per_leg_same")) == 168.0
    m = build_route_model(hub, per, fake_searoute)
    assert m.headway == 42.0 and m.A[m.hub_stage, m.m_index] == 42.0 and m.weights[m.m_index] == 42.0
    with pytest.raises(ValueError):
        hub_headway(_spec("C2", False), per)


def test_hwait_enters_hub_dwell_and_endogenous_count():
    p = DelayParams(hub_buffer=60, mct=24, max_missed=2)
    d0 = np.array([30.0, 10.0, -20.0, -60.0])
    np.testing.assert_array_equal(endogenous_misses(d0, p, headway=168.0), [0, 1, 1, 1])
    np.testing.assert_array_equal(endogenous_misses(d0, p, headway=24.0), [0, 1, 2, 2])
    np.testing.assert_array_equal(endogenous_misses(d0, p), endogenous_misses(d0, p, headway=168.0))
    for h in (24.0, 168.0):
        q = DelayParams(headway=h, headway_rule="fixed")
        m = build_route_model(_spec("C1", True), q, fake_searoute)
        draw = draw_network(5_000, role_rng(2, "truth"), q)
        X = route_coordinates(m, draw, q, calibrate_roll(m, q, 2, n=5_000))
        dwell = m.hours(X)[:, m.hub_stage]
        assert dwell.min() >= q.mct - 1e-9
        np.testing.assert_allclose(dwell - m.dwell0(X), h * X[:, m.m_index])


# ----------------------------------------------------------------------------- deadline rule
def test_contract_deadline_is_route_set_and_draw_independent():
    p = DelayParams()
    corr = corridor_by_id("C3")
    d = build_route_model(_spec("C3", False), p)
    assert contract_deadline(corr, p, 72.0) == pytest.approx(d.nominal_total() + 72.0)
    assert contract_deadline(corr, p, 120.0) - contract_deadline(corr, p, 48.0) == pytest.approx(72.0)
    r1 = draw_roles(p, 11, RoleSizes(n_train=30, n_fold=20, n_test=20, n_truth=200))
    r2 = draw_roles(p, 11, RoleSizes(n_train=30, n_fold=20, n_test=20, n_truth=200), replicate=3)
    kw = dict(deadline_rule="contract", deadline_slack_h=72.0)
    a = build_corridor(corr, p, r1, 11, **kw)
    b = build_corridor(corr, p, r2, 11, **kw)
    c = build_corridor(corr, p, r1, 11, route_set="hub_only", **kw)
    assert a.deadline == b.deadline == c.deadline == pytest.approx(d.nominal_total() + 72.0)
    old_all = build_corridor(corr, p, r1, 11, deadline_rule="training_p75").deadline
    old_hub = build_corridor(corr, p, r1, 11, route_set="hub_only", deadline_rule="training_p75").deadline
    assert old_all != old_hub            # the submitted rule moves with the route set
    with pytest.raises(ValueError):
        Economics(deadline_rule="p90")
    with pytest.raises(ValueError):
        build_corridor(corr, p, r1, 11, deadline_rule="p90")


# ----------------------------------------------------------------------------- products
def test_ratio_above_one_and_shelf_life():
    p = dragon_fruit(ratio=1.10, remaining_days=7.0, shelf_life_days=21.0)
    assert p.ratio == 1.10 and p.cap_h == pytest.approx(21 * 24 - 7 * 24)
    assert dragon_fruit().shelf_life_h == 720.0
    with pytest.raises(ValueError):
        dragon_fruit(ratio=0.0)
    with pytest.raises(ValueError):
        dragon_fruit(remaining_days=30.0, shelf_life_days=30.0)


# ----------------------------------------------------------------------------- config == calibration
def test_base_equals_calibration_file():
    setups.assert_base_matches_calibration()
    cal = setups.load_calibration()
    assert setups.BASE["roll_mode"] == cal["delay.roll_mode"]
    assert setups.BASE["deadline_rule"] == cal["econ.deadline_rule"]
    # the file round-trips: rendering the base objects reproduces it value by value
    res = setups.resolved_table(setups.BASE)
    assert all(setups._same(cal[k], v) for k, v in res.items())


def test_undeclared_override_fails_loudly():
    other = "exogenous_literal" if setups.BASE["roll_mode"] == "calibrated_total" else "calibrated_total"
    spec = setups.spec_of(roll_mode=other)
    with pytest.raises(setups.CalibrationMismatch, match="delay.roll_mode"):
        setups.verify_spec(spec)
    diff = setups.verify_spec(spec, declared=("roll_mode",))
    assert set(diff) == {"delay.roll_mode"}
    with pytest.raises(setups.CalibrationMismatch):
        setups.verify_spec(setups.spec_of(ratio=0.86), declared=("roll_mode",))
    with pytest.raises(setups.CalibrationMismatch):
        setups.verify_spec(spec, declared=("not_a_parameter",))


def test_guard_detects_a_tampered_file(tmp_path):
    df = pd.read_csv(setups.CALIBRATION_CSV, dtype=str, keep_default_na=False)
    df.loc[df.Parameter == "delay.mct", "Value"] = "30.0"
    path = tmp_path / "calibration.csv"
    df.to_csv(path, index=False)
    with pytest.raises(setups.CalibrationMismatch, match="delay.mct"):
        setups.verify_spec(setups.BASE, path=path)
    df = df[df.Parameter != "delay.origin_roll"]
    df.to_csv(path, index=False)
    with pytest.raises(setups.CalibrationMismatch, match="missing"):
        setups.delay_params_from_calibration(setups.load_calibration(path))


def test_write_run_config_logs_and_checks(tmp_path):
    cfg = setups.write_run_config(tmp_path, [setups.spec_of(ratio=1.0)], declared=("ratio",))
    assert (tmp_path / "run_config.json").exists()
    assert cfg["calibration_sha256"] == setups.calibration_hash() and cfg["override_values"]
    with pytest.raises(setups.CalibrationMismatch):
        setups.write_run_config(tmp_path, [setups.spec_of(ratio=1.0)])
