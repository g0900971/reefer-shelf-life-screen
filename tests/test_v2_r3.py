"""Revision-r3 defect fixes: cache keys, defaults = calibration, leg table under the guard,
labels, non-anticipative trigger timing, route-own deadline, hub freight, and the vectorised
map scorer."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.v2 import jobs, network as nw, setups
from src.v2 import sources as src
from src.v2.calibration import DelayParams
from src.v2.instance import RoleSizes, build_corridor, corridor_by_id, draw_roles
from src.v2.policy import DIRECT_TRIGGER, INT, STD, Policy, Trigger, es_alpha, evaluate, reveal_offset
from src.v2.products import Economics, dragon_fruit
from src.v2.r2 import corridor_samples, min_allowance, network_draw, policy_of
from src.v2.r3 import deadline_of, score, simulate
from tests.v2_fixtures import tiny_econ, tiny_hub_route, tiny_product


# ----------------------------------------------------------------------------- A1 cache keys
def _row(spec: dict) -> dict:
    return dict(value=spec["x"])


def test_job_cache_is_keyed_on_spec_calibration_and_code(tmp_path, monkeypatch):
    spec = dict(x=1, seed=1)
    jobs.run_jobs(_row, [spec], lambda s: "job", tmp_path, workers=1, log=lambda *a, **k: None)
    files = list(tmp_path.glob("job__*.json"))
    assert len(files) == 1 and setups.cache_tag(spec, setups.script_hash(_row)) in files[0].name
    # same spec: reused; changed run control: a NEW file, never the old rows
    jobs.run_jobs(_row, [spec], lambda s: "job", tmp_path, workers=1, log=lambda *a, **k: None)
    assert len(list(tmp_path.glob("job__*.json"))) == 1
    df = jobs.run_jobs(_row, [dict(spec, x=2)], lambda s: "job", tmp_path, workers=1, log=lambda *a, **k: None)
    assert len(list(tmp_path.glob("job__*.json"))) == 2 and df.value.tolist() == [2]
    t0 = setups.cache_tag(spec)
    monkeypatch.setattr(setups, "calibration_hash", lambda path=None: "other")
    assert setups.cache_tag(spec) != t0
    monkeypatch.undo()
    setups.code_hash.cache_clear()
    monkeypatch.setattr(setups, "code_hash", lambda: "othercode")
    assert setups.cache_tag(spec) != t0


def test_run_jobs_verifies_every_spec(tmp_path):
    bad = setups.spec_of(corridor="C1", ratio=0.86)
    with pytest.raises(setups.CalibrationMismatch):
        jobs.run_jobs(_row, [dict(bad, x=1)], lambda s: "j", tmp_path, workers=1, declared=(), labels=("x",))
    with pytest.raises(setups.CalibrationMismatch, match="unknown spec keys"):
        setups.verify_spec(setups.spec_of(roll_prob=0.5))


# ----------------------------------------------------------------------------- A2 defaults
def test_dataclass_defaults_equal_the_calibration_file():
    cal = setups.load_calibration()
    rendered = setups._as_csv_strings(setups.calibration_frame(DelayParams(), Economics(), dragon_fruit()))
    bad = {k: (cal.get(k), v) for k, v in rendered.items() if k not in cal or not setups._same(cal[k], v)}
    assert not bad, bad
    assert DelayParams() == setups.delay_params_from_calibration(cal)
    assert setups.make_econ(setups.BASE) == Economics(allowance_max_steps=setups.BASE["allow_max"])


def test_banana_shelf_life_cannot_be_varied():
    with pytest.raises(ValueError):
        setups.make_product(setups.spec_of(product="banana", shelf_life_days=25.0))


# ----------------------------------------------------------------------------- A3 legs under the guard
def test_leg_table_is_in_the_calibration_and_guarded(monkeypatch):
    cal = setups.load_calibration()
    for leg_id, leg in nw.LEGS.items():
        assert int(cal[f"leg.{leg_id}.services_same_carrier"]) == leg.services_same
        assert int(cal[f"leg.{leg_id}.services_all"]) == leg.services_all
        assert 1 <= leg.services_same <= leg.services_all and leg.services_note
    assert "AMBIGUOUS" in nw.LEGS["CLI-BUS"].services_note
    monkeypatch.setitem(nw.LEGS, "HKG-BUS", replace(nw.LEGS["HKG-BUS"], services_same=1))
    with pytest.raises(setups.CalibrationMismatch, match="HKG-BUS.services_same"):
        setups.verify_spec(setups.BASE)
    monkeypatch.setitem(nw.LEGS, "HKG-BUS", nw.LEGS["HKG-BUS"])
    monkeypatch.undo()
    monkeypatch.setitem(nw.LEGS, "CLI-TYO", replace(nw.LEGS["CLI-TYO"], published_transit_h=120.0))
    with pytest.raises(setups.CalibrationMismatch, match="CLI-TYO"):
        setups.verify_spec(setups.BASE)


# ----------------------------------------------------------------------------- A4 labels
def test_assumed_labels():
    df = pd.read_csv(setups.CALIBRATION_CSV, dtype=str, keep_default_na=False).set_index("Parameter")
    for row in ("delay.headway_rule", "econ.freight_usd", "econ.beta", "delay.dest_dwell_planned",
                "dragon_fruit.shelf_life_L", "network.port_call_h", "leg.HKG-BUS.services_same_carrier"):
        assert df.loc[row, "Assumed"] == "True", row
    # every row whose source mentions ASSUMED / UNVERIFIED / derived is flagged
    flagged = df.Source.map(src.is_assumed)
    assert (df.Assumed[flagged] == "True").all()
    assert src.is_assumed("x; ASSUMED: y") and src.is_assumed("value [D]") and not src.is_assumed(src.net(1))


# ----------------------------------------------------------------------------- A5 trigger timing
def _hub_x(dwell0_target: float, M: int, route) -> np.ndarray:
    # coordinates (o, f, dep, on, d, M); dwell0 = h0_hub + dep - (o + f)
    dep = dwell0_target - route.h0[route.hub_stage]
    return np.array([[0.0, 0.0, dep, 0.0, 0.0, float(M)]])


def test_non_anticipative_miss_trigger_cools_only_after_the_roll_is_revealed():
    route = tiny_hub_route(headway=24.0, mct=4.0)
    product = tiny_product(ratio=0.5)
    na, cv = tiny_econ(trigger_timing="non_anticipative"), tiny_econ(trigger_timing="clairvoyant")
    miss = Policy("toy-hub", STD, Trigger("miss", 1e9, True), 0)
    # exogenous roll: connection was feasible (dwell0 = 12 >= MCT 4) but M = 1
    X = _hub_x(12.0, 1, route)
    o_na, o_cv = evaluate(route, miss, X, product, na), evaluate(route, miss, X, product, cv)
    assert reveal_offset(route, miss.trigger, X, np.array([True]))[0] == pytest.approx(12.0)
    assert o_na.z[0] - o_cv.z[0] == pytest.approx(12.0 * (1.0 - 0.5))
    assert o_na.cost[0] - o_cv.cost[0] == pytest.approx(
        12.0 * (na.cool_std_per_day - na.cool_int_per_day(product)) / 24.0)
    # one setpoint change -> exactly one fee in both timings
    base = evaluate(route, Policy("toy-hub", STD, Trigger("never", 1e9, False), 0), X, product, na)
    intensive_hours = route.hours(X)[0, 2:].sum() - 12.0          # post-hub hours after the reveal
    extra_rate = (na.cool_int_per_day(product) - na.cool_std_per_day) / 24.0
    assert o_na.cost[0] - base.cost[0] == pytest.approx(na.setpoint_fee_usd + intensive_hours * extra_rate)
    # endogenous miss (dwell0 = 2 < MCT): revealed when the booked vessel departs, 2 h after arrival
    Xe = _hub_x(2.0, 1, route)
    assert evaluate(route, miss, Xe, product, na).z[0] - evaluate(route, miss, Xe, product, cv).z[0] == \
        pytest.approx(2.0 * (1.0 - 0.5))
    # feeder arrived after the booked vessel left (dwell0 < 0): known on arrival
    Xl = _hub_x(-5.0, 1, route)
    assert evaluate(route, miss, Xl, product, na).z[0] == pytest.approx(evaluate(route, miss, Xl, product, cv).z[0])
    # delay trigger: known on arrival
    trig = Trigger("delay_or_miss", -1.0, True)
    Xd = _hub_x(12.0, 1, route)
    Xd[0, 0] = 1.0
    Xd[0, 2] += 1.0
    assert evaluate(route, Policy("toy-hub", STD, trig, 0), Xd, product, na).z[0] == pytest.approx(
        evaluate(route, Policy("toy-hub", STD, trig, 0), Xd, product, cv).z[0])
    assert Economics().trigger_timing == "non_anticipative"


# ----------------------------------------------------------------------------- A7 deadlines, freight
def test_route_own_deadline_and_per_route_promise():
    p = DelayParams()
    roles = draw_roles(p, 5, RoleSizes(n_train=30, n_fold=20, n_test=20, n_truth=300))
    ci = build_corridor(corridor_by_id("C5"), p, roles, 5, deadline_rule="route_own", deadline_slack_h=72.0)
    assert np.isnan(ci.deadline)
    for rid, rd in ci.routes.items():
        assert ci.deadline_of(rid) == pytest.approx(rd.model.nominal_total() + 72.0)
    cb = build_corridor(corridor_by_id("C5"), p, roles, 5, deadline_rule="contract")
    assert len({cb.deadline_of(r) for r in cb.routes}) == 1
    with pytest.raises(ValueError):
        Economics(deadline_rule="p95")


def test_hub_freight_delta_enters_cost_only():
    route = tiny_hub_route()
    product = tiny_product()
    X = _hub_x(12.0, 0, route)
    pol = Policy("toy-hub", STD, Trigger("never", 1e9, False), 0)
    a = evaluate(route, pol, X, product, tiny_econ())
    b = evaluate(route, pol, X, product, tiny_econ(hub_freight_delta_usd=-300.0))
    assert b.cost[0] - a.cost[0] == pytest.approx(-300.0) and b.z[0] == a.z[0]


# ----------------------------------------------------------------------------- r3 scorer = evaluate
def test_map_scorer_matches_direct_evaluation():
    params, econ = DelayParams(), Economics()
    product = dragon_fruit()
    draw = network_draw(params, 3, 20_000)
    samples = corridor_samples("C5", params, 3, draw)
    sims = simulate(samples, product, econ, (0.73, 1.0))
    for sim in sims:
        s = samples[sim.route]
        pol = policy_of(s.model, sim.cooling)
        for cap in (288.0, 432.0):
            prod = replace(product, ratio=sim.r, remaining_days=(product.shelf_life_h - cap) / 24.0)
            o = evaluate(s.model, pol, s.X, prod, econ)
            for rule in ("buyer", "route_own"):
                D = deadline_of(rule, "C5", sim, params, 72.0)
                got = score(sim, cap, D, prod, econ, 0.0)
                assert got["Breach"] == pytest.approx(float((o.excess > 0).mean()))
                assert got["ES"] == pytest.approx(es_alpha(o.excess, econ.alpha))
                m = min_allowance(o.elapsed, D, econ)
                assert (np.isnan(got["Allow_h"]) and m is None) or got["Allow_h"] == 12.0 * m
                if m is not None:
                    assert got["Cost"] == pytest.approx(float(o.cost.mean()) + econ.allowance_price_per_step * m)


# ----------------------------------------------------------------------------- r4 guard / cache / buffer
def test_cache_tag_includes_the_experiment_script():
    spec = dict(x=1)
    assert setups.cache_tag(spec, "scriptA") != setups.cache_tag(spec, "scriptB")
    assert setups.script_hash(_row) == setups.script_hash(test_assumed_labels)   # same file -> same hash
    assert setups.script_hash(_row) != setups.script_hash(setups.cache_tag)


@pytest.mark.parametrize("mutate,match", [
    (lambda mp: mp.setitem(nw.PORTS, "HKG", replace(nw.PORTS["HKG"], region="SEA")), "port.HKG"),
    (lambda mp: mp.setattr(nw, "HUBS", ("HKG", "KHH")), "network.hubs"),
    (lambda mp: mp.setattr(nw, "WEEK_H", 160.0), "network.week_h"),
    (lambda mp: mp.setitem(nw.LEGS, "CLI-TYO", replace(nw.LEGS["CLI-TYO"], intermediate_calls=("DAD",))),
     "CLI-TYO.intermediate_calls"),
])
def test_guard_covers_ports_hubs_calls_and_week(monkeypatch, mutate, match):
    mutate(monkeypatch)
    with pytest.raises(setups.CalibrationMismatch, match=match):
        setups.verify_spec(setups.BASE)


def test_ratio_is_not_rounded_by_the_guard():
    with pytest.raises(setups.CalibrationMismatch, match="ratio"):
        setups.verify_spec(setups.spec_of(ratio=0.73004))


def test_hub_specific_buffer():
    p = DelayParams(hub_buffer_by_hub=(("KHH", 144.0),))
    assert p.buffer_for("KHH") == 144.0 and p.buffer_for("HKG") == p.hub_buffer
    spec = next(s for s in nw.candidate_routes(corridor_by_id("C5")) if s.hub == "KHH")
    from src.v2.routes import build_route_model
    assert build_route_model(spec, p).h0[2] == 144.0
    with pytest.raises(ValueError):
        DelayParams(hub_buffer_by_hub=(("KHH", 10.0),))
