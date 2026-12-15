"""Instance-v2 network, products, calibration table and gates."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2 import network as nw
from src.v2 import sources as src
from src.v2.calibration import DelayParams, calibration_table
from src.v2.gates import cp_lower, cp_upper, es_bootstrap_ucb
from src.v2.products import RATIO_SCENARIOS, Economics, banana, dragon_fruit, product_table


def fake_searoute(a: str, b: str) -> float:
    return {("HPH", "HKG"): 538.7, ("HKG", "BUS"): 1242.0}.get((a, b), 1000.0)


def test_route_rule_excludes_backhaul_singapore_and_keeps_direct():
    table = nw.route_table()
    assert not table[table.Option == "via SIN"].Included.any()
    assert table[table.Option == "direct"].Included.all()
    counts = {c.corridor_id: len(nw.candidate_routes(c)) for c in nw.CORRIDORS}
    assert counts == {"C1": 2, "C2": 2, "C3": 2, "C4": 2, "C5": 3}


def test_known_disagreeing_pairs_use_pub151():
    for a, b in [("HPH", "HKG"), ("HKG", "BUS")]:
        rec = nw.distance(a, b, fake_searoute)
        assert rec.flagged and rec.used_nm == nw.P151[(a, b)][0]
    sec = nw.distance("KHH", "BUS", fake_searoute)
    assert sec.used_nm == 1000.0          # SEC-only sheet value: searoute is used


def test_published_transit_preferred():
    hours, source = nw.LEGS["HKG-BUS"].nominal_hours(fake_searoute)
    assert hours == 120.0 and "L145" in source
    hours, _ = nw.LEGS["CLI-HKG"].nominal_hours(fake_searoute)
    assert hours == pytest.approx(917 / 14 + 19.2)


def test_products():
    df = dragon_fruit()
    assert df.t_int_c >= df.t_floor_c and df.ratio == RATIO_SCENARIOS["base"] == 0.73
    assert df.cap_h == pytest.approx(30 * 24 - 14 * 24)
    assert set(RATIO_SCENARIOS.values()) == {0.60, 0.73, 0.86}
    b = banana()
    assert b.ratio == pytest.approx(0.9399, abs=1e-4)
    assert b.shelf_life_h / 24 == pytest.approx(29.97, abs=0.01)
    with pytest.raises(ValueError):
        type(df)(**{**df.__dict__, "t_int_c": 4.0})


def test_every_parameter_is_sourced():
    params_table = calibration_table(DelayParams())
    assert params_table.Source.str.len().gt(0).all()
    rows = product_table(dragon_fruit(), Economics())
    assert all(r["Source"] for r in rows)
    assert src.is_assumed(src.assumed("x")) and not src.is_assumed(src.net(1))


def test_binomial_bounds_and_bootstrap():
    assert cp_lower(0, 10) == 0.0 and cp_upper(10, 10) == 1.0
    assert cp_lower(960, 1000) < 0.96 < cp_upper(960, 1000)
    assert cp_upper(84, 1000) < 0.10 < cp_upper(90, 1000)
    rng = np.random.default_rng(0)
    exc = np.r_[np.zeros(900), np.linspace(1, 10, 100)]
    ucb = es_bootstrap_ucb(exc, 500, rng, alpha=0.9)
    assert ucb >= exc[exc > 0].mean() - 1e-9
    assert es_bootstrap_ucb(np.zeros(100), 100, rng, alpha=0.9) == 0.0
