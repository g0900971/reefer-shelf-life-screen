"""Instance-v2 scenario generator: seed streams, regime dependence, M distribution."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.v2.calibration import DelayParams
from src.v2.generator import (ROLE_IDS, RollProbabilities, calibrate_roll, draw_network, endogenous_misses,
                              missed_sailings, role_rng, route_coordinates)
from src.v2.instance import RoleSizes, draw_roles
from src.v2.network import CORRIDORS, PORTS, candidate_routes
from src.v2.routes import build_route_model


def _fake_searoute(a: str, b: str) -> float:
    return 1000.0


@pytest.fixture(scope="module")
def hub_route():
    spec = next(r for r in candidate_routes(CORRIDORS[0]) if r.hub == "HKG")
    return build_route_model(spec, DelayParams())


def test_role_streams_are_distinct_and_reproducible():
    a1 = role_rng(5, "training").random(8)
    a2 = role_rng(5, "training").random(8)
    assert np.array_equal(a1, a2)
    seen = set()
    for role in ROLE_IDS:
        for idx in range(3):
            first = tuple(role_rng(5, role, idx).random(4).round(12))
            assert first not in seen
            seen.add(first)
    with pytest.raises(ValueError):
        role_rng(5, "nonexistent")


def test_roles_are_disjoint_fresh_draws(hub_route):
    params = DelayParams()
    roles = draw_roles(params, 123, RoleSizes(n_fold=200, n_test=300, n_truth=5000))
    rolls = RollProbabilities(0.15, 0.35)
    blocks = [roles.training, roles.support, *roles.screen, *roles.confirm, *roles.test, roles.truth]
    rows = [route_coordinates(hub_route, d, params, rolls) for d in blocks]
    keys = [set(map(tuple, np.round(r[:, :5], 9))) for r in rows]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not (keys[i] & keys[j]), f"roles {i} and {j} share a scenario row"


def test_training_is_normal_regime_and_mixed_share():
    params = DelayParams()
    roles = draw_roles(params, 9, RoleSizes(n_truth=50_000))
    assert not roles.training.regional_congested.any()
    assert all(not v.any() for v in roles.training.port_congested.values())
    share = roles.truth.regional_congested.mean()
    assert share == pytest.approx(params.p_congested, abs=0.01)


@pytest.mark.parametrize("coupling", [1.0, 0.5, 0.0])
def test_regime_dependence_structure(coupling):
    params = DelayParams(coupling=coupling)
    d = draw_network(200_000, np.random.default_rng(1), params, "mixed")
    a = d.port_congested["HKG"].astype(float)
    b = d.port_congested["BUS"].astype(float)
    assert a.mean() == pytest.approx(params.p_congested, abs=0.01)   # marginal preserved
    corr = np.corrcoef(a, b)[0, 1]
    assert corr == pytest.approx(coupling ** 2, abs=0.01)             # follow-the-regional-regime model
    if coupling == 1.0:
        assert all(np.array_equal(v, d.regional_congested) for v in d.port_congested.values())


def test_forced_regimes():
    params = DelayParams(coupling=0.0)
    d = draw_network(1000, np.random.default_rng(2), params, "congested")
    assert all(v.all() for v in d.port_congested.values())


def test_endogenous_misses_hand_values():
    params = DelayParams(hub_buffer=60, mct=24, headway=168, max_missed=2)
    dwell0 = np.array([60.0, 24.0, 23.9, -100.0, -144.0, -144.1, -400.0])
    assert endogenous_misses(dwell0, params).tolist() == [0, 0, 1, 1, 1, 2, 2]


@pytest.mark.parametrize("congested", [False, True])
def test_missed_sailing_distribution_matches_parameters(congested):
    """With no endogenous misses, P(M>=1) = p and P(M=2 | M>=1) = b."""
    params = DelayParams()
    n = 400_000
    rng = np.random.default_rng(4)
    probs = RollProbabilities(params.roll_p_normal, params.roll_p_congested)
    m = missed_sailings(np.full(n, 1e3), np.full(n, congested), rng.random(n), rng.random(n), probs, params)
    p = params.roll_target(congested)
    b = params.extra_roll(congested)
    assert (m >= 1).mean() == pytest.approx(p, abs=0.003)
    assert (m == 2).mean() / (m >= 1).mean() == pytest.approx(b, abs=0.01)
    assert m.max() <= params.max_missed


def test_calibrated_total_roll_hits_target_when_feasible(hub_route):
    params = DelayParams(roll_mode="calibrated_total")
    probs = calibrate_roll(hub_route, params, 77, n=100_000)
    assert probs.p_endo_normal < params.roll_p_normal
    d = draw_network(200_000, np.random.default_rng(8), params, "normal")
    X = route_coordinates(hub_route, d, params, probs)
    assert (X[:, 5] >= 1).mean() == pytest.approx(params.roll_p_normal, abs=0.004)
    lit_params = DelayParams(roll_mode="exogenous_literal")
    literal = calibrate_roll(hub_route, lit_params, 77, n=100_000)
    assert literal.p_exo_normal == lit_params.roll_p_normal


def test_hub_coordinates_respect_connection_coupling(hub_route):
    params = DelayParams()
    d = draw_network(50_000, np.random.default_rng(6), params, "mixed")
    X = route_coordinates(hub_route, d, params, RollProbabilities(0.15, 0.35))
    H = hub_route.hours(X)
    assert (H[:, hub_route.hub_stage] >= params.mct - 1e-9).all()
    assert set(np.unique(X[:, 5])) <= {0.0, 1.0, 2.0}
    # missed connections are more frequent under congestion (endogenous + exogenous)
    cong = d.port_congested["HKG"]
    assert (X[cong, 5] >= 1).mean() > (X[~cong, 5] >= 1).mean()


def test_shared_hub_queue_preserves_mean_and_reduces_endogenous_misses(hub_route):
    base = DelayParams(hub_wait_common=0.0)
    shared = DelayParams(hub_wait_common=0.8)
    n = 200_000
    a = draw_network(n, np.random.default_rng(3), base, "congested")
    b = draw_network(n, np.random.default_rng(3), shared, "congested")
    assert b.components["dep:HKG-BUS"].mean() == pytest.approx(a.components["dep:HKG-BUS"].mean(), abs=1.0)
    pa = calibrate_roll(hub_route, base, 5, n=60_000).p_endo_congested
    pb = calibrate_roll(hub_route, shared, 5, n=60_000).p_endo_congested
    assert pb < pa
