"""Short-list screen, replication streams, Pareto stress and gate-study helpers (instance v2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2.calibration import DelayParams
from src.v2.gate_study import (make_population, service_weights, shift_for_breach, shift_for_es, simulate,
                               weighted_es)
from src.v2.generator import draw_network, role_rng
from src.v2.instance import RoleSizes, build_corridor, corridor_by_id, draw_roles
from src.v2.policy import es_alpha
from src.v2.products import Economics, dragon_fruit
from src.v2.shortlist import cooling_name, cooling_policy, short_list, shortlist_screen

SIZES = RoleSizes(n_fold=100, n_test=100, n_truth=2_000)


@pytest.fixture(scope="module")
def corridor():
    params = DelayParams()
    roles = draw_roles(params, 11, SIZES)
    return build_corridor(corridor_by_id("C5"), params, roles, 11)


def test_replicate_zero_reproduces_stage1_streams_and_replicates_are_fresh():
    a = role_rng(3, "screen", 2).random(5)
    b = role_rng(3, "screen", 2, replicate=0).random(5)
    c = role_rng(3, "screen", 2, replicate=1).random(5)
    assert np.array_equal(a, b) and not np.allclose(a, c)
    p = DelayParams()
    r1 = draw_roles(p, 3, SIZES, replicate=1)
    r2 = draw_roles(p, 3, SIZES, replicate=2)
    assert not np.allclose(r1.training.components["orig:CLI"], r2.training.components["orig:CLI"])
    assert np.array_equal(r1.truth.components["orig:CLI"], r2.truth.components["orig:CLI"])   # one fixed truth


def test_pareto_stress_only_fattens_the_tail():
    base = draw_network(50_000, np.random.default_rng(0), DelayParams(), "mixed")
    heavy = draw_network(50_000, np.random.default_rng(0), DelayParams(pareto_share=0.2), "mixed")
    x, y = base.components["leg:HKG-BUS"], heavy.components["leg:HKG-BUS"]
    assert np.quantile(y, 0.999) > np.quantile(x, 0.999)
    # with the stress off, draws are identical to the default (stage-1 streams unchanged)
    off = draw_network(50_000, np.random.default_rng(0), DelayParams(pareto_share=0.0), "mixed")
    assert all(np.array_equal(off.components[k], base.components[k]) for k in base.components)


def test_short_list_composition(corridor):
    econ = Economics()
    pols = short_list(corridor, econ)
    n_direct = sum(not rd.model.is_hub for rd in corridor.routes.values())
    n_hub = len(corridor.routes) - n_direct
    assert len(pols) == (2 * n_direct + 3 * n_hub) * (econ.allowance_max_steps + 1)
    assert {cooling_name(p) for p in pols} == {"std", "int", "miss"}
    direct = next(rd for rd in corridor.routes.values() if not rd.model.is_hub)
    assert cooling_policy(direct, "miss", 0) is None


def test_shortlist_screen_respects_margin(corridor):
    product, econ = dragon_fruit(), Economics()
    loose = shortlist_screen(corridor, product, econ, margin=0.95, n_boot=200)
    strict = shortlist_screen(corridor, product, econ, margin=0.999, n_boot=200)
    assert strict.verdict == "reject" and strict.stage == "screen"
    if loose.stage != "screen":
        assert loose.record["Screen_service_lcb"] >= 0.95


def test_gate_study_populations_hit_targets():
    rng = np.random.default_rng(1)
    z = rng.gamma(4.0, 60.0, 20_000)
    late = rng.random(20_000) < 0.03
    cap = 384.0
    c = shift_for_breach(z, cap, 0.10)
    assert make_population("b", z, cap, late, 0.9, shift=c).true_breach == pytest.approx(0.10, abs=1e-3)
    c = shift_for_es(z, cap, 24.0, 0.9)
    assert make_population("e", z, cap, late, 0.9, shift=c).true_es == pytest.approx(24.0, abs=1e-3)
    pop = make_population("s", z, cap, late, 0.9, weights=service_weights(late, 0.95))
    assert pop.true_service == pytest.approx(0.95, abs=1e-9)
    exc = np.maximum(z - cap, 0)
    assert weighted_es(exc, np.ones_like(exc), 0.9) == pytest.approx(es_alpha(exc, 0.9), rel=1e-6)


def test_pooled_service_gate_size_is_at_most_nominal():
    rng = np.random.default_rng(2)
    late = rng.random(50_000) < 0.05
    z = np.zeros(50_000)
    pop = make_population("s", z, 1.0, late, 0.9, weights=service_weights(late, 0.95))
    res = simulate(pop, gamma=1.0, beta=0.1, service=0.95, alpha=0.9, n_sim=2000, n_boot=50, seed=4)
    assert res["pool_service"] <= 0.065
