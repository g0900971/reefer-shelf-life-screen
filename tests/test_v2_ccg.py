"""Robust-satisficing CCG on a tiny instance, checked against brute-force suprema."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2.ccg import RouteTriggerCCG
from src.v2.policy import INT, STD, Trigger, fire, first_stage_cost
from src.v2.separation import regions_for
from tests.test_v2_separation import brute_force_sup
from tests.v2_fixtures import tiny_econ, tiny_hub_route, tiny_hub_support, tiny_product

gp = pytest.importorskip("gurobipy")


@pytest.fixture(scope="module")
def env():
    from src.v2.gurobi_env import start_env
    e = start_env(output_flag=0)
    yield e
    e.dispose()


def _train(route, support, n=8, seed=5):
    rng = np.random.default_rng(seed)
    X = []
    while len(X) < n:
        x = rng.uniform(support.lo * 0.4, support.hi * 0.4)
        x[5] = float(rng.random() < 0.2)
        x[5] = max(x[5], route.endogenous_misses(x[None])[0])
        if route.h0[2] + route.A[2] @ x >= route.mct:
            X.append(x)
    return np.array(X)


def _envelopes(route, trig, X, support, product, econ, u, steps, k, lam, eta):
    """Exact certificate quantities by brute force at the master's (u, k, lam, eta)."""
    regs = regions_for(route, trig, support)
    cost = np.mean([max(brute_force_sup(route, r, "cost", u, x, support, product, econ, k) for r in regs) for x in X])
    qual = np.sum([max(brute_force_sup(route, r, "quality", u, x, support, product, econ, lam, eta)
                       for r in regs) for x in X])
    return first_stage_cost(steps, econ) + cost, eta + qual / ((1 - econ.alpha) * len(X))


@pytest.mark.parametrize("metric", ["total", "exogenous_roll"])
@pytest.mark.parametrize("cap", [150.0, 105.0])
@pytest.mark.parametrize("trigger", [Trigger("delay_or_miss", 2.0, True), Trigger("always", -1e3, True)])
def test_ccg_certificate_matches_brute_force_and_is_minimal(env, trigger, cap, metric):
    route, support, product, econ = tiny_hub_route(metric=metric), tiny_hub_support(), tiny_product(cap_h=cap), tiny_econ(gamma_h=6.0)
    X = _train(route, support)
    eng = RouteTriggerCCG(env, route, trigger, X, support, product, econ, m_min=0)
    emp = min(eng.empirical(u, 0)[0] for u in (STD, INT))
    target = emp * 1.3
    res = eng.solve(target)
    assert res.certified
    assert res.max_gap_cost <= 1e-6 and res.max_gap_quality <= 1e-6
    env_c, env_q = _envelopes(route, trigger, X, support, product, econ, res.u_pre, res.steps, res.k_c, res.lam, res.eta)
    assert env_c == pytest.approx(res.cost_envelope_ub, abs=1e-4)
    assert env_c <= target + 1e-2
    assert env_q <= econ.gamma_h + 1e-4
    # minimality of k_c: a 2% smaller fragility breaks the target for the chosen design
    if res.k_c > 1e-6:
        worse, _ = _envelopes(route, trigger, X, support, product, econ, res.u_pre, res.steps, res.k_c * 0.98,
                              res.lam, res.eta)
        other_u = [_envelopes(route, trigger, X, support, product, econ, u, res.steps, res.k_c * 0.98, res.lam,
                              res.eta)[0] for u in (STD, INT)]
        assert min(other_u) > target - 1e-6 and worse > target - 1e-6
    # minimality of k_q (lexicographic second stage): 2% smaller lam breaks Gamma
    if res.k_q > 1e-6:
        _, q_worse = _envelopes(route, trigger, X, support, product, econ, res.u_pre, res.steps, res.k_c,
                                res.lam * 0.98, res.eta)
        assert q_worse > econ.gamma_h + 1e-6
    # pools are reusable: a looser target certifies with no larger fragility
    res2 = eng.solve(target * 1.2)
    assert res2.certified and res2.k_c <= res.k_c + 1e-9
    eng.dispose()


def test_ccg_reports_infeasible_target(env):
    route, support, product, econ = tiny_hub_route(), tiny_hub_support(), tiny_product(cap_h=150.0), tiny_econ()
    X = _train(route, support)
    eng = RouteTriggerCCG(env, route, Trigger("never", 1e3, False), X, support, product, econ, m_min=0)
    emp = min(eng.empirical(u, 0)[0] for u in (STD, INT))
    assert eng.solve(emp * 0.5).status == "infeasible"
    eng.dispose()


def test_fixed_policy_recertification(env):
    route, support, product, econ = tiny_hub_route(), tiny_hub_support(), tiny_product(cap_h=150.0), tiny_econ()
    X = _train(route, support)
    trig = Trigger("delay_or_miss", 2.0, True)
    eng = RouteTriggerCCG(env, route, trig, X, support, product, econ, m_min=0, fixed_u=INT, fixed_steps=2)
    target = eng.empirical(INT, 2)[0] * 1.5
    res = eng.solve(target)
    assert res.certified and res.u_pre == INT and res.steps == 2
    eng.dispose()
