"""Separation MILPs vs brute-force enumeration on a tiny instance.

The brute force is independent of the MILP formulation: it enumerates the
integer M and every linear piece of the loss (spoilage ramp: zero / ramp /
capped; quality: zero / positive), solves each piece as an LP with HiGHS, and
takes the maximum. It never uses big-M constants or Gurobi.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from src.v2.policy import INT, STD, Trigger, second_stage, stage_actions
from src.v2.separation import Region, RegionalSeparator, regions_for
from tests.v2_fixtures import (tiny_direct_route, tiny_direct_support, tiny_econ, tiny_hub_route,
                               tiny_hub_support, tiny_product)

gp = pytest.importorskip("gurobipy")


@pytest.fixture(scope="module")
def env():
    from src.v2.gurobi_env import start_env
    e = start_env(output_flag=0)
    yield e
    e.dispose()


def brute_force_sup(route, region: Region, kind: str, u_pre: int, x_n, support, product, econ,
                    price: float, eta: float = 0.0) -> float:
    """max over Xi cap region of loss(x) - price * d(x, x_n), by piece enumeration + LP."""
    act = stage_actions(route, u_pre, np.array([region.action]))[0]
    rho = np.where(act == INT, product.ratio, 1.0)
    rate = np.where(act == INT, econ.cool_int_per_day(product), econ.cool_std_per_day) / 24.0
    zc, z0 = rho @ route.A, float(rho @ route.h0)
    cc, c0 = rate @ route.A, float(rate @ route.h0)
    cap, pi, V = product.cap_h, econ.pi_z(product), product.value_usd
    fee = econ.setpoint_fee_usd if (route.is_hub and region.action != u_pre) else 0.0
    n = route.n_coords
    m_vals = [None]
    if route.is_hub:
        lo_m = max(support.lo[route.m_index], region.m_lb)
        hi_m = min(support.hi[route.m_index], region.m_ub)
        m_vals = list(range(int(lo_m), int(hi_m) + 1))
    if kind == "cost":
        # (slope on z, constant, z-range) of min(pi (z-cap)^+, V)
        pieces = [(0.0, 0.0, (-np.inf, cap)), (pi, -pi * cap, (cap, cap + V / pi)), (0.0, V, (cap + V / pi, np.inf))]
    else:
        pieces = [(0.0, 0.0, (-np.inf, cap + eta)), (1.0, -cap - eta, (cap + eta, np.inf))]
    exo = route.is_hub and route.metric == "exogenous_roll"
    combos = [(m_val, None, None) for m_val in m_vals]
    if exo:
        # enumerate endogenous misses k and exogenous rolls R; M = min(cap, k + R)
        cap_m = int(support.hi[route.m_index])
        r_n = float(route.metric_coords(x_n)[0][route.m_index])
        combos = [(min(cap_m, k + r), k, r) for k in range(cap_m + 1) for r in range(cap_m + 1)
                  if min(cap_m, k + r) in m_vals]
    best = -np.inf
    for (m_val, k_endo, r_exo), (slope, const, (zl, zu)) in itertools.product(combos, pieces):
        # variables: x (n), t (n); maximise -> minimise negative
        obj = np.zeros(2 * n)
        lin = slope * zc + (cc if kind == "cost" else 0.0)
        obj[:n] = -lin
        obj[n:] = price * route.weights
        extra = 0.0
        A_ub, b_ub = [], []
        if exo:
            obj[n + route.m_index] = 0.0
            extra = -price * route.weights[route.m_index] * abs(r_exo - r_n)
            d0 = np.zeros(2 * n); d0[:n] = route.A[route.hub_stage]; d0[route.m_index] = 0.0
            h0h, hw = route.h0[route.hub_stage], route.headway
            for kk in range(1, int(support.hi[route.m_index]) + 1):
                shift = (kk - 1) * hw
                if k_endo >= kk:          # missed: dwell0 + shift <= MCT
                    A_ub.append(d0.copy()); b_ub.append(route.mct - h0h - shift)
                else:                     # made: dwell0 + shift >= MCT
                    A_ub.append(-d0); b_ub.append(-(route.mct - h0h - shift))
        for j in range(n):   # t_j >= +-(x_j - x_nj)
            row = np.zeros(2 * n); row[j] = 1; row[n + j] = -1; A_ub.append(row); b_ub.append(x_n[j])
            row = np.zeros(2 * n); row[j] = -1; row[n + j] = -1; A_ub.append(row); b_ub.append(-x_n[j])
        row = np.zeros(2 * n); row[:n] = zc      # z range of the piece
        if np.isfinite(zu):
            A_ub.append(row.copy()); b_ub.append(zu - z0)
        if np.isfinite(zl):
            A_ub.append(-row); b_ub.append(-(zl - z0))
        if route.is_hub:
            sig = np.zeros(2 * n); sig[:n] = route.signal
            if region.s_le is not None:
                A_ub.append(sig.copy()); b_ub.append(region.s_le)
            if region.s_ge is not None:
                A_ub.append(-sig); b_ub.append(-region.s_ge)
            hub = np.zeros(2 * n); hub[:n] = -route.A[route.hub_stage]
            A_ub.append(hub); b_ub.append(route.h0[route.hub_stage] - route.mct)
        bounds = [(support.lo[j], support.hi[j]) for j in range(n)] + [(0, None)] * n
        if route.is_hub:
            bounds[route.m_index] = (m_val, m_val)
        res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if res.status == 0:
            val = -res.fun + slope * z0 + const + (c0 + fee if kind == "cost" else 0.0) + extra
            best = max(best, val)
    return best


def _samples(route, support, rng, k=4):
    pts = []
    while len(pts) < k:
        x = rng.uniform(support.lo, support.hi)
        if route.is_hub:
            x[route.m_index] = rng.integers(0, int(support.hi[route.m_index]) + 1)
            x[route.m_index] = max(x[route.m_index], route.endogenous_misses(x[None])[0])  # physical link
            if route.h0[route.hub_stage] + route.A[route.hub_stage] @ x < route.mct:
                continue
        pts.append(x)
    return pts


@pytest.mark.parametrize("kind", ["cost", "quality"])
@pytest.mark.parametrize("u_pre", [STD, INT])
@pytest.mark.parametrize("trigger", [Trigger("delay_or_miss", 3.0, True), Trigger("delay_or_miss", -2.5, True),
                                     Trigger("never", 1e3, False), Trigger("always", -1e3, True)])
@pytest.mark.parametrize("metric", ["total", "exogenous_roll"])
def test_hub_regional_sup_matches_brute_force(env, kind, u_pre, trigger, metric):
    route, support, product, econ = tiny_hub_route(metric=metric), tiny_hub_support(), tiny_product(), tiny_econ()
    rng = np.random.default_rng(11)
    for x_n in _samples(route, support, rng, k=3):
        for region in regions_for(route, trigger, support):
            sep = RegionalSeparator(env, route, region, kind, u_pre, x_n, support, product, econ, time_limit=30)
            for price, eta in [(0.0, 0.0), (3.0, 2.0), (40.0, 0.5), (400.0, 7.0)]:
                res = sep.solve(price, eta)
                ref = brute_force_sup(route, region, kind, u_pre, x_n, support, product, econ, price, eta)
                if not np.isfinite(ref):
                    assert not res.feasible
                    continue
                assert res.feasible
                assert res.value == pytest.approx(ref, abs=1e-5, rel=1e-7)
                assert res.bound - res.value <= 1e-6 * max(1.0, abs(res.value))
                # the returned maximiser attains the value under the pure-numpy loss
                loss = second_stage(route, res.x[None, :], u_pre, np.array([region.action]), product, econ)
                d = route.distance(res.x, x_n)
                val = (loss.q[0] - price * d) if kind == "cost" else (max(loss.z[0] - product.cap_h - eta, 0) - price * d)
                assert val == pytest.approx(res.value, abs=1e-5)
            sep.dispose()


@pytest.mark.parametrize("kind", ["cost", "quality"])
@pytest.mark.parametrize("u_pre", [STD, INT])
def test_direct_sup_matches_brute_force(env, kind, u_pre):
    route, support, product, econ = tiny_direct_route(), tiny_direct_support(), tiny_product(), tiny_econ()
    x_n = np.array([1.0, 3.0, -1.0])
    region = regions_for(route, Trigger("direct", np.nan, False), support)[0]
    sep = RegionalSeparator(env, route, region, kind, u_pre, x_n, support, product, econ)
    for price, eta in [(0.0, 0.0), (2.0, 1.0), (30.0, 3.0), (300.0, 0.0)]:
        res = sep.solve(price, eta)
        ref = brute_force_sup(route, region, kind, u_pre, x_n, support, product, econ, price, eta)
        assert res.value == pytest.approx(ref, abs=1e-5, rel=1e-7)
    sep.dispose()


def test_random_points_never_beat_milp(env):
    """Monte-Carlo lower bound: no feasible point of a region exceeds the MILP supremum."""
    route, support, product, econ = tiny_hub_route(), tiny_hub_support(), tiny_product(), tiny_econ()
    trig = Trigger("delay_or_miss", 3.0, True)
    x_n = np.array([1.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    rng = np.random.default_rng(3)
    pts = np.array(_samples(route, support, rng, k=4000))
    s = route.signal_of(pts)
    for region in regions_for(route, trig, support):
        mask = (pts[:, 5] >= region.m_lb) & (pts[:, 5] <= region.m_ub)
        if region.s_le is not None:
            mask &= s <= region.s_le
        if region.s_ge is not None:
            mask &= s >= region.s_ge
        if not mask.any():
            continue
        sep = RegionalSeparator(env, route, region, "cost", STD, x_n, support, product, econ)
        res = sep.solve(5.0)
        loss = second_stage(route, pts[mask], STD, np.full(mask.sum(), region.action), product, econ)
        d = np.sum(route.weights * np.abs(pts[mask] - x_n), axis=1)
        assert np.max(loss.q - 5.0 * d) <= res.value + 1e-6
        sep.dispose()


def test_regions_drop_empty_and_tie_is_shared():
    route, support = tiny_hub_route(), tiny_hub_support()
    s_lo, s_hi = support.signal_range(route)
    always = regions_for(route, Trigger("always", s_lo - 1, True), support)
    assert [r.name for r in always] == ["R1a", "R1b"]
    never = regions_for(route, Trigger("never", s_hi + 1, False), support)
    assert [r.name for r in never] == ["R0"] and never[0].action == STD
    mid = regions_for(route, Trigger("delay_or_miss", 3.0, True), support)
    r0, r1a = mid[0], mid[1]
    assert r0.s_le == r1a.s_ge == 3.0   # closed regions overlap on the tie set S = tau
    assert r0.action == STD and r1a.action == INT


def test_exogenous_metric_prices_the_connection_cliff_by_hours_only(env):
    """Pushing a sample across the connection boundary costs delta hours, not delta + headway."""
    from src.v2.policy import Trigger as T
    sup = tiny_hub_support()
    old, new = tiny_hub_route(metric="total"), tiny_hub_route(metric="exogenous_roll")
    x_n = np.array([2.0, 3.0, 0.0, 0.0, 0.0, 0.0])          # dwell0 = 12 + 0 - 5 = 7, slack 3 h above MCT 4
    x_miss = np.array([2.0, 6.5, 0.0, 0.0, 0.0, 1.0])        # S + 3.5 h -> endogenous miss, no exogenous roll
    assert new.endogenous_misses(x_miss[None])[0] == 1
    assert new.distance(x_miss, x_n) == pytest.approx(3.5)
    assert old.distance(x_miss, x_n) == pytest.approx(3.5 + old.headway)
