"""Revision-r2 truth-population evaluation of the short-list policies (no robust search).

A *cell* is a job spec (see :mod:`src.v2.setups`). For each corridor the
functions here simulate every short-list policy (route x cooling {std, int,
miss}) on one truth population and derive, for every allowance, the service
level, and from that the lever table and the truth-optimal acceptable policy.

Common random numbers: the network draw depends only on the seed, the sample
size and the delay parameters that shape the draw (regimes, waits, noise). It
is always drawn WITH the origin-roll uniforms, which are drawn last, so cells
that differ in rollover mode, headway, origin-roll probability, product or
deadline share every primitive draw.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .calibration import DelayParams
from .generator import (REGIMES, NetworkDraw, RollProbabilities, calibrate_roll, draw_network,
                        endogenous_misses, role_rng, route_coordinates)
from .instance import contract_deadline, corridor_by_id
from .network import candidate_routes
from .policy import DIRECT_TRIGGER, INT, STD, Policy, Trigger, es_alpha, evaluate
from .products import Economics, Product
from .routes import RouteModel, build_route_model

COOLINGS = ("std", "int", "miss")
# DelayParams fields that do NOT change the primitive network draw (everything else does)
_NOT_IN_DRAW = {"roll_mode", "metric_mode", "headway", "headway_rule", "origin_headway", "origin_roll",
                "origin_roll_p_normal", "origin_roll_p_congested", "roll_p_normal", "roll_p_congested",
                "extra_roll_normal", "extra_roll_congested", "max_missed", "hub_buffer", "hub_buffer_by_hub", "mct",
                "support_factor", "n_support"}


def draw_key(params: DelayParams) -> tuple:
    return tuple((k, v) for k, v in sorted(vars(params).items()) if k not in _NOT_IN_DRAW)


@lru_cache(maxsize=8)
def _cached_draw(key: tuple, seed: int, n: int, role: str, index: int, regime: str) -> NetworkDraw:
    params = replace(DelayParams(), **dict(key), origin_roll=True)
    return draw_network(n, role_rng(seed, role, index), params, regime=regime)


def network_draw(params: DelayParams, seed: int, n: int, role: str = "truth", index: int = 0,
                 regime: str = "mixed") -> NetworkDraw:
    """Cached CRN draw (always carries origin-roll uniforms)."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    return _cached_draw(draw_key(params), int(seed), int(n), role, int(index), regime)


_ROLL_CACHE: dict = {}


def roll_probs(model: RouteModel, params: DelayParams, seed: int) -> RollProbabilities | None:
    """Exogenous roll probabilities (cached: they depend on the mode and the dwell0 law only)."""
    if not model.is_hub:
        return None
    key = (model.route_id, params.roll_mode, params.roll_p_normal, params.roll_p_congested, draw_key(params),
           params.buffer_for(model.spec.hub), params.mct, seed)
    if key not in _ROLL_CACHE:
        _ROLL_CACHE[key] = calibrate_roll(model, params, seed)
    return _ROLL_CACHE[key]


@dataclass(frozen=True)
class RouteSample:
    model: RouteModel
    X: np.ndarray
    congested: np.ndarray      # hub regime on hub routes, origin regime on direct routes
    rolls: RollProbabilities | None


def corridor_samples(corridor: str, params: DelayParams, seed: int, draw: NetworkDraw) -> dict[str, RouteSample]:
    """Route coordinates of every candidate route of ``corridor`` on ``draw``."""
    out = {}
    for spec in candidate_routes(corridor_by_id(corridor)):
        model = build_route_model(spec, params)
        rolls = roll_probs(model, params, seed)
        X = route_coordinates(model, draw, params, rolls)
        cong = draw.port_congested[spec.hub] if spec.hub else draw.port_congested[spec.origin]
        out[spec.route_id] = RouteSample(model, X, np.asarray(cong), rolls)
    return out


def policy_of(model: RouteModel, cooling: str) -> Policy | None:
    """Short-list policy with zero allowance (``miss`` only on hub routes)."""
    rid = model.route_id
    if not model.is_hub:
        if cooling == "miss":
            return None
        return Policy(rid, INT if cooling == "int" else STD, DIRECT_TRIGGER, 0)
    big = 1e9
    if cooling == "std":
        return Policy(rid, STD, Trigger("never", big, False), 0)
    if cooling == "int":
        return Policy(rid, INT, Trigger("always", -big, True), 0)
    return Policy(rid, STD, Trigger("miss", big, True), 0)


def training_p75_deadline(corridor: str, params: DelayParams, seed: int, percentile: float = 0.75,
                          n_train: int = 30) -> float:
    """The submitted rule: P75 of 30 normal-regime training arrivals pooled over all candidate routes."""
    draw = network_draw(params, seed, n_train, role="training", index=0, regime="normal")
    samples = corridor_samples(corridor, params, seed, draw)
    elapsed = np.concatenate([s.model.hours(s.X).sum(axis=1) for s in samples.values()])
    return float(np.percentile(elapsed, 100.0 * percentile))


def deadline_for(corridor: str, params: DelayParams, econ: Economics, seed: int) -> float:
    if econ.deadline_rule == "route_own":
        raise ValueError("r2 evaluation supports corridor-wide deadlines only; use src.v2.r3")
    if econ.deadline_rule == "contract":
        return contract_deadline(corridor_by_id(corridor), params, econ.deadline_slack_h)
    return training_p75_deadline(corridor, params, seed, econ.deadline_percentile)


def min_allowance(elapsed: np.ndarray, deadline: float, econ: Economics) -> int | None:
    """Smallest allowance (steps) with truth service >= target, or None within the cap."""
    for m in range(econ.allowance_max_steps + 1):
        if np.mean(elapsed - econ.allowance_step_h * m <= deadline) >= econ.service:
            return m
    return None


def lever_rows(samples: dict[str, RouteSample], product: Product, econ: Economics, deadline: float) -> list[dict]:
    """One row per (route, cooling): truth breach, ES, service at 0 and min allowance, cost, attribution."""
    rows = []
    for rid, s in samples.items():
        for cooling in COOLINGS:
            pol = policy_of(s.model, cooling)
            if pol is None:
                continue
            o = evaluate(s.model, pol, s.X, product, econ)
            breach = o.excess > 0
            m_need = min_allowance(o.elapsed, deadline, econ)
            es = es_alpha(o.excess, econ.alpha)
            hub_miss = s.X[:, s.model.m_index] >= 0.5 if s.model.is_hub else np.zeros(len(s.X), bool)
            orig_miss = (s.X[:, s.model.mo_index] >= 0.5 if s.model.mo_index is not None
                         else np.zeros(len(s.X), bool))
            any_miss = hub_miss | orig_miss
            cong = s.congested
            nb = max(int(breach.sum()), 1)
            row = dict(Route=rid, Route_Kind=s.model.spec.kind, Cooling=cooling,
                       Nominal_h=s.model.nominal_total(), Deadline_h=deadline, Cap_SEH=product.cap_h,
                       Breach=float(breach.mean()), ES=es,
                       Breach_normal=float(breach[~cong].mean()) if (~cong).any() else np.nan,
                       Breach_congested=float(breach[cong].mean()) if cong.any() else np.nan,
                       Service_0h=float(np.mean(o.elapsed <= deadline)),
                       Allow_min_steps=m_need if m_need is not None else np.nan,
                       Allow_min_h=econ.allowance_step_h * m_need if m_need is not None else np.nan,
                       Service_at_min=(float(np.mean(o.elapsed - econ.allowance_step_h * m_need <= deadline))
                                       if m_need is not None else np.nan),
                       Cost_0h=float(o.cost.mean()),
                       Cost_at_min=(float(o.cost.mean()) + econ.allowance_price_per_step * m_need
                                    if m_need is not None else np.nan),
                       Quality_pass=bool(es <= econ.gamma_h + 1e-9 and breach.mean() <= econ.beta + 1e-9),
                       P_hub_miss=float(hub_miss.mean()), P_origin_miss=float(orig_miss.mean()),
                       Breach_share_hub_miss=float((breach & hub_miss).sum() / nb) if breach.any() else np.nan,
                       Breach_share_origin_miss=float((breach & orig_miss).sum() / nb) if breach.any() else np.nan,
                       Breach_share_any_miss=float((breach & any_miss).sum() / nb) if breach.any() else np.nan)
            for regime, mask in (("normal", ~cong), ("congested", cong)):
                b = breach & mask
                row[f"Breach_share_hub_miss_{regime}"] = (float((b & hub_miss).sum() / b.sum()) if b.any() else np.nan)
                row[f"Breach_share_any_miss_{regime}"] = (float((b & any_miss).sum() / b.sum()) if b.any() else np.nan)
            row["Acceptable"] = bool(row["Quality_pass"] and m_need is not None)
            rows.append(row)
    return rows


def best_policy(rows: list[dict]) -> dict:
    """Truth-optimal acceptable short-list policy (least expected cost incl. allowance), or none."""
    ok = [r for r in rows if r["Acceptable"]]
    if not ok:
        return dict(Acceptable_exists=False, Best_Route="none", Best_Kind="none", Best_Cooling="none",
                    Best_Allow_h=np.nan, Best_Cost=np.nan, Best_Breach=np.nan, Best_ES=np.nan)
    b = min(ok, key=lambda r: (r["Cost_at_min"], r["Allow_min_h"]))
    return dict(Acceptable_exists=True, Best_Route=b["Route"], Best_Kind=b["Route_Kind"], Best_Cooling=b["Cooling"],
                Best_Allow_h=b["Allow_min_h"], Best_Cost=b["Cost_at_min"], Best_Breach=b["Breach"], Best_ES=b["ES"])


def corridor_summary(rows: list[dict]) -> dict:
    """Map outputs: best policy, best direct / hub breach, direct setpoint factor."""
    d = [r for r in rows if r["Route_Kind"] == "direct"]
    h = [r for r in rows if r["Route_Kind"] == "hub"]
    d_std = next((r["Breach"] for r in d if r["Cooling"] == "std"), np.nan)
    d_int = next((r["Breach"] for r in d if r["Cooling"] == "int"), np.nan)
    out = best_policy(rows)
    out.update(Best_direct_breach=min((r["Breach"] for r in d), default=np.nan),
               Best_hub_breach=min((r["Breach"] for r in h), default=np.nan),
               Direct_breach_std=d_std, Direct_breach_int=d_int,
               Direct_setpoint_factor=(d_std / d_int) if d_int > 0 else (np.inf if d_std > 0 else np.nan),
               Best_direct_acceptable=any(r["Acceptable"] for r in d),
               Best_hub_acceptable=any(r["Acceptable"] for r in h))
    return out


def mode_evidence(model: RouteModel, X: np.ndarray, hub_congested: np.ndarray, params: DelayParams) -> dict:
    """P(M >= 1), its endogenous and exogenous parts, and hub dwell (days) on a population ``X``."""
    if not model.is_hub:
        raise ValueError("hub routes only")
    H = model.hours(X)
    d0 = H[:, model.hub_stage] - model.headway * X[:, model.m_index]
    endo = endogenous_misses(d0, params, model.headway) >= 1
    miss = X[:, model.m_index] >= 0.5
    dwell = H[:, model.hub_stage] / 24.0
    out = {}
    for regime, mask in (("mixed", np.ones(len(X), bool)), ("normal", ~hub_congested), ("congested", hub_congested)):
        dw = dwell[mask]
        out.update({f"{regime}_P_M_ge1": float(miss[mask].mean()), f"{regime}_P_endo": float(endo[mask].mean()),
                    f"{regime}_P_exo_only": float((miss & ~endo)[mask].mean()),
                    f"{regime}_dwell_mean_d": float(dw.mean()), f"{regime}_dwell_p10_d": float(np.percentile(dw, 10)),
                    f"{regime}_dwell_p50_d": float(np.percentile(dw, 50)),
                    f"{regime}_dwell_p90_d": float(np.percentile(dw, 90)),
                    f"{regime}_P_dwell_gt5d": float((dw > 5).mean()), f"{regime}_P_dwell_gt7d": float((dw > 7).mean())})
    return out
