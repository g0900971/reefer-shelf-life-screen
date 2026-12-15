"""Revision-r3 conditional map: vectorised truth evaluation of the short list over many cells.

A *coordinate group* fixes the delay model (rollover mode, re-protection rule,
origin-roll level). Within a group the route coordinates are fixed, and every
other axis only re-scores them:

* decay ratio r: changes the damage of the intensive and miss-only policies;
* quality cap (SEH): changes excess, breach, ES and spoilage only;
* deadline rule (buyer-fixed / route-own): changes service and allowance;
* hub freight delta: changes cost only.

So each (route, cooling, r) is simulated once, and caps, deadlines and freight
are applied to the stored damage, cost and elapsed vectors. The results are exact,
identical to :func:`policy.evaluate` scenario by scenario (tested).

Short list per route: std (10 C throughout), int (6 C throughout), and miss
(hub routes only: standard, switching to intensive when a missed onward
sailing is revealed; non-anticipative timing from ``econ.trigger_timing``),
each with the allowance ladder 0..``allowance_max_steps`` x 12 h.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .calibration import DelayParams
from .instance import contract_deadline, corridor_by_id, route_own_deadline
from .policy import evaluate
from .products import Economics, Product
from .r2 import RouteSample, corridor_samples, network_draw, policy_of

COOLINGS = ("std", "int", "miss")
REQUIREMENTS = ("service", "es", "breach")


@dataclass(frozen=True)
class PolicySim:
    """Simulated vectors of one (route, cooling, r) on the truth population."""
    route: str
    kind: str
    cooling: str
    r: float
    z_top: np.ndarray        # the top ceil((1 - alpha) n) damages, descending
    z: np.ndarray            # all damages
    run_cost: float          # mean cooling + setpoint fees (no freight, allowance or spoilage)
    e_q: float               # the ceil(service * n)-th smallest elapsed time
    nominal: float
    n: int


def simulate(samples: dict[str, RouteSample], product: Product, econ: Economics,
             ratios: tuple[float, ...]) -> list[PolicySim]:
    """One simulation per (route, cooling, r); std is simulated once and shared across r."""
    out = []
    for rid, s in samples.items():
        n = len(s.X)
        k_top = int(math.ceil((1 - econ.alpha) * n - 1e-9))
        for cooling in COOLINGS:
            pol = policy_of(s.model, cooling)
            if pol is None:
                continue
            for r in (ratios[:1] if cooling == "std" else ratios):
                o = evaluate(s.model, pol, s.X, replace(product, ratio=r), econ)
                run_cost = float(o.cost.mean()) - econ.freight(s.model.is_hub) - float(
                    np.minimum(econ.pi_z(product) * o.excess, product.value_usd).mean())
                e_sorted = np.sort(o.elapsed)
                e_q = float(e_sorted[int(math.ceil(econ.service * n - 1e-9)) - 1])
                z_top = -np.sort(-o.z)[:k_top]
                for rr in (ratios if cooling == "std" else (r,)):
                    out.append(PolicySim(rid, s.model.spec.kind, cooling, rr, z_top, o.z, run_cost, e_q,
                                         s.model.nominal_total(), n))
    return out


def score(sim: PolicySim, cap: float, deadline: float, product: Product, econ: Economics,
          hub_freight_delta: float) -> dict:
    """Breach, ES, minimum allowance, service and expected cost of one policy at one cap and deadline."""
    excess_top = np.maximum(sim.z_top - cap, 0.0)
    k = len(sim.z_top)
    es = float(excess_top.sum() / ((1 - econ.alpha) * sim.n)) if k else 0.0
    exc = np.maximum(sim.z - cap, 0.0)
    breach = float((exc > 0).mean())
    spoil = float(np.minimum(econ.pi_z(product) * exc, product.value_usd).mean())
    steps = max(0, int(math.ceil((sim.e_q - deadline) / econ.allowance_step_h - 1e-9)))
    ok_service = steps <= econ.allowance_max_steps
    freight = econ.freight_usd + (hub_freight_delta if sim.kind == "hub" else 0.0)
    cost = freight + sim.run_cost + spoil + (econ.allowance_price_per_step * steps if ok_service else np.nan)
    ok_es = es <= econ.gamma_h + 1e-9
    ok_breach = breach <= econ.beta + 1e-9
    return dict(Route=sim.route, Kind=sim.kind, Cooling=sim.cooling, Breach=breach, ES=es,
                Allow_h=econ.allowance_step_h * steps if ok_service else np.nan, Steps_needed=steps,
                Pass_service=ok_service, Pass_es=ok_es, Pass_breach=ok_breach,
                Acceptable=bool(ok_service and ok_es and ok_breach), Cost=cost, Deadline_h=deadline)


def deadline_of(rule: str, corridor: str, sim: PolicySim, params: DelayParams, slack: float) -> float:
    if rule == "buyer":
        return contract_deadline(corridor_by_id(corridor), params, slack)
    if rule == "route_own":
        return sim.nominal + slack
    raise ValueError("deadline rule must be 'buyer' or 'route_own'")


def cell_summary(pols: list[dict]) -> dict:
    """Corridor-cell outputs from the scored short list (one row per route x cooling)."""
    acc = [p for p in pols if p["Acceptable"]]
    best = min(acc, key=lambda p: (p["Cost"], p["Allow_h"])) if acc else None

    def best_of(kind: str) -> dict | None:
        c = [p for p in pols if p["Kind"] == kind]
        if not c:
            return None
        a = [p for p in c if p["Acceptable"]]
        if a:
            return min(a, key=lambda p: p["Cost"])
        return min(c, key=lambda p: (p["Breach"], p["ES"]))   # least-damaging if none acceptable

    out = dict(Feasible=best is not None,
               Best_Route=best["Route"] if best else "none", Best_Kind=best["Kind"] if best else "none",
               Best_Cooling=best["Cooling"] if best else "none", Best_Allow_h=best["Allow_h"] if best else np.nan,
               Best_Cost=best["Cost"] if best else np.nan)
    for kind, tag in (("direct", "Dir"), ("hub", "Hub")):
        b = best_of(kind)
        out.update({f"{tag}_Route": b["Route"] if b else "none", f"{tag}_Cooling": b["Cooling"] if b else "none",
                    f"{tag}_Breach": b["Breach"] if b else np.nan, f"{tag}_ES": b["ES"] if b else np.nan,
                    f"{tag}_Allow_h": b["Allow_h"] if b else np.nan, f"{tag}_Acceptable": bool(b and b["Acceptable"]),
                    f"{tag}_Cost": b["Cost"] if b else np.nan})
    d = {p["Cooling"]: p for p in pols if p["Kind"] == "direct"}
    out["Dir_factor"] = (d["std"]["Breach"] / d["int"]["Breach"] if d.get("int") and d["int"]["Breach"] > 0
                         else (np.inf if d.get("std") and d["std"]["Breach"] > 0 else np.nan))
    const = [p for p in acc if p["Cooling"] != "miss"]
    miss = [p for p in acc if p["Cooling"] == "miss"]
    c_const = min((p["Cost"] for p in const), default=np.inf)
    c_miss = min((p["Cost"] for p in miss), default=np.inf)
    out["Miss_value"] = (c_const - c_miss) if np.isfinite(c_miss) else np.nan   # inf: only the trigger is acceptable
    out["Miss_beats_constant"] = bool(np.isfinite(c_miss) and c_miss < c_const - 1e-9)
    # which requirement binds: relaxing it alone would make some policy acceptable
    for req in REQUIREMENTS:
        others = [q for q in REQUIREMENTS if q != req]
        out[f"Binds_{req}"] = (best is None) and any(all(p[f"Pass_{q}"] for q in others) for p in pols)
    out["Any_pass_service"] = any(p["Pass_service"] for p in pols)
    out["Any_pass_es"] = any(p["Pass_es"] for p in pols)
    out["Any_pass_breach"] = any(p["Pass_breach"] for p in pols)
    return out


def evaluate_group(corridor: str, params: DelayParams, seed: int, n: int, product: Product, econ: Economics,
                   ratios: tuple[float, ...], caps: tuple[float, ...], deadline_rules: tuple[str, ...],
                   freight_deltas: tuple[float, ...], slack: float) -> tuple[list[dict], list[dict]]:
    """All cells of one coordinate group on one corridor: (cell rows, policy rows)."""
    draw = network_draw(params, seed, n)
    samples = corridor_samples(corridor, params, seed, draw)
    sims = simulate(samples, product, econ, ratios)
    cells, pols_out = [], []
    for r in ratios:
        rs = [s for s in sims if s.r == r]
        for cap in caps:
            for rule in deadline_rules:
                scored0 = [(s, score(s, cap, deadline_of(rule, corridor, s, params, slack), product, econ, 0.0))
                           for s in rs]
                for fd in freight_deltas:
                    pols = [dict(p, Cost=p["Cost"] + (fd if p["Kind"] == "hub" else 0.0)) for _, p in scored0]
                    cells.append(dict(r=r, Cap=cap, Deadline=rule, Freight_delta=fd, **cell_summary(pols)))
                    if fd == freight_deltas[0]:
                        for p in pols:
                            pols_out.append(dict(r=r, Cap=cap, Deadline=rule, **p))
    return cells, pols_out
