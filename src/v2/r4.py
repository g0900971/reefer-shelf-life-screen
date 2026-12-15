"""Revision-r4 map engine: exact fast scoring of the short list from sorted simulation vectors.

Each (route, cooling, r) is simulated once (:func:`policy.evaluate`). Its damage and elapsed
vectors are then sorted, so every quantity at any cap, deadline and acceptance threshold is an
O(log n + k) lookup:

* breach = #(z > cap) / n;
* ES_alpha of the excess (z - cap)^+ = mean of the top (1 - alpha) n excesses (n (1 - alpha) integer);
* spoilage mean = (pi * sum over cap < z <= cap + V/pi of (z - cap) + V * #(z > cap + V/pi)) / n;
* the smallest allowance m with service >= s: m = ceil((e_(ceil(s n)) - D) / step).

Monte Carlo standard errors are attached so knife-edge decisions can be flagged:
* breach: sqrt(p (1 - p) / n);
* ES: the CVaR estimator variance [Var(tail) + alpha (ES - VaR)^2] / (n (1 - alpha));
* service: sqrt(s (1 - s) / n).
A requirement is "within 1 SE" of its limit if |value - limit| < SE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .calibration import DelayParams
from .instance import contract_deadline, corridor_by_id
from .policy import evaluate
from .products import Economics, Product
from .r2 import RouteSample, corridor_samples, network_draw, policy_of

COOLINGS = ("std", "int", "miss")
REQS = ("service", "es", "breach")


@dataclass(frozen=True)
class Sim:
    route: str
    kind: str
    cooling: str
    r: float
    z: np.ndarray          # sorted ascending
    zcum: np.ndarray       # cumulative sum with a leading 0 (length n + 1)
    e: np.ndarray          # elapsed hours, sorted ascending
    run_cost: float        # mean cooling + setpoint fees
    nominal: float

    @property
    def n(self) -> int:
        return len(self.z)


def simulate(samples: dict[str, RouteSample], product: Product, econ: Economics, ratios) -> list[Sim]:
    out = []
    for rid, s in samples.items():
        for cooling in COOLINGS:
            pol = policy_of(s.model, cooling)
            if pol is None:
                continue
            for r in (ratios[:1] if cooling == "std" else ratios):
                pr = replace(product, ratio=float(r))
                o = evaluate(s.model, pol, s.X, pr, econ)
                spoil = np.minimum(econ.pi_z(pr) * o.excess, pr.value_usd)
                run_cost = float(o.cost.mean() - spoil.mean()) - econ.freight(s.model.is_hub)
                z = np.sort(o.z)
                sim = Sim(rid, s.model.spec.kind, cooling, float(r), z, np.concatenate([[0.0], np.cumsum(z)]),
                          np.sort(o.elapsed), run_cost, s.model.nominal_total())
                for rr in (ratios if cooling == "std" else (r,)):
                    out.append(replace(sim, r=float(rr)))
    return out


def tail_stats(sim: Sim, cap: float, alpha: float) -> tuple[float, float]:
    """(ES_alpha of the excess, its Monte Carlo SE)."""
    n = sim.n
    k = int(math.ceil((1 - alpha) * n - 1e-9))
    top = np.maximum(sim.z[n - k:] - cap, 0.0)
    es = float(top.sum() / ((1 - alpha) * n))
    var_level = float(top[0])
    se = math.sqrt((float(top.var()) + alpha * (es - var_level) ** 2) / ((1 - alpha) * n)) if k > 1 else 0.0
    return es, se


def score(sim: Sim, cap: float, D: float, econ: Economics, value: float, hub_delta: float = 0.0) -> dict:
    """All acceptance quantities of one policy at one cap, deadline and economics."""
    n = sim.n
    i = int(np.searchsorted(sim.z, cap, side="right"))
    breach = (n - i) / n
    pi = value / econ.y_ref_h
    j = int(np.searchsorted(sim.z, cap + value / pi, side="right"))
    spoil = (pi * (sim.zcum[j] - sim.zcum[i] - cap * (j - i)) + value * (n - j)) / n
    es, es_se = tail_stats(sim, cap, econ.alpha)
    s = econ.service
    e_q = float(sim.e[int(math.ceil(s * n - 1e-9)) - 1])
    steps = max(0, int(math.ceil((e_q - D) / econ.allowance_step_h - 1e-9)))
    ok_service = steps <= econ.allowance_max_steps
    m_eval = steps if ok_service else econ.allowance_max_steps
    served = float(np.searchsorted(sim.e, D + econ.allowance_step_h * m_eval, side="right")) / n
    sv_se = math.sqrt(s * (1 - s) / n)
    br_se = math.sqrt(max(econ.beta * (1 - econ.beta), 1e-12) / n)
    freight = econ.freight_usd + (hub_delta if sim.kind == "hub" else 0.0)
    cost = freight + sim.run_cost + spoil + econ.allowance_price_per_step * steps if ok_service else np.nan
    return dict(Route=sim.route, Kind=sim.kind, Cooling=sim.cooling, Breach=breach, ES=es, ES_se=es_se,
                Allow_h=econ.allowance_step_h * steps if ok_service else np.nan, Service=served, Cost=cost,
                Pass_service=ok_service, Pass_es=es <= econ.gamma_h + 1e-9, Pass_breach=breach <= econ.beta + 1e-9,
                z_service=(served - s) / sv_se, z_es=(econ.gamma_h - es) / max(es_se, 1e-12),
                z_breach=(econ.beta - breach) / br_se)


def acceptable(p: dict) -> bool:
    return bool(p["Pass_service"] and p["Pass_es"] and p["Pass_breach"])


def cell_summary(pols: list[dict]) -> dict:
    acc = [p for p in pols if acceptable(p)]
    best = min(acc, key=lambda p: (p["Cost"], p["Allow_h"])) if acc else None
    out = dict(Feasible=best is not None, Best_Kind=best["Kind"] if best else "none",
               Best_Route=best["Route"] if best else "none", Best_Cooling=best["Cooling"] if best else "none",
               Best_Allow_h=best["Allow_h"] if best else np.nan, Best_Cost=best["Cost"] if best else np.nan)
    for kind, tag in (("direct", "Dir"), ("hub", "Hub")):
        c = [p for p in pols if p["Kind"] == kind]
        a = [p for p in c if acceptable(p)]
        b = min(a, key=lambda p: p["Cost"]) if a else (min(c, key=lambda p: (p["Breach"], p["ES"])) if c else None)
        out.update({f"{tag}_Breach": b["Breach"] if b else np.nan, f"{tag}_ES": b["ES"] if b else np.nan,
                    f"{tag}_Acceptable": bool(a), f"{tag}_Cost": b["Cost"] if a else np.nan,
                    f"{tag}_MinBreach": min((p["Breach"] for p in c), default=np.nan)})
    d = {p["Cooling"]: p for p in pols if p["Kind"] == "direct"}
    out["Dir_factor"] = (d["std"]["Breach"] / d["int"]["Breach"]) if d.get("int") and d["int"]["Breach"] > 0 else np.nan
    cc = min((p["Cost"] for p in acc if p["Cooling"] != "miss"), default=np.inf)
    cm = min((p["Cost"] for p in acc if p["Cooling"] == "miss"), default=np.inf)
    out["Miss_beats_constant"] = bool(np.isfinite(cm) and cm < cc - 1e-9)
    for req in REQS:
        others = [q for q in REQS if q != req]
        out[f"Binds_{req}"] = (best is None) and any(all(p[f"Pass_{q}"] for q in others) for p in pols)
    # knife edge: the decision could flip within one Monte Carlo SE
    if best is not None:
        knife = any(abs(best[f"z_{q}"]) < 1.0 for q in REQS)
        hub_gap = (out["Hub_Cost"] - out["Dir_Cost"]) if out["Hub_Acceptable"] and out["Dir_Acceptable"] else np.nan
        out["Route_cost_gap"] = hub_gap
    else:
        knife = any(all(p[f"Pass_{q}"] or p[f"z_{q}"] > -1.0 for q in REQS) for p in pols)
        out["Route_cost_gap"] = np.nan
    out["Knife_edge"] = bool(knife)
    return out


def corridor_sims(corridor: str, params: DelayParams, seed: int, n: int, product: Product, econ: Economics,
                  ratios, truth_index: int = 0) -> tuple[list[Sim], dict[str, RouteSample]]:
    draw = network_draw(params, seed, n, index=truth_index)
    samples = corridor_samples(corridor, params, seed, draw)
    return simulate(samples, product, econ, ratios), samples


def deadline(rule: str, corridor: str, sim: Sim, params: DelayParams, slack: float) -> float:
    if rule == "buyer":
        return contract_deadline(corridor_by_id(corridor), params, slack)
    if rule == "route_own":
        return sim.nominal + slack
    raise ValueError(rule)


def cells(sims: list[Sim], corridor: str, params: DelayParams, econ: Economics, value: float, ratios, caps,
          rules, freight_deltas, slack: float) -> list[dict]:
    rows = []
    for r in ratios:
        rs = [s for s in sims if s.r == r]
        for cap in caps:
            for rule in rules:
                base = [score(s, cap, deadline(rule, corridor, s, params, slack), econ, value) for s in rs]
                for fd in freight_deltas:
                    pols = [dict(p, Cost=p["Cost"] + (fd if p["Kind"] == "hub" else 0.0)) for p in base]
                    rows.append(dict(r=r, Cap=cap, Deadline=rule, Freight_delta=fd, **cell_summary(pols)))
    return rows


# --------------------------------------------------------------------------- threshold search helpers
def last_feasible(levels, feasible) -> float:
    """Largest scanned level such that the cell is feasible at it and at every smaller level.

    Assumes feasibility is non-increasing in the scanned quantity (true for the wait, the origin-miss
    probability and r, which only lengthen exposure or raise damage). Returns -inf if infeasible at
    the first level. Raises ValueError if the scan is not sorted ascending.
    """
    xs = list(levels)
    if any(b < a for a, b in zip(xs, xs[1:])):
        raise ValueError("levels must be ascending")
    best = -np.inf
    for x, f in zip(xs, feasible):
        if not f:
            break
        best = float(x)
    return best


def is_monotone_nonincreasing(feasible) -> bool:
    """True iff the feasibility sequence never switches from infeasible back to feasible."""
    f = list(map(bool, feasible))
    return not any((not a) and b for a, b in zip(f, f[1:]))


def setter(summary: dict) -> str:
    """Which requirement sets an infeasible cell: 'service' (some policy meets ES and breach but none meets
    service within the allowance cap), 'quality' (no policy meets ES and breach), or 'none'."""
    if summary["Feasible"]:
        return "none"
    if summary["Binds_service"]:
        return "service"
    return "quality"


def min_cap_for(sim: Sim, econ: Economics, tol: float = 0.25) -> float:
    """Smallest cap (SEH) at which ``sim`` meets the breach limit and the ES target.

    breach <= beta  <=>  #(z > cap) <= floor(beta n)  <=>  cap >= z_(n - floor(beta n)) (1-based, ascending);
    ES(cap) is non-increasing in cap, so the ES cap is found by bisection to ``tol``.
    """
    n = sim.n
    c_br = float(sim.z[n - int(math.floor(econ.beta * n)) - 1])
    lo, hi = float(sim.z[0]) - 1.0, float(sim.z[-1])
    if tail_stats(sim, lo, econ.alpha)[0] <= econ.gamma_h:
        hi = lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if tail_stats(sim, mid, econ.alpha)[0] > econ.gamma_h else (lo, mid)
    return max(c_br, hi)
