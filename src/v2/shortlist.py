"""Short-list deployment screen (the method the repositioned paper presents).

Candidates: every candidate route x cooling policy x allowance ladder, where the
cooling policy is one of
    std    constant standard setpoint for the whole voyage
    int    constant intensive setpoint for the whole voyage
    miss   (hub routes only) standard throughout; the post-hub stages switch to
           intensive iff the box misses its onward sailing (M >= 1)
and the allowance runs over 0, 12, ..., 12 * allowance_max_steps hours.

Selection: on the pooled screening folds, among candidates passing the pooled
gate AND with screening service lower bound >= ``margin``, the least mean
screening cost. Confirmation: the pooled gate once on fresh confirmation folds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gates import GateSpec, pooled_gate, t_gate
from .instance import CorridorInstance, RouteData
from .pipeline import policy_seed, service_radius
from .policy import DIRECT_TRIGGER, INT, STD, Outcomes, Policy, Trigger, es_alpha, evaluate
from .products import Economics, Product

COOLING = ("std", "int", "miss")


def cooling_policy(rd: RouteData, cooling: str, steps: int) -> Policy | None:
    """Policy object for a short-list cooling choice (None if not applicable)."""
    rid = rd.model.route_id
    if not rd.model.is_hub:
        if cooling == "miss":
            return None
        return Policy(rid, INT if cooling == "int" else STD, DIRECT_TRIGGER, steps)
    s_lo, s_hi = rd.support.signal_range(rd.model)
    if cooling == "std":
        return Policy(rid, STD, Trigger("never", s_hi + 1.0, False), steps)
    if cooling == "int":
        return Policy(rid, INT, Trigger("always", s_lo - 1.0, True), steps)
    return Policy(rid, STD, Trigger("miss", s_hi + 1.0, True), steps)


def cooling_name(pol: Policy) -> str:
    k = pol.trigger.kind
    if k == "direct":
        return "int" if pol.u_pre else "std"
    return {"never": "std", "always": "int", "miss": "miss"}.get(k, k)


def short_list(ci: CorridorInstance, econ: Economics) -> list[Policy]:
    out = []
    for rd in ci.routes.values():
        for cooling in COOLING:
            for m in range(econ.allowance_max_steps + 1):
                pol = cooling_policy(rd, cooling, m)
                if pol is not None:
                    out.append(pol)
    return out


def gate_of(econ: Economics, n_boot: int) -> GateSpec:
    return GateSpec(gamma_h=econ.gamma_h, beta=econ.beta, service=econ.service, alpha=econ.alpha, n_boot=n_boot)


def fold_stats(rd: RouteData, pol: Policy, folds: list[np.ndarray], deadline: float, product: Product,
               econ: Economics, spec: GateSpec, gate_seed: int, tag: str,
               cache: dict | None = None) -> dict:
    """Pooled and five-fold t gate statistics; the ES bootstrap is cached per damage sample."""
    outs = [evaluate(rd.model, pol, X, product, econ) for X in folds]
    key = (tag, pol.route_id, pol.trigger, pol.u_pre)
    ucb = None if cache is None else cache.get(key)
    g = pooled_gate(outs, deadline, spec, np.random.default_rng(policy_seed(gate_seed, tag, pol)), es_ucb=ucb)
    if cache is not None:
        cache[key] = g["es_ucb"]
    return {**g, **t_gate(outs, deadline, spec)}


def truth_stats(rd: RouteData, pol: Policy, deadline: float, product: Product, econ: Economics,
                X: np.ndarray | None = None, congested: np.ndarray | None = None) -> dict:
    Xt = rd.truth if X is None else X
    cong = rd.truth_congested if congested is None else congested
    o = evaluate(rd.model, pol, Xt, product, econ)
    es = es_alpha(o.excess, econ.alpha)
    br = float((o.excess > 0).mean())
    sv = float(1.0 - o.late(deadline).mean())
    return dict(truth_es=es, truth_breach=br, truth_service=sv, truth_cost=float(o.cost.mean()),
                truth_activation=float(o.fire.mean()),
                truth_breach_normal=float((o.excess[~cong] > 0).mean()) if (~cong).any() else np.nan,
                truth_breach_congested=float((o.excess[cong] > 0).mean()) if cong.any() else np.nan,
                truth_pass=bool(es <= econ.gamma_h + 1e-9 and br <= econ.beta + 1e-9 and sv >= econ.service - 1e-12))


@dataclass(frozen=True)
class ScreenResult:
    verdict: str
    stage: str
    policy: Policy | None
    record: dict


def shortlist_screen(ci: CorridorInstance, product: Product, econ: Economics, margin: float,
                     gate_seed: int = 7, n_boot: int = 2_000, truth: bool = True,
                     candidates: list[Policy] | None = None) -> ScreenResult:
    """Run the short-list screen on one corridor instance."""
    spec = gate_of(econ, n_boot)
    D = ci.deadline_of
    cache: dict = {}
    cands = short_list(ci, econ) if candidates is None else candidates
    evals = [(p, fold_stats(ci.routes[p.route_id], p, ci.routes[p.route_id].screen, D(p.route_id), product, econ,
                            spec, gate_seed, "screen", cache)) for p in cands]
    passing = [(p, g) for p, g in evals if g["passed"] and g["service_lcb"] >= margin - 1e-12]
    rec: dict = dict(Corridor=ci.corridor.corridor_id, Deadline_h=ci.deadline, N_Candidates=len(evals),
                     N_Screen_Pass_Gate=int(sum(g["passed"] for _, g in evals)), N_Screen_Pass_Margin=len(passing),
                     Margin=margin)
    if not passing:
        verdict, stage = "reject", "screen"
        best, g = min(evals, key=lambda pg: (3 - pg[1]["pass_quality"] - pg[1]["pass_service"] - pg[1]["pass_breach"],
                                             -pg[1]["service_lcb"], pg[1]["cost"]))
    else:
        best, g = min(passing, key=lambda pg: (pg[1]["cost"], pg[0].steps))
        rd = ci.routes[best.route_id]
        conf = fold_stats(rd, best, rd.confirm, D(best.route_id), product, econ, spec, gate_seed, "confirm")
        rec.update({f"Confirm_{k}": v for k, v in conf.items()})
        verdict, stage = ("deploy", "deploy") if conf["passed"] else ("reject", "confirmation")
        rec["Confirm_t_verdict"] = "pass" if conf["t_passed"] else "fail"
    rd = ci.routes[best.route_id]
    rec.update(Verdict=verdict, Stage=stage, Policy=best.label(), Route=best.route_id,
               Route_Kind=rd.model.spec.kind, Cooling=cooling_name(best), Allowance_h=econ.allowance_step_h * best.steps,
               Route_Deadline_h=D(best.route_id), rho_T_h=service_radius(rd, best.steps, D(best.route_id), econ),
               **{f"Screen_{k}": v for k, v in g.items()})
    if truth:
        rec.update(truth_stats(rd, best, D(best.route_id), product, econ))
    return ScreenResult(verdict, stage, best, rec)
