"""Catalog -> screen -> certify -> confirm pipeline and the simple comparator (instance v2).

Stages (no stage borrows evidence from a later one):
    model         ERM benchmark C_ERM over every (route, trigger, u_pre) that
                  meets the training service certificate and empirical
                  ES_alpha(Y^+) <= Gamma; T_C(delta) = (1 + delta) C_ERM;
                  robust-satisficing CCG for every (route, trigger, delta).
    ladder        12 h allowance repairs while empirical training cost <= T_C.
    screen        pooled gate on the screening folds; least screening cost wins.
    certification CCG rerun with route, trigger, u_pre and allowance fixed.
    confirmation  pooled gate on fresh confirmation folds, applied once.

The comparator enumerates constant cooling settings x allowance ladder x
routes with the full cost (cooling, fee, capped spoilage, freight, allowance)
on the same screening folds and confirms with the same gate.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import asdict, dataclass, field

import gurobipy as gp
import numpy as np
import pandas as pd

from .service import wasserstein_service_breakdown_radius
from .ccg import CCGResult, RouteTriggerCCG
from .gates import GateSpec, pooled_gate, t_gate
from .instance import CorridorInstance, RouteData
from .policy import (DIRECT_TRIGGER, INT, STD, Outcomes, Policy, Trigger, es_alpha, evaluate,
                     first_stage_cost, fire, second_stage, trigger_catalog)
from .products import Economics, Product
from .separation import regions_for


# ----------------------------------------------------------------------------- service
def service_radius(route_data: RouteData, steps: int, deadline: float, econ: Economics) -> float:
    """rho_T: exact W1 service breakdown radius on the training sample."""
    elapsed = route_data.model.hours(route_data.train).sum(axis=1)
    return wasserstein_service_breakdown_radius(elapsed - econ.allowance_step_h * steps, deadline,
                                                1.0 - econ.service)


def min_steps(route_data: RouteData, deadline: float, econ: Economics) -> int | None:
    """Smallest allowance meeting the DR service certificate rho_T >= eps_T, or None."""
    for m in range(econ.allowance_max_steps + 1):
        if service_radius(route_data, m, deadline, econ) >= econ.eps_service_h - 1e-12:
            return m
    return None


# ----------------------------------------------------------------------------- records
@dataclass
class Candidate:
    policy: Policy
    premium: float
    cost_target: float
    base: CCGResult | None
    derived: bool
    empirical_cost: float


@dataclass(frozen=True)
class RunConfig:
    master_seed: int
    sep_time_limit: float = 30.0
    max_iter: int = 40
    n_boot: int = 2_000
    gate_seed: int = 7
    select_service_lcb: float = 0.0   # screening selection margin: require service LCB >= this (0 = gate only)


def gate_spec(econ: Economics, n_boot: int) -> GateSpec:
    return GateSpec(gamma_h=econ.gamma_h, beta=econ.beta, service=econ.service,
                    alpha=econ.alpha, n_boot=n_boot)


def truth_metrics(rd: RouteData, policy: Policy, deadline: float, product: Product,
                  econ: Economics) -> dict[str, float]:
    o = evaluate(rd.model, policy, rd.truth, product, econ)
    cong = rd.truth_congested
    return dict(truth_es=es_alpha(o.excess, econ.alpha), truth_breach=float((o.excess > 0).mean()),
                truth_service=float(1.0 - o.late(deadline).mean()), truth_activation=float(o.fire.mean()),
                truth_cost=float(o.cost.mean()),
                truth_breach_congested=float((o.excess[cong] > 0).mean()) if cong.any() else np.nan,
                truth_breach_normal=float((o.excess[~cong] > 0).mean()) if (~cong).any() else np.nan,
                truth_n=int(len(o.z)))


def test_metrics(rd: RouteData, policy: Policy, deadline: float, product: Product,
                 econ: Economics) -> dict[str, float]:
    outs = [evaluate(rd.model, policy, X, product, econ) for X in rd.test]
    return dict(test_es_mean=float(np.mean([es_alpha(o.excess, econ.alpha) for o in outs])),
                test_breach_mean=float(np.mean([(o.excess > 0).mean() for o in outs])),
                test_service_mean=float(np.mean([1 - o.late(deadline).mean() for o in outs])),
                test_cost_mean=float(np.mean([o.cost.mean() for o in outs])))


def nominal_cap_rows(ci: CorridorInstance, product: Product) -> list[dict]:
    """How close the undisrupted nominal voyage sits to the quality cap, per route."""
    rows = []
    for rid, rd in ci.routes.items():
        h = rd.model.nominal_total()
        post = float(rd.model.h0[rd.model.post].sum())
        pre = h - post
        rows.append(dict(Corridor=ci.corridor.corridor_id, Route=rid, Nominal_h=round(h, 1),
                         Cap_SEH=product.cap_h,
                         z_nominal_std=round(h, 1), z_nominal_ratio_std=round(h / product.cap_h, 3),
                         Headroom_std_h=round(product.cap_h - h, 1),
                         z_nominal_postInt=round(pre + product.ratio * post, 1) if rd.model.is_hub else np.nan,
                         z_nominal_allInt=round(product.ratio * h, 1),
                         Headroom_allInt_h=round(product.cap_h - product.ratio * h, 1),
                         Train_mean_elapsed_h=round(float(rd.model.hours(rd.train).sum(1).mean()), 1)))
    return rows


# ----------------------------------------------------------------------------- stage 1
def erm_benchmark(ci: CorridorInstance, catalogs: dict[str, list[Trigger]], msteps: dict[str, int | None],
                  product: Product, econ: Economics) -> tuple[float, list[dict]]:
    """Empirical benchmark C_ERM and a row per (route, trigger, u) for the log."""
    best = np.inf
    rows = []
    for rid, rd in ci.routes.items():
        m = msteps[rid]
        for trig in catalogs[rid]:
            for u in (STD, INT):
                if m is None:
                    rows.append(dict(Route=rid, Trigger=trig.label, u_pre=u, m_min=None, Emp_Cost=np.nan,
                                     Emp_ES=np.nan, ERM_Feasible=False))
                    continue
                o = evaluate(rd.model, Policy(rid, u, trig, m), rd.train, product, econ)
                es = es_alpha(o.excess, econ.alpha)
                ok = es <= econ.gamma_h + 1e-9
                rows.append(dict(Route=rid, Trigger=trig.label, u_pre=u, m_min=m, Emp_Cost=float(o.cost.mean()),
                                 Emp_ES=es, ERM_Feasible=ok))
                if ok:
                    best = min(best, float(o.cost.mean()))
    return best, rows


def _ladder(base: CCGResult, rd: RouteData, product: Product, econ: Economics, premium: float) -> list[Candidate]:
    pol = Policy(rd.model.route_id, base.u_pre, base.trigger, base.steps)
    out = [Candidate(pol, premium, base.cost_target, base, False, base.empirical_cost)]
    emp = base.empirical_cost
    for m in range(base.steps + 1, econ.allowance_max_steps + 1):
        emp += econ.allowance_price_per_step
        if emp > base.cost_target + 1e-9:
            break
        out.append(Candidate(Policy(pol.route_id, pol.u_pre, pol.trigger, m), premium,
                             base.cost_target, base, True, emp))
    return out


def _quick_infeasible(rd: RouteData, trig: Trigger, m: int, product: Product, econ: Economics,
                      max_target: float) -> bool:
    """True if no u_pre can meet empirical ES or the largest cost target (master certainly infeasible)."""
    for u in (STD, INT):
        o = evaluate(rd.model, Policy(rd.model.route_id, u, trig, m), rd.train, product, econ)
        if es_alpha(o.excess, econ.alpha) <= econ.gamma_h + 1e-9 and o.cost.mean() <= max_target + 1e-9:
            return False
    return True


# ----------------------------------------------------------------------------- run
def policy_seed(gate_seed: int, folds: str, pol: Policy) -> list[int]:
    """Deterministic bootstrap seed of a (folds, damage-relevant policy) pair.

    The same policy therefore gets the same ES bound in the pipeline and in
    the comparator, and allowance variants share their (identical) bound.
    """
    tag = f"{folds}|{pol.route_id}|{pol.trigger.kind}|{pol.trigger.tau:.6f}|{pol.u_pre}"
    return [int(gate_seed), zlib.crc32(tag.encode())]


def screen_eval(rd: RouteData, pol: Policy, deadline: float, product: Product, econ: Economics,
                spec: GateSpec, gate_seed: int, folds: str = "screen") -> dict:
    """Pooled and t gates of ``pol`` on the screening (or confirmation) folds."""
    Xs = rd.screen if folds == "screen" else rd.confirm
    outs = [evaluate(rd.model, pol, X, product, econ) for X in Xs]
    rng = np.random.default_rng(policy_seed(gate_seed, folds, pol))
    return {**pooled_gate(outs, deadline, spec, rng), **t_gate(outs, deadline, spec)}


def run_corridor(env: gp.Env, ci: CorridorInstance, product: Product, econ: Economics,
                 cfg: RunConfig) -> dict[str, object]:
    """Full pipeline for one corridor. Returns tables and the selected-policy record."""
    if econ.trigger_timing != "clairvoyant" or econ.hub_freight_delta_usd != 0.0 or econ.deadline_rule == "route_own":
        raise NotImplementedError("the robust pipeline's separation MILPs assume clairvoyant trigger timing, equal "
                                  "freight and one deadline per corridor; declare trigger_timing='clairvoyant', "
                                  "hub_freight_delta_usd=0 and a corridor deadline rule to run it")
    if any(rd.model.mo_index is not None for rd in ci.routes.values()):
        raise NotImplementedError("the robust pipeline (separation MILPs) does not model the r2 origin-roll "
                                  "coordinate M_o; use the short-list screen or set origin_roll=False")
    t_start = time.perf_counter()
    spec = gate_spec(econ, cfg.n_boot)
    D = ci.deadline
    cid = ci.corridor.corridor_id
    catalogs = {rid: trigger_catalog(rd.model, rd.train, rd.support) for rid, rd in ci.routes.items()}
    msteps = {rid: min_steps(rd, D, econ) for rid, rd in ci.routes.items()}
    c_erm, erm_rows = erm_benchmark(ci, catalogs, msteps, product, econ)
    targets = {d: (1.0 + d) * c_erm for d in econ.cost_premiums}

    # ---- stage 1: robust-satisficing catalog
    t_ccg = time.perf_counter()
    cand_rows: list[dict] = []
    candidates: list[Candidate] = []
    engines_used = 0
    for rid, rd in ci.routes.items():
        if msteps[rid] is None or not np.isfinite(c_erm):
            continue
        for trig in catalogs[rid]:
            if _quick_infeasible(rd, trig, msteps[rid], product, econ, max(targets.values())):
                for d, T in targets.items():
                    cand_rows.append(dict(Corridor=cid, Route=rid, Trigger=trig.label, Tau=trig.tau,
                                          Premium=d, Cost_Target=T, Status="infeasible (empirical precheck)"))
                continue
            eng = RouteTriggerCCG(env, rd.model, trig, rd.train, rd.support, product, econ, msteps[rid],
                                  sep_time_limit=cfg.sep_time_limit, max_iter=cfg.max_iter)
            engines_used += 1
            for d, T in targets.items():
                res = eng.solve(T)
                cand_rows.append(dict(Corridor=cid, Route=rid, Trigger=trig.label, Tau=trig.tau, Premium=d,
                                      Cost_Target=T, Status=res.status, u_pre=res.u_pre, Steps=res.steps,
                                      k_c=res.k_c, k_q=res.k_q, eta=res.eta,
                                      Cost_Envelope_UB=res.cost_envelope_ub,
                                      Quality_Envelope_UB=res.quality_envelope_ub,
                                      Empirical_Cost=res.empirical_cost, Empirical_ES=res.empirical_es,
                                      Iterations=res.iterations, Max_Sep_Gap_Cost=res.max_gap_cost,
                                      Max_Sep_Gap_Quality=res.max_gap_quality,
                                      Max_Cost_Violation=res.max_cost_violation,
                                      Max_Quality_Violation=res.max_quality_violation,
                                      Cuts_Cost=res.n_cuts_cost, Cuts_Quality=res.n_cuts_quality,
                                      Sep_Solves=res.n_sep_solves, Sep_Timeouts=res.n_sep_timeouts,
                                      Solve_Time_s=res.solve_time))
                if res.certified:
                    candidates.extend(_ladder(res, rd, product, econ, d))
            eng.dispose()
    t_ccg = time.perf_counter() - t_ccg

    # ---- stage 2: screening (pooled gate) on every candidate variant
    t_scr = time.perf_counter()
    seen: dict[tuple, dict] = {}
    screen_rows = []
    for c in candidates:
        key = (c.policy.route_id, c.policy.trigger, c.policy.u_pre, c.policy.steps)
        if key not in seen:
            seen[key] = screen_eval(ci.routes[c.policy.route_id], c.policy, D, product, econ, spec,
                                    cfg.gate_seed)
        m = seen[key]
        screen_rows.append(dict(Corridor=cid, Policy=c.policy.label(), Premium=c.premium,
                                Cost_Target=c.cost_target, Derived=c.derived, Train_Emp_Cost=c.empirical_cost,
                                k_c_base=c.base.k_c if c.base else np.nan, **m))
    passing = [(c, seen[(c.policy.route_id, c.policy.trigger, c.policy.u_pre, c.policy.steps)])
               for c in candidates]
    passing = [(c, m) for c, m in passing if m["passed"] and m["service_lcb"] >= cfg.select_service_lcb - 1e-12]
    t_scr = time.perf_counter() - t_scr

    sel: dict[str, object] = dict(Corridor=cid, Label=ci.corridor.label, Deadline_h=D, C_ERM=c_erm,
                                  N_Candidates=len(candidates), N_Screen_Pass=len(passing))
    selected: Candidate | None = None
    recert: CCGResult | None = None
    if not np.isfinite(c_erm) or not candidates:
        sel.update(Verdict="reject", Stage="model")
        # diagnostic: best ERM-infeasible design by empirical ES
        diag = min((r for r in erm_rows if r["m_min"] is not None), key=lambda r: (r["Emp_ES"], r["Emp_Cost"]),
                   default=None)
        if diag is not None:
            trig = next(t for t in catalogs[diag["Route"]] if t.label == diag["Trigger"])
            selected = Candidate(Policy(diag["Route"], diag["u_pre"], trig, diag["m_min"]), np.nan, np.nan,
                                 None, False, diag["Emp_Cost"])
    elif not passing:
        sel.update(Verdict="reject", Stage="screen")
        allm = [(c, seen[(c.policy.route_id, c.policy.trigger, c.policy.u_pre, c.policy.steps)]) for c in candidates]
        selected, _ = min(allm, key=lambda cm: (3 - cm[1]["pass_quality"] - cm[1]["pass_service"]
                                                - cm[1]["pass_breach"], cm[1]["es_ucb"], cm[1]["cost"]))
    else:
        selected, scr = min(passing, key=lambda cm: (cm[1]["cost"], cm[0].cost_target,
                                                     cm[0].base.k_c if cm[0].base else np.inf))
        pol = selected.policy
        rd = ci.routes[pol.route_id]
        eng = RouteTriggerCCG(env, rd.model, pol.trigger, rd.train, rd.support, product, econ,
                              msteps[pol.route_id], fixed_u=pol.u_pre, fixed_steps=pol.steps,
                              sep_time_limit=cfg.sep_time_limit, max_iter=cfg.max_iter)
        recert = eng.solve(selected.cost_target)
        eng.dispose()
        if not recert.certified:
            sel.update(Verdict="reject", Stage="certification")
        else:
            conf = screen_eval(rd, pol, D, product, econ, spec, cfg.gate_seed, "confirm")
            sel.update({f"Confirm_{k}": v for k, v in conf.items()})
            sel.update(Verdict="deploy" if conf["passed"] else "reject",
                       Stage="deploy" if conf["passed"] else "confirmation",
                       Confirm_t_gate_verdict="pass" if conf["t_passed"] else "fail")

    if selected is not None:
        pol = selected.policy
        rd = ci.routes[pol.route_id]
        scr = screen_eval(rd, pol, D, product, econ, spec, cfg.gate_seed)
        base = recert if recert is not None else selected.base
        sel.update(Route=pol.route_id, Route_Kind=rd.model.spec.kind, Trigger=pol.trigger.kind,
                   Tau_h=pol.trigger.tau, u_pre="int" if pol.u_pre else "std",
                   Allowance_h=econ.allowance_step_h * pol.steps, Premium=selected.premium,
                   Cost_Target=selected.cost_target, Policy=pol.label(),
                   k_c_usd_per_h=base.k_c if base else np.nan, k_q=base.k_q if base else np.nan,
                   k_c_dQ=(base.k_c / product.kappa_std) if base else np.nan,
                   Recert_Status=recert.status if recert else "not run",
                   Recert_Max_Gap_Cost=recert.max_gap_cost if recert else np.nan,
                   Recert_Max_Gap_Quality=recert.max_gap_quality if recert else np.nan,
                   Recert_Cost_Envelope_UB=recert.cost_envelope_ub if recert else np.nan,
                   Recert_Quality_Envelope_UB=recert.quality_envelope_ub if recert else np.nan,
                   rho_T_h=service_radius(rd, pol.steps, D, econ),
                   Train_Emp_Cost=selected.empirical_cost,
                   **{f"Screen_{k}": v for k, v in scr.items()},
                   **truth_metrics(rd, pol, D, product, econ), **test_metrics(rd, pol, D, product, econ))
    n_unc = sum(r.get("Status") == "uncertified_time_limit" for r in cand_rows)
    n_unc += int(recert is not None and recert.status == "uncertified_time_limit")
    sel.update(N_Uncertified_TimeLimit=n_unc,
               Sep_Timeouts=sum(int(r.get("Sep_Timeouts", 0) or 0) for r in cand_rows),
               Time_CCG_s=t_ccg, Time_Screen_s=t_scr, Engines=engines_used,
               Time_Total_s=time.perf_counter() - t_start)
    return dict(selected=sel, candidates=cand_rows, screen=screen_rows, erm=erm_rows,
                route_best=route_diagnostics(ci, catalogs, msteps, product, econ, spec, cfg),
                comparator=comparator(ci, product, econ, spec, cfg, msteps))


# ----------------------------------------------------------------------------- diagnostics
def route_diagnostics(ci: CorridorInstance, catalogs, msteps, product: Product, econ: Economics,
                      spec: GateSpec, cfg: RunConfig) -> list[dict]:
    """Per route: best training-ES policy and its truth metrics (explains route choice)."""
    rows = []
    for rid, rd in ci.routes.items():
        m = msteps[rid] if msteps[rid] is not None else econ.allowance_max_steps
        best = None
        for trig in catalogs[rid]:
            for u in (STD, INT):
                pol = Policy(rid, u, trig, m)
                o = evaluate(rd.model, pol, rd.train, product, econ)
                key = (es_alpha(o.excess, econ.alpha), o.cost.mean())
                if best is None or key < best[0]:
                    best = (key, pol)
        (es, cost), pol = best
        rows.append(dict(Corridor=ci.corridor.corridor_id, Route=rid, m_min=msteps[rid],
                         N_Triggers=len(catalogs[rid]), Train_M_counts=str(np.bincount(
                             rd.train[:, rd.model.m_index].astype(int), minlength=3).tolist()) if rd.model.is_hub else "-",
                         Best_Train_ES_Policy=pol.label(), Best_Train_ES=es, Train_Cost=cost,
                         Roll_p_exo=(f"{rd.rolls.p_exo_normal:.3f}/{rd.rolls.p_exo_congested:.3f}" if rd.rolls else "-"),
                         Roll_p_endo=(f"{rd.rolls.p_endo_normal:.3f}/{rd.rolls.p_endo_congested:.3f}" if rd.rolls else "-"),
                         **truth_metrics(rd, pol, ci.deadline, product, econ)))
    return rows


def comparator(ci: CorridorInstance, product: Product, econ: Economics, spec: GateSpec,
               cfg: RunConfig, msteps, include_miss: bool = False) -> dict[str, object]:
    """Constant cooling x allowance ladder x routes, full cost, same screening folds and gate.

    ``include_miss`` adds the miss-only trigger (post-hub intensive iff M >= 1) to the list.
    """
    D = ci.deadline
    evals = []
    for rid, rd in ci.routes.items():
        if rd.model.is_hub:
            s_lo, s_hi = rd.support.signal_range(rd.model)
            settings = [(u, Trigger("never", s_hi + 1.0, False)) for u in (STD, INT)] + \
                       [(u, Trigger("always", s_lo - 1.0, True)) for u in (STD, INT)]
            if include_miss:
                settings += [(u, Trigger("miss", s_hi + 1.0, True)) for u in (STD, INT)]
        else:
            settings = [(u, DIRECT_TRIGGER) for u in (STD, INT)]
        for u, trig in settings:
            for m in range(econ.allowance_max_steps + 1):
                pol = Policy(rid, u, trig, m)
                evals.append((pol, screen_eval(rd, pol, D, product, econ, spec, cfg.gate_seed)))
    passing = [(p, g) for p, g in evals if g["passed"] and g["service_lcb"] >= cfg.select_service_lcb - 1e-12]
    out: dict[str, object] = dict(Corridor=ci.corridor.corridor_id, N_Candidates=len(evals), N_Pass=len(passing))
    if not passing:
        out.update(Verdict="reject", Stage="screen")
        best, g = min(evals, key=lambda pg: (3 - pg[1]["pass_quality"] - pg[1]["pass_service"]
                                             - pg[1]["pass_breach"], pg[1]["es_ucb"], pg[1]["cost"]))
    else:
        best, g = min(passing, key=lambda pg: pg[1]["cost"])
        rd = ci.routes[best.route_id]
        conf = screen_eval(rd, best, D, product, econ, spec, cfg.gate_seed, "confirm")
        out.update(Verdict="deploy" if conf["passed"] else "reject",
                   Stage="deploy" if conf["passed"] else "confirmation",
                   **{f"Confirm_{k}": v for k, v in conf.items()})
    rd = ci.routes[best.route_id]
    out.update(Policy=best.label(), Route=best.route_id, u_pre="int" if best.u_pre else "std", Tau_h=best.trigger.tau,
               Post=best.trigger.kind, Allowance_h=econ.allowance_step_h * best.steps,
               Screen_Cost=g["cost"], Screen_ES_UCB=g["es_ucb"], Screen_Service_LCB=g["service_lcb"],
               Screen_Breach_UCB=g["breach_ucb"], **truth_metrics(rd, best, D, product, econ))
    return out


def truth_oracle(ci: CorridorInstance, product: Product, econ: Economics,
                 classes: tuple[str, ...] = ("never", "always", "miss", "delay_or_miss", "direct")) -> dict:
    """Truth-optimal policy within a class (diagnostic only; uses the truth population).

    For every (route, trigger in ``classes``, u_pre) the cheapest allowance meeting
    truth service >= target is found; the policy is truth-feasible if also truth
    ES <= Gamma and breach <= beta. Returns the cheapest truth-feasible policy.
    """
    best = None
    D = ci.deadline
    for rid, rd in ci.routes.items():
        cat = [t for t in trigger_catalog(rd.model, rd.train, rd.support) if t.kind in classes]
        for trig in cat:
            for u in (STD, INT):
                o = evaluate(rd.model, Policy(rid, u, trig, 0), rd.truth, product, econ)
                es, br = es_alpha(o.excess, econ.alpha), float((o.excess > 0).mean())
                if es > econ.gamma_h + 1e-9 or br > econ.beta + 1e-9:
                    continue
                for m in range(econ.allowance_max_steps + 1):
                    svc = float(np.mean(o.elapsed - econ.allowance_step_h * m <= D))
                    if svc >= econ.service - 1e-12:
                        cost = float(o.cost.mean()) + econ.allowance_price_per_step * m
                        if best is None or cost < best["cost"]:
                            best = dict(cost=cost, policy=Policy(rid, u, trig, m).label(), kind=trig.kind,
                                        es=es, breach=br, service=svc, activation=float(o.fire.mean()))
                        break
    return best or dict(cost=np.nan, policy="none truth-feasible", kind="none", es=np.nan, breach=np.nan,
                        service=np.nan, activation=np.nan)
