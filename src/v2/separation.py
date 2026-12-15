"""Regional worst-case separation subproblems (instance v2).

For a fixed route, trigger and pre-hub cooling ``u_pre``, the deployed rule
partitions the support into regions on which the post-hub action is fixed:

    use_miss:  R0  = {M = 0, S <= tau}  -> standard
               R1a = {M = 0, S >= tau}  -> intensive
               R1b = {M >= 1}           -> intensive
    no miss:   R0  = {S <= tau} -> standard,  R1 = {S >= tau} -> intensive
    direct:    one region, the first-stage setting throughout.

Regions are closed and overlap on the tie set S = tau, so taking the worst
regional supremum hands the adversary the less favourable action there.

Each regional problem is a small MILP over the route coordinates ``x`` (M
integer) within the support box and the hub coupling (hub dwell >= MCT):

    cost:     max  cooling(x) + fee + min(pi_z (z(x) - cap)^+, V) - k  d(x, x_n)
    quality:  max  (z(x) - cap - eta)^+                         - lam d(x, x_n)

with d(x, x') = sum_j w_j |x_j - x'_j| (hours; w_M = 168). The capped spoilage
loss and the positive part each need one binary. Models are persistent: only
the transport price (k or lam) and eta change between CCG iterations. Solves
use MIPGap = MIPGapAbs = 0 with a time limit; the result carries ObjBound so
convergence can be tested against the bound, not the incumbent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .policy import INT, STD, Trigger, stage_actions
from .products import Economics, Product
from .routes import RouteModel, Support


@dataclass(frozen=True)
class Region:
    name: str
    action: int                 # post-hub action on the region (direct: unused)
    m_lb: float
    m_ub: float
    s_le: float | None = None   # S <= s_le
    s_ge: float | None = None   # S >= s_ge


def regions_for(route: RouteModel, trigger: Trigger, support: Support) -> list[Region]:
    """Trigger regions with box-empty ones removed."""
    if not route.is_hub:
        return [Region("all", STD, 0.0, 0.0)]
    m_hi = float(support.hi[route.m_index])
    tau = float(trigger.tau)
    if trigger.use_miss:
        regs = [Region("R0", STD, 0.0, 0.0, s_le=tau), Region("R1a", INT, 0.0, 0.0, s_ge=tau),
                Region("R1b", INT, 1.0, m_hi)]
    else:
        regs = [Region("R0", STD, 0.0, m_hi, s_le=tau), Region("R1", INT, 0.0, m_hi, s_ge=tau)]
    s_lo, s_hi = support.signal_range(route)
    keep = []
    for r in regs:
        if r.s_le is not None and r.s_le < s_lo - 1e-9:
            continue
        if r.s_ge is not None and r.s_ge > s_hi + 1e-9:
            continue
        if r.m_lb > r.m_ub:
            continue
        keep.append(r)
    return keep


@dataclass(frozen=True)
class SepResult:
    feasible: bool
    value: float
    bound: float
    x: np.ndarray | None
    status: int
    runtime: float
    timed_out: bool = False     # no incumbent even after the retry: only the bound is known

    @property
    def gap(self) -> float:
        if self.timed_out:
            return float("inf")
        return self.bound - self.value if self.feasible else 0.0


SOLVER_PARAMS = dict(OutputFlag=0, MIPGap=0.0, MIPGapAbs=0.0, IntFeasTol=1e-9,
                     FeasibilityTol=1e-9, OptimalityTol=1e-9, Threads=1)


def _box_range(coef: np.ndarray, const: float, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    low = const + float(np.sum(np.minimum(coef * lo, coef * hi)))
    high = const + float(np.sum(np.maximum(coef * lo, coef * hi)))
    return low, high


class RegionalSeparator:
    """Persistent MILP for one (sample, region, kind, u_pre)."""

    def __init__(self, env: gp.Env, route: RouteModel, region: Region, kind: str, u_pre: int,
                 x_n: np.ndarray, support: Support, product: Product, econ: Economics,
                 time_limit: float = 30.0) -> None:
        if kind not in ("cost", "quality"):
            raise ValueError("kind must be 'cost' or 'quality'")
        self.kind = kind
        self.region = region
        self.route = route
        m = gp.Model(f"sep_{kind}_{region.name}", env=env)
        for key, val in SOLVER_PARAMS.items():
            m.setParam(key, val)
        m.setParam("TimeLimit", time_limit)
        lo, hi = support.lo.copy(), support.hi.copy()
        if route.is_hub:
            lo[route.m_index] = max(lo[route.m_index], region.m_lb)
            hi[route.m_index] = min(hi[route.m_index], region.m_ub)
        x = []
        for j, name in enumerate(route.coord_names):
            vt = GRB.INTEGER if j == route.m_index else GRB.CONTINUOUS
            x.append(m.addVar(lb=lo[j], ub=hi[j], vtype=vt, name=name))
        t = [m.addVar(lb=0.0, name=f"t_{name}") for name in route.coord_names]
        metric_vars = list(x)
        metric_ref = np.asarray(route.metric_coords(x_n)[0], float)
        if route.is_hub and route.metric == "exogenous_roll":
            metric_vars[route.m_index] = self._add_endogenous_link(m, route, x, support)
        for j in range(route.n_coords):
            m.addConstr(t[j] >= metric_vars[j] - float(metric_ref[j]), name=f"abs_up_{j}")
            m.addConstr(t[j] >= float(metric_ref[j]) - metric_vars[j], name=f"abs_dn_{j}")
        if route.is_hub:
            sig = gp.quicksum(float(route.signal[j]) * x[j] for j in range(route.n_coords) if route.signal[j])
            if region.s_le is not None:
                m.addConstr(sig <= region.s_le, name="region_s_le")
            if region.s_ge is not None:
                m.addConstr(sig >= region.s_ge, name="region_s_ge")
            hrow = route.A[route.hub_stage]
            m.addConstr(float(route.h0[route.hub_stage])
                        + gp.quicksum(float(hrow[j]) * x[j] for j in range(route.n_coords) if hrow[j])
                        >= route.mct, name="hub_dwell_ge_mct")
        act = stage_actions(route, u_pre, np.array([region.action]))[0]
        rho = np.where(act == INT, product.ratio, 1.0)
        rate = np.where(act == INT, econ.cool_int_per_day(product), econ.cool_std_per_day) / 24.0
        zc = rho @ route.A                         # z = z0 + zc . x
        z0 = float(rho @ route.h0)
        z_expr = z0 + gp.quicksum(float(zc[j]) * x[j] for j in range(route.n_coords) if zc[j])
        zmin, zmax = _box_range(zc, z0, lo, hi)
        cap = product.cap_h
        self.eta = None
        if kind == "cost":
            cc = rate @ route.A
            c0 = float(rate @ route.h0)
            fee = econ.setpoint_fee_usd if (route.is_hub and region.action != u_pre) else 0.0
            pi = econ.pi_z(product)
            big = max(cap - zmin, 0.0) + 1.0
            w = m.addVar(vtype=GRB.BINARY, name="spoil_on")
            loss = m.addVar(lb=0.0, ub=product.value_usd, name="spoil")
            m.addConstr(loss <= product.value_usd * w, name="spoil_cap")
            m.addConstr(loss <= pi * (z_expr - cap) + pi * big * (1 - w), name="spoil_ramp")
            base = c0 + fee + gp.quicksum(float(cc[j]) * x[j] for j in range(route.n_coords) if cc[j]) + loss
        else:
            self.eta = m.addVar(lb=0.0, ub=0.0, name="eta")
            big = zmax + cap + 1.0
            w = m.addVar(vtype=GRB.BINARY, name="pos_on")
            p = m.addVar(lb=0.0, name="excess_over_eta")
            m.addConstr(p <= z_expr - cap - self.eta + big * (1 - w), name="pos_part")
            m.addConstr(p <= big * w, name="pos_zero")
            base = p
        m.setObjective(base, GRB.MAXIMIZE)
        self.model, self.x, self.t = m, x, t
        self.weights = route.weights
        self.time_limit = time_limit

    @staticmethod
    def _add_endogenous_link(m: gp.Model, route: RouteModel, x: list, support: Support):
        """Exogenous roll count R and M = min(M_cap, M_endo(x) + R), M_endo exact via binaries.

        e_k = 1 iff dwell0 + (k-1) H <= MCT (closed at the tie, so the adversary
        may pick either side of the connection boundary there).
        """
        mi, hs = route.m_index, route.hub_stage
        hw = route.headway
        m_cap = float(support.hi[mi])
        coef = route.A[hs].copy()
        coef[mi] = 0.0
        d0 = float(route.h0[hs]) + gp.quicksum(float(coef[j]) * x[j] for j in range(route.n_coords) if coef[j])
        d_lo, d_hi = _box_range(coef, float(route.h0[hs]), support.lo, support.hi)
        r = m.addVar(lb=0.0, ub=m_cap, vtype=GRB.INTEGER, name="R_exo")
        es = []
        for k in range(1, int(m_cap) + 1):
            e = m.addVar(vtype=GRB.BINARY, name=f"endo_{k}")
            shift = (k - 1) * hw
            big_up = max(d_hi + shift - route.mct, 0.0) + 1.0
            big_dn = max(route.mct - d_lo - shift, 0.0) + 1.0
            m.addConstr(d0 + shift <= route.mct + big_up * (1 - e), name=f"endo_{k}_on")
            m.addConstr(d0 + shift >= route.mct - big_dn * e, name=f"endo_{k}_off")
            if es:
                m.addConstr(e <= es[-1], name=f"endo_{k}_nested")
            es.append(e)
        total = gp.quicksum(es) + r
        big = m_cap + len(es) + 1.0
        g = m.addVar(vtype=GRB.BINARY, name="m_capped")
        mv = x[mi]
        m.addConstr(mv <= total, name="m_le_total")
        m.addConstr(mv >= total - big * g, name="m_ge_total")
        m.addConstr(mv >= m_cap * g, name="m_cap_on")
        m.addConstr(total >= m_cap * g, name="cap_needs_total")
        m.addConstr(total <= m_cap + big * g, name="uncapped_total")
        return r

    def solve(self, price: float, eta: float = 0.0) -> SepResult:
        """Maximise loss - price * d(x, x_n) (and set eta for the quality kind)."""
        for tj, wj in zip(self.t, self.weights):
            tj.Obj = -float(price) * float(wj)
        if self.eta is not None:
            self.eta.LB = self.eta.UB = float(eta)
        t0 = time.perf_counter()
        m = self.model
        m.optimize()
        if m.Status == GRB.INF_OR_UNBD:
            m.setParam("DualReductions", 0)
            m.optimize()
        rt = time.perf_counter() - t0
        if m.Status == GRB.INFEASIBLE:
            return SepResult(False, -np.inf, -np.inf, None, m.Status, rt)
        if m.SolCount == 0:
            # retry once with a 4x longer limit before giving up
            m.setParam("TimeLimit", 4.0 * self.time_limit)
            m.optimize()
            m.setParam("TimeLimit", self.time_limit)
            rt = time.perf_counter() - t0
            if m.Status == GRB.INFEASIBLE:
                return SepResult(False, -np.inf, -np.inf, None, m.Status, rt)
            if m.SolCount == 0:
                bound = float(m.ObjBound) if m.Status in (GRB.TIME_LIMIT, GRB.INTERRUPTED) else float("inf")
                return SepResult(True, -np.inf, bound, None, m.Status, rt, timed_out=True)
        x = np.array([v.X for v in self.x])
        if self.route.is_hub:
            x[self.route.m_index] = round(x[self.route.m_index])
        return SepResult(True, float(m.ObjVal), float(m.ObjBound), x, m.Status, rt)

    def dispose(self) -> None:
        self.model.dispose()
