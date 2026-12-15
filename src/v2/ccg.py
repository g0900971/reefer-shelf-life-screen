"""Robust-satisficing CCG for a fixed route and trigger (instance v2).

Master (lexicographic: k_c, then k_q = lam / (1 - alpha), then cost):

    F + p_b m + (1/N) sum_n s_n <= T_C
    s_n >= Q(x', u, a') - k_c d(x', x_n)           (x', a') in cost pool of n
    eta + 1/((1-alpha) N) sum_n v_n <= Gamma,   eta >= 0
    v_n >= Y(x', u, a') - eta - lam d(x', x_n),  v_n >= 0   (quality pool of n)
    u in {0,1} pre-hub (direct: whole-voyage) setting, m in [m_min, m_max]

Every stored perturbation keeps the post-hub action a' of the region it was
found in, so the trigger -- not the optimiser -- fixes the action at every
cut. With the route fixed, Q and Y are affine in u for a stored x', so cuts
are linear. With eta >= 0 the quality constraint is ES_alpha(Y^+) <= Gamma,
the quantity the simulation gates measure.

Convergence is certified against the separation ObjBound:
    F + p_b m + (1/N) sum_n max_r ObjBound^c_{n,r} <= T_C + tol_c
    eta + 1/((1-alpha) N) sum_n max_r ObjBound^q_{n,r} <= Gamma + tol_q
Cost and quality pools are kept separate; both use the same trigger map.
Pools are valid for any cost target, so they are reused across the premium
frontier.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .policy import Trigger, fire, first_stage_cost, second_stage, es_alpha
from .products import Economics, Product
from .routes import RouteModel, Support
from .separation import Region, RegionalSeparator, regions_for

TOL_COST = 1e-2      # USD
TOL_QUALITY = 1e-4   # SEH


@dataclass
class Cut:
    x: np.ndarray
    action: int
    q: tuple[float, float]     # Q at u = 0, 1
    y: tuple[float, float]     # Y = z - cap at u = 0, 1
    d: float


@dataclass(frozen=True)
class CCGResult:
    route_id: str
    trigger: Trigger
    cost_target: float
    status: str                 # "certified", "infeasible", "not_converged", "uncertified_time_limit"
    u_pre: int = -1
    steps: int = -1
    k_c: float = float("nan")   # USD per hour of transport
    lam: float = float("nan")
    k_q: float = float("nan")   # SEH of ES per hour of transport
    eta: float = float("nan")
    cost_envelope_ub: float = float("nan")
    quality_envelope_ub: float = float("nan")
    empirical_cost: float = float("nan")
    empirical_es: float = float("nan")
    iterations: int = 0
    max_gap_cost: float = float("nan")
    max_gap_quality: float = float("nan")
    max_cost_violation: float = float("nan")
    max_quality_violation: float = float("nan")
    n_cuts_cost: int = 0
    n_cuts_quality: int = 0
    n_sep_solves: int = 0
    n_sep_timeouts: int = 0
    sep_time: float = 0.0
    solve_time: float = 0.0

    @property
    def certified(self) -> bool:
        return self.status == "certified"


class RouteTriggerCCG:
    """CCG engine for one (route, trigger); call :meth:`solve` per cost target."""

    def __init__(self, env: gp.Env, route: RouteModel, trigger: Trigger, X_train: np.ndarray,
                 support: Support, product: Product, econ: Economics, m_min: int,
                 fixed_u: int | None = None, fixed_steps: int | None = None,
                 sep_time_limit: float = 30.0, max_iter: int = 40) -> None:
        self.env, self.route, self.trigger = env, route, trigger
        self.X = np.asarray(X_train, float)
        self.N = len(self.X)
        self.support, self.product, self.econ = support, product, econ
        self.m_min, self.fixed_u, self.fixed_steps = m_min, fixed_u, fixed_steps
        self.sep_time_limit, self.max_iter = sep_time_limit, max_iter
        self.regions: list[Region] = regions_for(route, trigger, support)
        self._seps: dict[tuple[int, int, str, int], RegionalSeparator] = {}
        self.cost_pool: list[list[Cut]] = [[] for _ in range(self.N)]
        self.qual_pool: list[list[Cut]] = [[] for _ in range(self.N)]
        acts = fire(route, trigger, self.X).astype(int)
        for n in range(self.N):
            self._add_cut(self.cost_pool, n, self.X[n], int(acts[n]))
            self._add_cut(self.qual_pool, n, self.X[n], int(acts[n]))

    # ------------------------------------------------------------------ cuts
    def _distance(self, x: np.ndarray, n: int) -> float:
        return self.route.distance(x, self.X[n])

    def _make_cut(self, n: int, x: np.ndarray, action: int) -> Cut:
        qs, ys = [], []
        for u in (0, 1):
            post = np.array([action if self.route.is_hub else u])
            loss = second_stage(self.route, x[None, :], u, post, self.product, self.econ)
            qs.append(float(loss.q[0]))
            ys.append(float(loss.z[0] - self.product.cap_h))
        return Cut(x=x.copy(), action=action, q=(qs[0], qs[1]), y=(ys[0], ys[1]), d=self._distance(x, n))

    def _add_cut(self, pool: list[list[Cut]], n: int, x: np.ndarray, action: int) -> bool:
        for c in pool[n]:
            if c.action == action and np.allclose(c.x, x, atol=1e-7, rtol=0):
                return False
        pool[n].append(self._make_cut(n, x, action))
        return True

    def _sep(self, n: int, r: int, kind: str, u: int) -> RegionalSeparator:
        key = (n, r, kind, u)
        if key not in self._seps:
            self._seps[key] = RegionalSeparator(self.env, self.route, self.regions[r], kind, u, self.X[n],
                                                self.support, self.product, self.econ, self.sep_time_limit)
        return self._seps[key]

    def dispose(self) -> None:
        for s in self._seps.values():
            s.dispose()
        self._seps.clear()

    # ---------------------------------------------------------------- master
    def _solve_master(self, cost_target: float):
        econ, N = self.econ, self.N
        alpha = econ.alpha
        m = gp.Model("rmp", env=self.env)
        m.setParam("OutputFlag", 0)
        m.setParam("Threads", 1)
        m.setParam("MIPGap", 0.0)
        m.setParam("MIPGapAbs", 0.0)
        m.setParam("FeasibilityTol", 1e-9)
        m.setParam("IntFeasTol", 1e-9)
        if self.fixed_u is None:
            u = m.addVar(vtype=GRB.BINARY, name="u_pre")
        else:
            u = m.addVar(lb=self.fixed_u, ub=self.fixed_u, name="u_pre")
        lo_m = self.m_min if self.fixed_steps is None else self.fixed_steps
        hi_m = econ.allowance_max_steps if self.fixed_steps is None else self.fixed_steps
        steps = m.addVar(lb=lo_m, ub=hi_m, vtype=GRB.INTEGER, name="steps")
        k = m.addVar(lb=0.0, name="k_c")
        lam = m.addVar(lb=0.0, name="lam")
        zmax = float(np.max([c.y for pool in self.qual_pool for c in pool])) + self.product.cap_h
        eta = m.addVar(lb=0.0, ub=max(zmax, 1.0) * 10.0, name="eta")
        s = m.addVars(N, lb=-GRB.INFINITY, name="s")
        v = m.addVars(N, lb=0.0, name="v")
        fs = econ.freight_usd + econ.allowance_price_per_step * steps
        m.addConstr(fs + gp.quicksum(s[n] for n in range(N)) / N <= cost_target, name="cost_target")
        m.addConstr(eta + gp.quicksum(v[n] for n in range(N)) / ((1 - alpha) * N) <= econ.gamma_h,
                    name="es_target")
        for n in range(N):
            for c in self.cost_pool[n]:
                m.addConstr(s[n] >= c.q[0] + (c.q[1] - c.q[0]) * u - c.d * k)
            for c in self.qual_pool[n]:
                m.addConstr(v[n] >= c.y[0] + (c.y[1] - c.y[0]) * u - eta - c.d * lam)
        m.ModelSense = GRB.MINIMIZE
        m.setObjectiveN(k, index=0, priority=3, abstol=0.0, reltol=0.0, name="k_c")
        m.setObjectiveN(lam, index=1, priority=2, abstol=0.0, reltol=0.0, name="lam")
        m.setObjectiveN(fs + gp.quicksum(s[n] for n in range(N)) / N, index=2, priority=1,
                        abstol=0.0, reltol=0.0, name="cost")
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            status = m.Status
            m.dispose()
            return None, status
        sol = dict(u=int(round(u.X)), steps=int(round(steps.X)), k=k.X, lam=lam.X, eta=eta.X,
                   s=np.array([s[n].X for n in range(N)]), v=np.array([v[n].X for n in range(N)]))
        m.dispose()
        return sol, GRB.OPTIMAL

    # ------------------------------------------------------------------- CCG
    def empirical(self, u: int, steps: int) -> tuple[float, float]:
        on = fire(self.route, self.trigger, self.X)
        loss = second_stage(self.route, self.X, u, on, self.product, self.econ)
        return (first_stage_cost(steps, self.econ) + float(loss.q.mean()),
                es_alpha(loss.excess, self.econ.alpha))

    def solve(self, cost_target: float) -> CCGResult:
        """Run CCG to certification (or failure) at acceptable-cost target ``cost_target``."""
        t0 = time.perf_counter()
        econ, N = self.econ, self.N
        n_solves, sep_time = 0, 0.0
        sol = None
        for it in range(1, self.max_iter + 1):
            sol, status = self._solve_master(cost_target)
            if sol is None:
                return CCGResult(self.route.route_id, self.trigger, cost_target, "infeasible",
                                 iterations=it, n_sep_solves=n_solves, sep_time=sep_time,
                                 n_cuts_cost=sum(map(len, self.cost_pool)),
                                 n_cuts_quality=sum(map(len, self.qual_pool)),
                                 solve_time=time.perf_counter() - t0)
            u, k, lam, eta = sol["u"], sol["k"], sol["lam"], sol["eta"]
            ub_c = np.full(N, -np.inf)
            ub_q = np.full(N, -np.inf)
            gap_c = gap_q = 0.0
            viol_c = viol_q = -np.inf
            timeouts = 0
            added = False
            for n in range(N):
                for r in range(len(self.regions)):
                    rc = self._sep(n, r, "cost", u).solve(k)
                    rq = self._sep(n, r, "quality", u).solve(lam, eta)
                    n_solves += 2
                    sep_time += rc.runtime + rq.runtime
                    timeouts += int(rc.timed_out) + int(rq.timed_out)
                    if rc.timed_out:
                        ub_c[n] = max(ub_c[n], rc.bound)
                    elif rc.feasible:
                        ub_c[n] = max(ub_c[n], rc.bound)
                        gap_c = max(gap_c, rc.gap)
                        cut = self._make_cut(n, rc.x, self.regions[r].action)
                        val = cut.q[u] - k * cut.d
                        viol_c = max(viol_c, rc.bound - sol["s"][n])
                        if val > sol["s"][n] + TOL_COST:
                            added |= self._add_cut(self.cost_pool, n, rc.x, self.regions[r].action)
                    if rq.timed_out:
                        ub_q[n] = max(ub_q[n], rq.bound)
                    elif rq.feasible:
                        ub_q[n] = max(ub_q[n], rq.bound)
                        gap_q = max(gap_q, rq.gap)
                        cut = self._make_cut(n, rq.x, self.regions[r].action)
                        val = max(cut.y[u] - eta, 0.0) - lam * cut.d
                        viol_q = max(viol_q, rq.bound - sol["v"][n])
                        if val > sol["v"][n] + TOL_QUALITY:
                            added |= self._add_cut(self.qual_pool, n, rq.x, self.regions[r].action)
            fs = first_stage_cost(sol["steps"], econ)
            env_c = fs + float(np.mean(ub_c))
            env_q = eta + float(np.sum(np.maximum(ub_q, 0.0))) / ((1 - econ.alpha) * N)
            ok = env_c <= cost_target + TOL_COST and env_q <= econ.gamma_h + TOL_QUALITY
            if ok or not added:
                emp_c, emp_es = self.empirical(u, sol["steps"])
                # a separation without incumbent (after retry) never yields "certified"
                status = ("uncertified_time_limit" if timeouts else
                          "certified" if ok else "not_converged")
                return CCGResult(
                    self.route.route_id, self.trigger, cost_target, status, n_sep_timeouts=timeouts,
                    u_pre=u, steps=sol["steps"], k_c=k, lam=lam, k_q=lam / (1 - econ.alpha), eta=eta,
                    cost_envelope_ub=env_c, quality_envelope_ub=env_q,
                    empirical_cost=emp_c, empirical_es=emp_es, iterations=it,
                    max_gap_cost=gap_c, max_gap_quality=gap_q,
                    max_cost_violation=float(viol_c), max_quality_violation=float(viol_q),
                    n_cuts_cost=sum(map(len, self.cost_pool)), n_cuts_quality=sum(map(len, self.qual_pool)),
                    n_sep_solves=n_solves, sep_time=sep_time, solve_time=time.perf_counter() - t0)
        emp_c, emp_es = self.empirical(sol["u"], sol["steps"])
        return CCGResult(self.route.route_id, self.trigger, cost_target, "not_converged",
                         u_pre=sol["u"], steps=sol["steps"], k_c=sol["k"], lam=sol["lam"],
                         k_q=sol["lam"] / (1 - econ.alpha), eta=sol["eta"],
                         empirical_cost=emp_c, empirical_es=emp_es, iterations=self.max_iter,
                         n_sep_solves=n_solves, sep_time=sep_time, solve_time=time.perf_counter() - t0)
