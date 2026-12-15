"""Linear route model: uncertainty coordinates -> stage hours.

For every route the realised stage hours are ``H = h0 + A x`` where ``x`` are
the route's primitive uncertainty coordinates (hours, plus the integer number
``M`` of missed onward sailings on hub routes). Simulation, the separation
MILPs and the master cuts all use this one representation.

Hub route coordinates: (orig_dev, feeder_dev, dep_dev, onward_dev, dest_dev, M)
    origin dwell = P_o + orig_dev
    feeder leg   = T_1 + feeder_dev
    hub dwell    = B + dep_dev - (orig_dev + feeder_dev) + 168 M
    onward leg   = T_2 + onward_dev
    dest dwell   = P_d + dest_dev
The pre-hub delay observed at the hub is S = orig_dev + feeder_dev. A feeder
that is late but makes its connection leaves on the same onward vessel, so its
lateness shortens the hub dwell; physical exposure only grows through M and
the onward vessel's own deviation. Support coupling: hub dwell >= MCT.

Direct route coordinates: (orig_dev, sail_dev, dest_dev).

Revision r2 options (``DelayParams``):
    * ``headway_rule = "per_leg_same" / "per_leg_all"``: the 168 above becomes
      h_hub = 168 / k of the onward leg (same-carrier / all documented weekly
      services); ``"fixed"`` uses ``params.headway``.
    * ``origin_roll = True``: every route, direct included, gets a last
      coordinate ``M_o`` (missed first-leg sailings at the origin) and
          origin dwell = P_o + orig_dev + h_o M_o,
      with h_o = 168 / k of the first leg (per_leg_*) or ``params.origin_headway``.
      The rolled box is re-booked through, so S and the hub connection are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import DelayParams
from dataclasses import replace

from .network import LEGS, RouteSpec, searoute_nm


@dataclass(frozen=True)
class RouteModel:
    """Linear stage-hour model of one route."""
    spec: RouteSpec
    coord_names: tuple[str, ...]
    stage_names: tuple[str, ...]
    h0: np.ndarray                 # (stages,)
    A: np.ndarray                  # (stages, coords)
    post: np.ndarray               # (stages,) bool, post-hub stage
    signal: np.ndarray             # (coords,) S = signal @ x
    weights: np.ndarray            # (coords,) ground-metric weight (hours per unit)
    m_index: int | None
    hub_stage: int | None
    mct: float
    nominal_sources: tuple[str, ...]
    metric: str = "total"          # "total": metric on M; "exogenous_roll": metric on R = M - M_endo
    mo_index: int | None = None    # origin missed-sailing coordinate (r2 origin_roll), None if absent

    @property
    def route_id(self) -> str:
        return self.spec.route_id

    @property
    def is_hub(self) -> bool:
        return self.m_index is not None

    @property
    def n_coords(self) -> int:
        return len(self.coord_names)

    def hours(self, X: np.ndarray) -> np.ndarray:
        """Stage hours, shape (n, stages)."""
        return self.h0[None, :] + np.asarray(X, float) @ self.A.T

    def signal_of(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float) @ self.signal

    def nominal_total(self) -> float:
        return float(self.h0.sum())

    @property
    def headway(self) -> float:
        """Re-protection delay per missed onward sailing at the hub (hours)."""
        return float(self.A[self.hub_stage, self.m_index])

    @property
    def origin_headway(self) -> float:
        """Re-protection delay per missed first-leg sailing at the origin (hours)."""
        if self.mo_index is None:
            raise ValueError(f"{self.route_id} has no origin missed-sailing coordinate")
        return float(self.A[0, self.mo_index])

    def missed_any(self, X: np.ndarray) -> np.ndarray:
        """True where the box missed at least one sailing (hub or origin)."""
        X = np.atleast_2d(np.asarray(X, float))
        out = np.zeros(len(X), bool)
        if self.m_index is not None:
            out |= X[:, self.m_index] >= 0.5
        if self.mo_index is not None:
            out |= X[:, self.mo_index] >= 0.5
        return out

    def dwell0(self, X: np.ndarray) -> np.ndarray:
        """Hub dwell if no sailing were missed: B + dep - S."""
        X = np.atleast_2d(np.asarray(X, float))
        return self.hours(X)[:, self.hub_stage] - self.headway * X[:, self.m_index]

    def endogenous_misses(self, X: np.ndarray, max_missed: int = 2, tie_tol: float = 0.0) -> np.ndarray:
        """Sailings missed because the feeder arrived after the connection window.

        ``tie_tol = 0`` is the generator's strict rule; a positive tolerance counts
        the tie set as missed (the closure the separation MILP uses).
        """
        d0 = self.dwell0(X)
        m = np.zeros(len(d0), int)
        for k in range(1, max_missed + 1):
            m = np.where(d0 + (k - 1) * self.headway < self.mct + tie_tol, k, m)
        return m

    def metric_coords(self, X: np.ndarray) -> np.ndarray:
        """Coordinates the ground metric is charged on.

        ``total``: the missed-sailing count M itself (stage-1 behaviour).
        ``exogenous_roll``: M is replaced by the exogenous roll count R = M - M_endo(x),
        so pushing S across the connection boundary costs only the hours moved.
        """
        X = np.atleast_2d(np.asarray(X, float))
        if not self.is_hub or self.metric == "total":
            return X
        Y = X.copy()
        endo = self.endogenous_misses(X, tie_tol=1e-6)
        Y[:, self.m_index] = np.maximum(X[:, self.m_index] - endo, 0)
        return Y

    def distance(self, x: np.ndarray, x_n: np.ndarray) -> float:
        a, b = self.metric_coords(x)[0], self.metric_coords(x_n)[0]
        return float(np.sum(self.weights * np.abs(a - b)))


def hub_headway(spec: RouteSpec, params: DelayParams) -> float:
    """Delay to the next eligible onward departure after a missed hub sailing (hours)."""
    if spec.hub is None:
        raise ValueError("direct routes have no hub")
    if params.headway_rule != "fixed":
        return LEGS[spec.legs[1]].reprotection_hours(params.headway_rule.removeprefix("per_leg_"))
    return float(params.headway)


def origin_headway(spec: RouteSpec, params: DelayParams) -> float:
    """Delay to the next eligible first-leg departure after a missed origin sailing (hours)."""
    if params.headway_rule != "fixed":
        return LEGS[spec.legs[0]].reprotection_hours(params.headway_rule.removeprefix("per_leg_"))
    return float(params.origin_headway)


def with_origin_roll(model: RouteModel, h_o: float) -> RouteModel:
    """Append the origin missed-sailing coordinate M_o (origin dwell += h_o * M_o)."""
    col = np.zeros((model.A.shape[0], 1))
    col[0, 0] = h_o
    return replace(model, coord_names=model.coord_names + ("M_o",), A=np.hstack([model.A, col]),
                   signal=np.append(model.signal, 0.0), weights=np.append(model.weights, h_o),
                   mo_index=model.n_coords)


def build_route_model(spec: RouteSpec, params: DelayParams, searoute_fn=searoute_nm) -> RouteModel:
    """Assemble the linear model of a candidate route (with M_o if ``params.origin_roll``)."""
    model = _base_route_model(spec, params, searoute_fn)
    if params.origin_roll:
        model = with_origin_roll(model, origin_headway(spec, params))
    return model


def _base_route_model(spec: RouteSpec, params: DelayParams, searoute_fn=searoute_nm) -> RouteModel:
    p_o = params.origin_dwell_planned
    p_d = params.dest_planned(spec.dest)
    if spec.hub is None:
        leg = LEGS[spec.legs[0]]
        t, how = leg.nominal_hours(searoute_fn)
        return RouteModel(
            spec=spec,
            coord_names=("orig_dev", "sail_dev", "dest_dev"),
            stage_names=("origin_dwell", "sail", "dest_dwell"),
            h0=np.array([p_o, t, p_d]),
            A=np.eye(3),
            post=np.zeros(3, bool),
            signal=np.zeros(3),
            weights=np.ones(3),
            m_index=None, hub_stage=None, mct=params.mct,
            nominal_sources=("origin_dwell_planned", how, "dest_dwell_planned"),
        )
    feeder, onward = LEGS[spec.legs[0]], LEGS[spec.legs[1]]
    t1, how1 = feeder.nominal_hours(searoute_fn)
    t2, how2 = onward.nominal_hours(searoute_fn)
    h_hub = hub_headway(spec, params)
    A = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [-1, -1, 1, 0, 0, h_hub],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
    ], dtype=float)
    return RouteModel(
        spec=spec,
        coord_names=("orig_dev", "feeder_dev", "dep_dev", "onward_dev", "dest_dev", "M"),
        stage_names=("origin_dwell", "feeder", "hub_dwell", "onward", "dest_dwell"),
        h0=np.array([p_o, t1, params.buffer_for(spec.hub), t2, p_d]),
        A=A,
        post=np.array([False, False, True, True, True]),
        signal=np.array([1, 1, 0, 0, 0, 0], dtype=float),
        weights=np.array([1, 1, 1, 1, 1, h_hub], dtype=float),
        m_index=5, hub_stage=2, mct=params.mct,
        nominal_sources=("origin_dwell_planned", how1, "hub_buffer", how2, "dest_dwell_planned"),
        metric=params.metric_mode,
    )


@dataclass(frozen=True)
class Support:
    """Box support of the route coordinates (M box is {0..max_missed})."""
    lo: np.ndarray
    hi: np.ndarray

    def contains(self, X: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        X = np.asarray(X, float)
        return np.all((X >= self.lo - tol) & (X <= self.hi + tol), axis=1)

    def signal_range(self, route: RouteModel) -> tuple[float, float]:
        s = route.signal
        lo = float(np.sum(np.where(s > 0, s * self.lo, s * self.hi)))
        hi = float(np.sum(np.where(s > 0, s * self.hi, s * self.lo)))
        return lo, hi


def physical_floors(route: RouteModel, params: DelayParams) -> np.ndarray:
    """Lowest physically admissible value of each coordinate."""
    floors = []
    for name in route.coord_names:
        if name == "orig_dev":
            floors.append(params.origin_dwell_floor - params.origin_dwell_planned)
        elif name == "dest_dev":
            floors.append(params.dest_dwell_floor - route.h0[-1])
        elif name in ("sail_dev", "feeder_dev", "onward_dev"):
            stage = route.coord_names.index(name)
            floors.append(-params.sea_floor_frac * route.h0[stage] - 3 * 7.4)
        elif name in ("M", "M_o"):
            floors.append(0.0)
        else:
            floors.append(-np.inf)
    return np.array(floors, float)


def build_support(route: RouteModel, samples: list[np.ndarray], params: DelayParams) -> Support:
    """Support box: data min/max extended ``support_factor`` x away from zero, floored physically."""
    X = np.vstack(samples)
    f = params.support_factor
    lo = np.minimum(X.min(axis=0) * f, 0.0)
    hi = np.maximum(X.max(axis=0) * f, 0.0)
    lo = np.maximum(lo, np.minimum(physical_floors(route, params), X.min(axis=0)))
    for idx in (route.m_index, route.mo_index):
        if idx is not None:
            lo[idx] = 0.0
            hi[idx] = float(params.max_missed)
    return Support(lo=lo, hi=hi)
