"""Policy class, trigger catalog and vectorized policy evaluation (instance v2).

Policy class on a hub route: pre-hub cooling ``u_pre`` is a first-stage choice;
post-hub cooling (hub dwell and every later stage) is intensive iff
``S > tau`` or (``use_miss`` and ``M >= 1``). On a direct route there is no
hub action: one cooling setting ``u_pre`` covers the whole voyage.

Catalog on a hub route (relative to the support Xi, not the training sample):
    never      : tau > max_Xi S, use_miss False   (post-hub always standard)
    always     : tau < min_Xi S, use_miss True    (post-hub always intensive)
    miss       : tau > max_Xi S, use_miss True    (intensive iff a sailing is missed)
    delay_or_miss(tau) for every behaviour-changing tau on the training sample:
               the mid-gaps between consecutive distinct S values of training
               samples with M = 0 (mid-gap placement keeps every training atom
               as far as possible from the switching surface).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .products import Economics, Product
from .routes import RouteModel, Support

STD, INT = 0, 1


@dataclass(frozen=True)
class Trigger:
    kind: str           # "direct", "never", "always", "miss", "delay_or_miss"
    tau: float
    use_miss: bool

    @property
    def label(self) -> str:
        if self.kind == "delay_or_miss":
            return f"delay_or_miss(tau={self.tau:.2f}h)"
        return self.kind


DIRECT_TRIGGER = Trigger("direct", float("nan"), False)


@dataclass(frozen=True)
class Policy:
    route_id: str
    u_pre: int
    trigger: Trigger
    steps: int

    def label(self) -> str:
        pre = "int" if self.u_pre else "std"
        if self.trigger.kind == "direct":
            return f"{self.route_id} cool={pre} +{12 * self.steps}h"
        return f"{self.route_id} pre={pre} {self.trigger.label} +{12 * self.steps}h"


def fire(route: RouteModel, trigger: Trigger, X: np.ndarray) -> np.ndarray:
    """Post-hub intensive indicator (all False on a direct route)."""
    n = len(X)
    if not route.is_hub:
        return np.zeros(n, bool)
    s = route.signal_of(X)
    on = s > trigger.tau
    if trigger.use_miss:
        on = on | (X[:, route.m_index] >= 0.5)
    return on


def stage_actions(route: RouteModel, u_pre: int, post_action: np.ndarray) -> np.ndarray:
    """Cooling action per (scenario, stage): 1 = intensive."""
    n = len(post_action)
    if not route.is_hub:
        return np.full((n, len(route.stage_names)), int(u_pre))
    pre = np.full(n, int(u_pre))
    return np.where(route.post[None, :], post_action[:, None].astype(int), pre[:, None])


@dataclass(frozen=True)
class Loss:
    """Per-scenario second-stage quantities."""
    hours: np.ndarray        # (n, stages)
    z: np.ndarray            # damage in SEH
    excess: np.ndarray       # (z - cap)^+
    cooling: np.ndarray
    fee: np.ndarray
    spoil: np.ndarray

    @property
    def q(self) -> np.ndarray:
        return self.cooling + self.fee + self.spoil

    @property
    def y(self) -> np.ndarray:
        return self.excess


def reveal_offset(route: RouteModel, trigger: Trigger, X: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Hours into the hub dwell before a fired trigger is KNOWN (non-anticipative timing).

    A feeder delay (S > tau) is known on hub arrival (offset 0). A missed onward sailing,
    endogenous or exogenous, is revealed when the booked onward vessel departs, i.e. after
    the no-miss dwell B + dep - S (clipped to [0, realised hub dwell]): an endogenous miss
    depends on that vessel's departure, which is not known on arrival.
    """
    n = len(X)
    if not route.is_hub:
        return np.zeros(n)
    on_arrival = route.signal_of(X) > trigger.tau
    hub = route.hours(X)[:, route.hub_stage]
    late = np.clip(route.dwell0(X), 0.0, hub)
    return np.where(on & ~on_arrival, late, 0.0)


def second_stage(route: RouteModel, X: np.ndarray, u_pre: int, post_action: np.ndarray,
                 product: Product, econ: Economics, offset: np.ndarray | None = None) -> Loss:
    """Second-stage loss for explicit post-hub actions (used by cuts and simulation).

    ``offset`` (hours, per scenario): the first ``offset`` hours of the hub dwell still run at
    the pre-hub setpoint because the trigger is not yet known (None = clairvoyant, from arrival).
    """
    X = np.atleast_2d(np.asarray(X, float))
    post_action = np.asarray(post_action, int).reshape(-1)
    H = route.hours(X)
    act = stage_actions(route, u_pre, post_action)
    rho = np.where(act == INT, product.ratio, 1.0)
    rate = np.where(act == INT, econ.cool_int_per_day(product), econ.cool_std_per_day) / 24.0
    z = np.sum(rho * H, axis=1)
    cooling = np.sum(rate * H, axis=1)
    if offset is not None and route.is_hub:
        k = route.hub_stage
        rho_pre = product.ratio if u_pre == INT else 1.0
        rate_pre = (econ.cool_int_per_day(product) if u_pre == INT else econ.cool_std_per_day) / 24.0
        off = np.asarray(offset, float)
        z = z + off * (rho_pre - rho[:, k])
        cooling = cooling + off * (rate_pre - rate[:, k])
    fee = (econ.setpoint_fee_usd * (post_action != int(u_pre))) if route.is_hub else np.zeros(len(X))
    excess = np.maximum(z - product.cap_h, 0.0)
    spoil = np.minimum(econ.pi_z(product) * excess, product.value_usd)
    return Loss(H, z, excess, cooling, fee.astype(float), spoil)


def first_stage_cost(steps: int, econ: Economics, is_hub: bool = False) -> float:
    """Freight of the route type plus the allowance price."""
    return econ.freight(is_hub) + econ.allowance_price_per_step * steps


@dataclass(frozen=True)
class Outcomes:
    z: np.ndarray
    excess: np.ndarray
    cost: np.ndarray
    arrival: np.ndarray       # compliance score: physical elapsed - allowance
    elapsed: np.ndarray       # physical gate-in to gate-out hours
    fire: np.ndarray

    def late(self, deadline: float) -> np.ndarray:
        return self.arrival > deadline


def evaluate(route: RouteModel, policy: Policy, X: np.ndarray, product: Product,
             econ: Economics) -> Outcomes:
    """Simulate ``policy`` on route coordinates ``X``."""
    X = np.atleast_2d(np.asarray(X, float))
    on = fire(route, policy.trigger, X)
    offset = (reveal_offset(route, policy.trigger, X, on)
              if econ.trigger_timing == "non_anticipative" else None)
    loss = second_stage(route, X, policy.u_pre, on, product, econ, offset)
    elapsed = loss.hours.sum(axis=1)
    cost = first_stage_cost(policy.steps, econ, route.is_hub) + loss.q
    return Outcomes(z=loss.z, excess=loss.excess, cost=cost,
                    arrival=elapsed - econ.allowance_step_h * policy.steps,
                    elapsed=elapsed, fire=on)


def trigger_catalog(route: RouteModel, X_train: np.ndarray, support: Support) -> list[Trigger]:
    """Catalog of post-hub triggers for ``route`` (see module docstring)."""
    if not route.is_hub:
        return [DIRECT_TRIGGER]
    s_lo, s_hi = support.signal_range(route)
    cat = [Trigger("never", s_hi + 1.0, False),
           Trigger("always", s_lo - 1.0, True),
           Trigger("miss", s_hi + 1.0, True)]
    m0 = X_train[:, route.m_index] < 0.5
    atoms = np.unique(np.round(route.signal_of(X_train[m0]), 9))
    mids = 0.5 * (atoms[:-1] + atoms[1:])
    cat.extend(Trigger("delay_or_miss", float(t), True) for t in mids)
    return cat


def es_alpha(excess: np.ndarray, alpha: float) -> float:
    """ES_alpha of a nonnegative excess sample (upper-tail mean of mass 1 - alpha)."""
    s = np.sort(np.asarray(excess, float))
    n = len(s)
    tail = 1.0 - alpha
    k = n * tail
    whole = int(np.floor(k + 1e-12))
    frac = k - whole
    top = s[::-1]
    total = top[:whole].sum() + (frac * top[whole] if whole < n and frac > 1e-12 else 0.0)
    return float(total / k)


def empirical_es(excess: np.ndarray, alpha: float) -> float:
    """Empirical ES via the Rockafellar-Uryasev minimum (equals ``es_alpha``)."""
    return es_alpha(excess, alpha)
