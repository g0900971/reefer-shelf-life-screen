"""Assemble a v2 corridor instance: routes, scenario roles, supports, deadline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calibration import DelayParams
from .generator import (NetworkDraw, RollProbabilities, calibrate_roll, draw_network,
                        role_rng, route_coordinates)
from .network import CORRIDORS, Corridor, candidate_routes
from .routes import RouteModel, Support, build_route_model, build_support

from .products import DEADLINE_RULES


@dataclass(frozen=True)
class RoleSizes:
    n_train: int = 30
    n_fold: int = 200
    n_screen: int = 5
    n_confirm: int = 5
    n_test_sets: int = 5
    n_test: int = 500
    n_truth: int = 100_000


@dataclass(frozen=True)
class ScenarioRoles:
    """Disjoint fresh draws, one seed stream per role and index."""
    training: NetworkDraw
    support: NetworkDraw
    screen: tuple[NetworkDraw, ...]
    confirm: tuple[NetworkDraw, ...]
    test: tuple[NetworkDraw, ...]
    truth: NetworkDraw


def draw_roles(params: DelayParams, master_seed: int, sizes: RoleSizes = RoleSizes(),
               replicate: int = 0, truth_params: DelayParams | None = None) -> ScenarioRoles:
    """Draw every scenario role from its own seed stream.

    Training is normal-regime (as in v1); every other role is mixed-regime.
    ``replicate`` gives fresh training, support, screening, confirmation and
    test draws; the truth population never depends on it (one fixed truth).
    ``truth_params`` (default ``params``) lets a stress test change the truth
    population only.
    """
    r = int(replicate)
    tp = params if truth_params is None else truth_params
    return ScenarioRoles(
        training=draw_network(sizes.n_train, role_rng(master_seed, "training", 0, r), params, "normal"),
        support=draw_network(params.n_support, role_rng(master_seed, "support", 0, r), params, "mixed"),
        screen=tuple(draw_network(sizes.n_fold, role_rng(master_seed, "screen", i, r), params, "mixed")
                     for i in range(sizes.n_screen)),
        confirm=tuple(draw_network(sizes.n_fold, role_rng(master_seed, "confirm", i, r), params, "mixed")
                      for i in range(sizes.n_confirm)),
        test=tuple(draw_network(sizes.n_test, role_rng(master_seed, "test", i, r), params, "mixed")
                   for i in range(sizes.n_test_sets)),
        truth=draw_network(sizes.n_truth, role_rng(master_seed, "truth"), tp, "mixed"),
    )


@dataclass
class RouteData:
    model: RouteModel
    rolls: RollProbabilities | None
    train: np.ndarray
    support: Support
    screen: list[np.ndarray]
    confirm: list[np.ndarray]
    test: list[np.ndarray]
    truth: np.ndarray
    truth_congested: np.ndarray


@dataclass
class CorridorInstance:
    """A corridor with its routes and delivery promise.

    ``deadline`` is the corridor-wide D (NaN under the route-own rule); ``route_deadlines``
    gives the promise per route, which every evaluation must use via :meth:`deadline_of`.
    """
    corridor: Corridor
    routes: dict[str, RouteData]
    deadline: float
    params: DelayParams = field(repr=False)
    route_deadlines: dict[str, float] = field(default_factory=dict)

    def deadline_of(self, route_id: str) -> float:
        return self.route_deadlines.get(route_id, self.deadline)


def training_deadline(routes: dict[str, RouteData], percentile: float) -> float:
    """D = percentile of training elapsed hours pooled over the corridor's routes (v1 rule)."""
    elapsed = np.concatenate([rd.model.hours(rd.train).sum(axis=1) for rd in routes.values()])
    return float(np.percentile(elapsed, 100.0 * percentile))


def contract_deadline(corr: Corridor, params: DelayParams, slack_h: float) -> float:
    """D = planned gate-in to gate-out hours of the corridor's documented direct service + ``slack_h``.

    Independent of the candidate route set and of any scenario draw.

    Raises:
        ValueError: if the corridor has no documented direct service.
    """
    direct = [s for s in candidate_routes(corr) if s.hub is None]
    if not direct:
        raise ValueError(f"{corr.corridor_id}: no documented direct service, contract deadline undefined")
    return build_route_model(direct[0], params).nominal_total() + float(slack_h)


def route_own_deadline(model: RouteModel, slack_h: float) -> float:
    """Route-own promise: the route's own planned gate-in to gate-out transit + ``slack_h``."""
    return model.nominal_total() + float(slack_h)


def build_corridor(corr: Corridor, params: DelayParams, roles: ScenarioRoles, master_seed: int,
                   deadline_percentile: float = 0.75, route_set: str = "all",
                   deadline_rule: str = "contract", deadline_slack_h: float = 72.0) -> CorridorInstance:
    """Assemble a corridor. ``route_set="hub_only"`` drops direct routes (an O-D pair with no
    direct service); under the training rule the deadline is then pooled over the hub routes only.
    ``deadline_rule="contract"`` uses :func:`contract_deadline` instead."""
    if route_set not in ("all", "hub_only"):
        raise ValueError("route_set must be 'all' or 'hub_only'")
    if deadline_rule not in DEADLINE_RULES:
        raise ValueError(f"deadline_rule must be one of {DEADLINE_RULES}")
    routes: dict[str, RouteData] = {}
    specs = [s for s in candidate_routes(corr) if route_set == "all" or s.hub is not None]
    for spec in specs:
        model = build_route_model(spec, params)
        rolls = calibrate_roll(model, params, master_seed) if model.is_hub else None

        def coords(draw: NetworkDraw) -> np.ndarray:
            return route_coordinates(model, draw, params, rolls)

        train = coords(roles.training)
        sup_x = coords(roles.support)
        support = build_support(model, [sup_x, train], params)
        if not support.contains(train).all():
            raise AssertionError("training sample outside the support")
        congested = (roles.truth.port_congested[spec.hub] if spec.hub
                     else roles.truth.regional_congested)
        routes[spec.route_id] = RouteData(
            model=model, rolls=rolls, train=train, support=support,
            screen=[coords(d) for d in roles.screen], confirm=[coords(d) for d in roles.confirm],
            test=[coords(d) for d in roles.test], truth=coords(roles.truth),
            truth_congested=np.asarray(congested))
    if deadline_rule == "route_own":
        per = {rid: route_own_deadline(rd.model, deadline_slack_h) for rid, rd in routes.items()}
        return CorridorInstance(corr, routes, float("nan"), params, per)
    D = (contract_deadline(corr, params, deadline_slack_h) if deadline_rule == "contract"
         else training_deadline(routes, deadline_percentile))
    return CorridorInstance(corr, routes, D, params, {rid: D for rid in routes})


def corridor_by_id(cid: str) -> Corridor:
    return next(c for c in CORRIDORS if c.corridor_id == cid)
