"""Scenario generator for instance v2.

One *network draw* realises every port regime and every primitive deviation
of the whole network for ``n`` scenarios, so all routes of a corridor are
evaluated on common random numbers. Route coordinates (and the missed-sailing
count M) are then derived per route.

Dependence structure: a regional regime G ~ Bernoulli(p_congested) is drawn per
scenario; each port follows G with probability ``coupling`` and otherwise draws
its own regime with the same marginal. Given its regime, every vessel call and
container dwell is independent (port-specific idiosyncratic variation). The
endogenous missed connection adds network propagation at the hub.

Seed streams: every scenario role (training, support, screen fold i, confirm
fold i, test set i, truth, calibration) gets its own ``SeedSequence`` built
from ``(master_seed, role_id, index)``, so roles are disjoint fresh draws, not
resamples of a shared library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import DelayParams
from .network import LEGS, PORTS, Leg
from .routes import RouteModel

ROLE_IDS: dict[str, int] = {
    "calibration": 1, "training": 2, "support": 3, "screen": 4,
    "confirm": 5, "test": 6, "truth": 7, "opchar": 8,
}
REGIMES = ("mixed", "normal", "congested")


def role_rng(master_seed: int, role: str, index: int = 0, replicate: int = 0) -> np.random.Generator:
    """Independent generator for (role, index, replicate); distinct roles never share a stream.

    ``replicate = 0`` reproduces the stage-1 streams exactly; replicates >= 1 add
    a fourth entropy word, giving fresh disjoint draws per replication.
    """
    if role not in ROLE_IDS:
        raise ValueError(f"unknown role {role!r}")
    words = [int(master_seed), ROLE_IDS[role], int(index)]
    if replicate:
        words.append(int(replicate))
    return np.random.default_rng(np.random.SeedSequence(words))


@dataclass(frozen=True)
class NetworkDraw:
    """Primitive deviations for ``n`` scenarios of the whole network."""
    n: int
    regional_congested: np.ndarray
    port_congested: dict[str, np.ndarray]
    components: dict[str, np.ndarray]


def _port_keys() -> list[str]:
    return sorted(PORTS)


def leg_nominal(leg: Leg) -> float:
    return leg.nominal_hours()[0]


def _wait_dev(rng: np.random.Generator, port: str, congested: np.ndarray, params: DelayParams,
              common: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Berthing lateness of one vessel call relative to the normal-regime plan.

    At a hub, a share ``hub_wait_common`` of the (exponential) waiting time is a
    queue component common to every vessel calling there in the scenario, so a
    late feeder and its onward vessel tend to be late together. The mean wait
    is unchanged.
    """
    p = PORTS[port]
    is_hub = p.role == "hub"
    mu_n = params.wait_mean(p.region, is_hub, False)
    mu_c = params.wait_mean(p.region, is_hub, True)
    mu = np.where(congested, mu_c, mu_n)
    own = rng.exponential(1.0, congested.shape[0])
    if is_hub and common is not None and port in common:
        w = params.hub_wait_common
        own = w * common[port] + (1.0 - w) * own
    wait = own * mu
    if params.pareto_share > 0:
        wait = wait * _pareto_shock(rng, congested.shape[0], params)
    return wait - mu_n


def _pareto_shock(rng: np.random.Generator, n: int, params: DelayParams) -> np.ndarray:
    """Multiplicative shock: 1 + Lomax(alpha) on a ``pareto_share`` of draws, else 1."""
    hit = rng.random(n) < params.pareto_share
    return np.where(hit, 1.0 + rng.pareto(params.pareto_alpha, n), 1.0)


def draw_network(n: int, rng: np.random.Generator, params: DelayParams,
                 regime: str = "mixed", nominal: dict[str, float] | None = None) -> NetworkDraw:
    """Draw ``n`` network scenarios.

    Args:
        n: number of scenarios.
        rng: generator of the scenario role.
        params: delay parameters.
        regime: "mixed" (regional regime ~ Bernoulli(p_congested)), or
            "normal" / "congested" to force every port into one regime.
        nominal: leg_id -> nominal sailing hours (defaults to the network's).
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    nominal = nominal or {k: leg_nominal(v) for k, v in LEGS.items()}
    if regime == "mixed":
        regional = rng.random(n) < params.p_congested
    else:
        regional = np.full(n, regime == "congested")
    port_cong: dict[str, np.ndarray] = {}
    for key in _port_keys():
        follow = rng.random(n) < params.coupling
        own = rng.random(n) < params.p_congested
        port_cong[key] = regional.copy() if regime != "mixed" else np.where(follow, regional, own)

    comp: dict[str, np.ndarray] = {}
    common: dict[str, np.ndarray] | None = None
    if params.hub_wait_common > 0:
        common = {h: rng.exponential(1.0, n) for h in sorted(p for p, v in PORTS.items() if v.role == "hub")}
    for port in sorted(p for p, v in PORTS.items() if v.role == "origin"):
        g = port_cong[port]
        dev = rng.normal(0.0, params.origin_yard_sd, n) + _wait_dev(rng, port, g, params)
        comp[f"orig:{port}"] = np.maximum(dev, params.origin_dwell_floor - params.origin_dwell_planned)
    for leg_id in sorted(LEGS):
        leg = LEGS[leg_id]
        t = nominal[leg_id]
        dev = np.maximum(rng.normal(0.0, params.sea_cv * t, n), -params.sea_floor_frac * t)
        for call in leg.intermediate_calls:
            dev = dev + _wait_dev(rng, call, port_cong[call], params, common)
        dev = dev + _wait_dev(rng, leg.dest, port_cong[leg.dest], params, common)
        comp[f"leg:{leg_id}"] = dev
    for leg_id in sorted(k for k, v in LEGS.items() if PORTS[v.origin].role == "hub"):
        hub = LEGS[leg_id].origin
        comp[f"dep:{leg_id}"] = (_wait_dev(rng, hub, port_cong[hub], params, common)
                                 + rng.normal(0.0, params.hub_yard_sd, n))
        comp[f"roll:{leg_id}"] = rng.random(n)
        comp[f"extra:{leg_id}"] = rng.random(n)
    for port in sorted(p for p, v in PORTS.items() if v.role == "destination"):
        g = port_cong[port]
        extra = np.where(g, rng.exponential(params.dest_extra_cong_mean, n), 0.0)
        if params.pareto_share > 0:
            extra = extra * _pareto_shock(rng, n, params)
        dev = rng.normal(0.0, params.dest_sd_normal, n) + extra
        comp[f"dest:{port}"] = np.maximum(dev, params.dest_dwell_floor - params.dest_planned(port))
    if params.origin_roll:
        # drawn LAST so every other component equals the draw without origin rolls (common random numbers)
        for leg_id in sorted(k for k, v in LEGS.items() if PORTS[v.origin].role == "origin"):
            comp[f"oroll:{leg_id}"] = rng.random(n)
            comp[f"oextra:{leg_id}"] = rng.random(n)
    return NetworkDraw(n=n, regional_congested=regional, port_congested=port_cong, components=comp)


# --------------------------------------------------------------------------- rollover
@dataclass(frozen=True)
class RollProbabilities:
    """Exogenous roll probability per hub regime, and the endogenous share it was calibrated against."""
    p_exo_normal: float
    p_exo_congested: float
    p_endo_normal: float = float("nan")
    p_endo_congested: float = float("nan")

    def p_exo(self, congested: np.ndarray) -> np.ndarray:
        return np.where(congested, self.p_exo_congested, self.p_exo_normal)


def endogenous_misses(dwell0: np.ndarray, params: DelayParams, headway: float | None = None) -> np.ndarray:
    """Onward sailings missed because the feeder arrived after the connection window.

    ``headway`` is the gap to the next eligible onward departure (default ``params.headway``).
    """
    h = params.headway if headway is None else float(headway)
    m = np.zeros(dwell0.shape, int)
    for k in range(1, params.max_missed + 1):
        m = np.where(dwell0 + (k - 1) * h < params.mct, k, m)
    return m


def origin_misses(roll_u: np.ndarray, extra_u: np.ndarray, origin_congested: np.ndarray,
                  params: DelayParams) -> np.ndarray:
    """M_o: first-leg sailings missed at the origin (roll, missed cut-off or blank sailing).

    P(M_o >= 1) = ``origin_roll_p_{normal,congested}`` by the origin port's regime; once
    rolled, the next sailing is blank/full with ``extra_roll_*`` (as at the hub). Capped
    at ``max_missed``.
    """
    p = np.where(origin_congested, params.origin_roll_p_congested, params.origin_roll_p_normal)
    m = (roll_u < p).astype(int)
    b = np.where(origin_congested, params.extra_roll_congested, params.extra_roll_normal)
    m = m + ((m >= 1) & (extra_u < b)).astype(int)
    return np.minimum(m, params.max_missed)


def missed_sailings(dwell0: np.ndarray, hub_congested: np.ndarray, roll_u: np.ndarray,
                    extra_u: np.ndarray, probs: RollProbabilities, params: DelayParams,
                    headway: float | None = None) -> np.ndarray:
    """M = endogenous misses + exogenous roll + extra roll (blank/full sailing), capped.

    The exogenous roll applies to the first sailing the box is eligible for;
    the extra roll applies once the box has missed at least one sailing.
    """
    m = endogenous_misses(dwell0, params, headway)
    m = m + (roll_u < probs.p_exo(hub_congested)).astype(int)
    extra = (m >= 1) & (extra_u < np.where(hub_congested, params.extra_roll_congested, params.extra_roll_normal))
    return np.minimum(m + extra.astype(int), params.max_missed)


def route_coordinates(route: RouteModel, draw: NetworkDraw, params: DelayParams,
                      probs: RollProbabilities | None = None) -> np.ndarray:
    """Coordinates ``x`` of ``route`` for every scenario of ``draw`` (shape (n, coords))."""
    spec = route.spec
    c = draw.components
    orig = c[f"orig:{spec.origin}"]
    dest = c[f"dest:{spec.dest}"]
    tail: list[np.ndarray] = []
    if route.mo_index is not None:
        first = spec.legs[0]
        if f"oroll:{first}" not in c:
            raise ValueError("route has an origin-roll coordinate but the draw has no origin-roll uniforms")
        tail = [origin_misses(c[f"oroll:{first}"], c[f"oextra:{first}"], draw.port_congested[spec.origin],
                              params).astype(float)]
    if not route.is_hub:
        return np.column_stack([orig, c[f"leg:{spec.legs[0]}"], dest] + tail)
    if probs is None:
        raise ValueError("hub routes need roll probabilities")
    feeder, onward = spec.legs
    s = orig + c[f"leg:{feeder}"]
    dep = c[f"dep:{onward}"].copy()
    B = params.buffer_for(spec.hub)
    dwell0 = B + dep - s
    h = route.headway
    m = missed_sailings(dwell0, draw.port_congested[spec.hub], c[f"roll:{onward}"],
                        c[f"extra:{onward}"], probs, params, h)
    # an extreme feeder delay beyond the M cap: the onward departure absorbs it
    short = B + dep - s + h * m < params.mct
    dep = np.where(short, params.mct - B + s - h * m, dep)
    return np.column_stack([orig, c[f"leg:{feeder}"], dep, c[f"leg:{onward}"], dest, m.astype(float)] + tail)


def calibrate_roll(route: RouteModel, params: DelayParams, master_seed: int,
                   n: int = 200_000) -> RollProbabilities:
    """Exogenous roll probabilities for ``route``.

    ``exogenous_literal``: the sheet's 0.15 / 0.35 are used as exogenous
    probabilities, so total P(M >= 1) exceeds them by the endogenous share.
    ``calibrated_total``: p_exo = (p_target - P_endo) / (1 - P_endo), floored at
    zero, so that total P(M >= 1) matches the sheet's (total) rollover ratio.
    """
    if not route.is_hub:
        raise ValueError("direct routes have no hub")
    p_endo = {}
    for idx, regime in enumerate(("normal", "congested")):
        draw = draw_network(n, role_rng(master_seed, "calibration", idx), params, regime=regime)
        c = draw.components
        s = c[f"orig:{route.spec.origin}"] + c[f"leg:{route.spec.legs[0]}"]
        dwell0 = params.buffer_for(route.spec.hub) + c[f"dep:{route.spec.legs[1]}"] - s
        p_endo[regime] = float(np.mean(endogenous_misses(dwell0, params) >= 1))
    if params.roll_mode == "exogenous_literal":
        return RollProbabilities(params.roll_p_normal, params.roll_p_congested,
                                 p_endo["normal"], p_endo["congested"])

    def back_out(target: float, endo: float) -> float:
        return max(0.0, (target - endo) / (1.0 - endo)) if endo < 1.0 else 0.0

    return RollProbabilities(back_out(params.roll_p_normal, p_endo["normal"]),
                             back_out(params.roll_p_congested, p_endo["congested"]),
                             p_endo["normal"], p_endo["congested"])
