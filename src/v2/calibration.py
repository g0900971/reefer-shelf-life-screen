"""Delay-model parameters for instance v2 and the per-parameter calibration table.

The delay object is the *deviation from the nominal plan*, at container level:

* origin dwell (gate-in to departure): planned 36 h; deviation = yard noise +
  the departing vessel's lateness;
* sailing leg: deviation = sea-time noise + berthing lateness at every
  intermediate call and at the arrival port;
* hub dwell (discharge to reload): planned buffer B; the realised dwell is
  ``B + dep - S + 168 M`` where ``S`` is the feeder's arrival lateness,
  ``dep`` the onward vessel's departure deviation and ``M`` the number of
  missed weekly onward sailings;
* destination dwell (discharge to gate-out): planned per port; deviation =
  container noise + a congestion surplus.

Vessel lateness at a call is ``Exp(mean mu(regime, port)) - mu(normal, port)``
so the plan already contains the normal-regime mean waiting time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from . import sources as src


HEADWAY_RULES = ("fixed", "per_leg_same", "per_leg_all")


@dataclass(frozen=True)
class DelayParams:
    """All delay-generator parameters (hours unless stated)."""
    # regimes
    p_congested: float = 0.30
    coupling: float = 1.0
    # vessel berthing lateness (exponential means)
    wait_normal_sea: float = 7.4
    wait_normal_nea: float = 6.2
    wait_cong_hub: float = 48.0
    wait_cong_other: float = 24.0
    hub_wait_common: float = 0.8
    # origin dwell
    origin_dwell_planned: float = 36.0
    origin_dwell_floor: float = 24.0
    origin_yard_sd: float = 7.3
    # hub transshipment
    hub_buffer: float = 60.0
    mct: float = 24.0
    hub_yard_sd: float = 6.0
    headway: float = 168.0
    max_missed: int = 2
    roll_p_normal: float = 0.20
    roll_p_congested: float = 0.42
    extra_roll_normal: float = 0.20
    extra_roll_congested: float = 0.35
    roll_mode: str = "calibrated_total"
    metric_mode: str = "exogenous_roll"
    # destination dwell
    dest_dwell_planned: tuple[tuple[str, float], ...] = (("BUS", 115.2), ("SHA", 81.6), ("TYO", 72.0))
    dest_dwell_floor: float = 12.0
    dest_sd_normal: float = 12.0
    dest_extra_cong_mean: float = 48.0
    # sailing
    sea_cv: float = 0.05
    sea_floor_frac: float = 0.25
    # heavy-tail stress (0 = off): share of vessel waits / congestion surpluses multiplied by Pareto(alpha)
    pareto_share: float = 0.0
    pareto_alpha: float = 2.0
    # support
    support_factor: float = 1.5
    n_support: int = 5_000
    # ---- revision fields. Every default equals data_v2/calibration.csv (tested); the submitted
    # structure is headway_rule="fixed", origin_roll=False.
    # re-protection delay per missed sailing: "fixed" uses ``headway`` at the hub and ``origin_headway``
    # at the origin; "per_leg_same" / "per_leg_all" use 168 h / k with k the leg's same-carrier / all-carrier
    # documented weekly services (network.SERVICE_COUNT_RULE)
    headway_rule: str = "per_leg_same"
    origin_headway: float = 168.0
    # origin-side missed sailing (roll, missed reefer cut-off, blank sailing) on EVERY route
    origin_roll: bool = True
    origin_roll_p_normal: float = 0.10
    origin_roll_p_congested: float = 0.21
    # hub-specific planned connection buffer (hours); hubs not listed use ``hub_buffer``
    hub_buffer_by_hub: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.roll_mode not in ("calibrated_total", "exogenous_literal"):
            raise ValueError("roll_mode must be 'calibrated_total' or 'exogenous_literal'")
        if self.metric_mode not in ("exogenous_roll", "total"):
            raise ValueError("metric_mode must be 'exogenous_roll' or 'total'")
        if not 0.0 <= self.hub_wait_common <= 1.0:
            raise ValueError("hub_wait_common must lie in [0, 1]")
        if not 0.0 <= self.coupling <= 1.0:
            raise ValueError("coupling must lie in [0, 1]")
        if self.hub_buffer < self.mct or any(b < self.mct for _, b in self.hub_buffer_by_hub):
            raise ValueError("planned hub buffer shorter than the minimum connection time")
        if self.headway_rule not in HEADWAY_RULES:
            raise ValueError(f"headway_rule must be one of {HEADWAY_RULES}")
        if self.headway <= 0 or self.origin_headway <= 0:
            raise ValueError("re-protection delays must be positive")
        for name in ("origin_roll_p_normal", "origin_roll_p_congested"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not self.origin_roll and (self.origin_roll_p_normal > 0 or self.origin_roll_p_congested > 0):
            raise ValueError("origin roll probabilities > 0 need origin_roll=True")

    def dest_planned(self, port: str) -> float:
        return dict(self.dest_dwell_planned)[port]

    def wait_mean(self, region: str, is_hub: bool, congested: bool) -> float:
        if not congested:
            return self.wait_normal_sea if region == "SEA" else self.wait_normal_nea
        return self.wait_cong_hub if is_hub else self.wait_cong_other

    def roll_target(self, congested: bool) -> float:
        return self.roll_p_congested if congested else self.roll_p_normal

    def extra_roll(self, congested: bool) -> float:
        return self.extra_roll_congested if congested else self.extra_roll_normal

    def buffer_for(self, hub: str) -> float:
        """Planned connection buffer at ``hub`` (hub-specific value if given, else ``hub_buffer``)."""
        return float(dict(self.hub_buffer_by_hub).get(hub, self.hub_buffer))

    def origin_roll_p(self, congested: bool) -> float:
        return self.origin_roll_p_congested if congested else self.origin_roll_p_normal


DELAY_SOURCES: dict[str, str] = dict(
    p_congested=src.assumed("30% congested share in mixed populations (v1 70/30 convention)"),
    coupling=src.assumed("1.0 = one shared regional regime; each port follows it w.p. coupling, "
                         "else draws its own regime with the same marginal (0 = port-specific)"),
    wait_normal_sea=src.net(191, "CPPI23 SE Asia average arrival hours 7.4 h (<5,000 TEU)"),
    wait_normal_nea=src.net(192, "CPPI23 NE Asia average arrival hours 6.2 h (1,501-5,000 TEU)"),
    wait_cong_hub="[D] chosen at the low end of the sourced 2-7 d range; " + src.net(260, "congested check uses berth wait 2 d") + "; " + src.net(194, "SG 2-7 d in 2024"),
    wait_cong_other=src.assumed("24 h mean berthing lateness at non-hub ports in congestion "
                                f"(intra-Asia lateness not published, {src.net(204)})"),
    hub_wait_common=src.assumed("CHOSEN SO THAT the calibrated_total back-out is feasible (an output-based choice); 0.8 of a hub's berthing delay is a queue component common to all vessels calling there in the scenario; with independent waits (0) late feeders alone gave a congested miss rate of 0.46-0.47, above every observed rollover ratio"),
    origin_dwell_planned=src.net(311, "reefer export dwell 1-2 d, midpoint") + "; " + src.net(234),
    origin_dwell_floor=src.net(234, "reefer cut-off 24 h"),
    origin_yard_sd=src.net(311, "1-2 d read as a 90% band of +/-12 h -> sd 7.3 h [D]"),
    hub_buffer="[D] midpoint of the sourced PLANNED buffer; " + src.net(312, "planned connection buffer 2-3 d") + "; " + src.net(259, "check uses 2.5 d"),
    mct=src.assumed(f"minimum connection time 24 h (not published, {src.net(253)})"),
    hub_yard_sd=src.assumed("6 h yard/departure noise of the onward vessel"),
    headway=src.net(314, "penalty per roll H = 7 d (weekly loop)") + "; used only if headway_rule = 'fixed'",
    max_missed=src.assumed("M in {0,1,2} (task statement)"),
    roll_p_normal="ASSUMED transfer of Singapore all-cargo shares to HK/KHH reefers; Seatrade/Ocean Insights Oct-2020 article read by the author: Singapore 19.2% in Sep 2019 (pre-congestion; Tanjung Pelepas 13.8%); TOTAL share; target 0.20",
    roll_p_congested="ASSUMED: the single peak month is used as the congested-regime mean, and Singapore all-cargo shares are transferred to HK/KHH reefers; Seatrade/Ocean Insights Dec-2020 article read by the author: Singapore 40% (Nov 2020), 42% (Dec 2020); " + src.net(243, "33.3% Aug, 30.2% Sep 2020") + "; target 0.42 = observed peak, matching the peak-congestion regime (48 h hub waits)",
    extra_roll_normal=src.net(315, "second-roll / blank-sailing b = 0.2"),
    extra_roll_congested=src.net(315, "b = 0.3-0.4 congested, midpoint"),
    roll_mode="ASSUMED modelling choice of how the share is imposed; " + src.net(246, "rollover ratio = share of cargo leaving on a different vessel, i.e. a TOTAL") + "; calibrated_total backs the exogenous probability out so total P(M>=1) matches the target (exogenous_literal = stage-1 behaviour)",
    metric_mode=src.assumed("ground metric charges 168 h per EXOGENOUS roll; endogenous misses follow from S and "
                            "the onward deviation at no extra transport cost ('total' = stage-1 behaviour, metric on M)"),
    dest_dwell_planned=(src.assumed("all-box forwarder statistic used for reefers; Tokyo value assumed") + "; "
                        "Cogoport monthly import dwell, 40-month median (verified 2026-11-16, "
                        "data_v2/source_verification.csv): Busan 4.8 d, Shanghai 3.4 d; "
                        + src.net(317, "sheet range Busan 3.6-5.4 d, Shanghai ~3 d") + "; "
                        + src.assumed(f"Tokyo 3.0 d (Cogoport Tokyo median 5.6 d flagged suspect, {src.net(222)})")),
    dest_dwell_floor=src.assumed("destination dwell >= 12 h"),
    dest_sd_normal=src.assumed("12 h container-level import dwell noise (COGO six-month ranges ~1-2 d wide)"),
    dest_extra_cong_mean=src.assumed(f"congestion adds Exp(48 h) import dwell (cf. Shanghai 6.8-7.8 d vs ~3 d, {src.net(317)})"),
    sea_cv=src.assumed("sea-time noise sd 5% of nominal (v1 manuscript statement)"),
    sea_floor_frac=src.assumed("sea time never shorter than 75% of nominal"),
    pareto_share=src.assumed("stress only: share of delay draws hit by a multiplicative Pareto shock (v1 used 5%)"),
    pareto_alpha=src.assumed("stress only: classical Pareto shape alpha = 2 (v1 adverse-tail check)"),
    support_factor=src.assumed("support box = min/max of support draws, extended 1.5x away from zero (v1 rule)"),
    n_support=src.assumed("5,000 mixed-regime draws define the support Xi (regime-agnostic)"),
    headway_rule=src.assumed("per_leg_same: h = 168 h / k_same (same-carrier services of the leg, leg.* rows); "
                             "per_leg_all: k_all; fixed: one common value (submitted = 168 h). Re-protection on "
                             f"another sailing is UNVERIFIED booking flexibility ({src.net(257)}, {src.net(314)})"),
    hub_buffer_by_hub=src.assumed("hub-specific planned buffer; empty = hub_buffer everywhere. The sourced planned "
                                  f"buffer is 2-3 d ({src.net(312)}); matching the sourced MEAN transshipment dwell "
                                  "(HK 5.7-6.7 d, KHH 7.5-8.9 d) under calibrated_total with a 168 h wait needs about "
                                  "4-6 d, i.e. a fit to dwell, not a sourced buffer"),
    origin_headway=src.net(314, "penalty per roll H = 7 d (weekly loop)") + "; used only if headway_rule = 'fixed'",
    origin_roll=src.assumed("every route (direct included) carries an origin missed-sailing count M_o; a rolled box "
                            "is re-booked through on the next eligible first-leg departure, so the whole downstream "
                            "itinerary shifts by h_o and the hub connection is re-planned (S unaffected)"),
    origin_roll_p_normal=src.assumed("origin roll/cut-off/blank-sailing probability = half the sourced TOTAL hub "
                                     "rollover share (0.20); origin rolls are rarer than transshipment rolls "
                                     f"(no origin-specific share published: {src.net(243)}, {src.net(250)}, "
                                     f"{src.net(281)}); swept 0 / half / equal"),
    origin_roll_p_congested=src.assumed("half the sourced TOTAL congested hub rollover share (0.42); swept 0 / half / "
                                        f"equal; second roll (blank/full next sailing) uses extra_roll_* ({src.net(315)})"),
)


def calibration_table(params: DelayParams) -> pd.DataFrame:
    """Per-parameter calibration table for the delay model."""
    rows = []
    for name, value in asdict(params).items():
        tag = DELAY_SOURCES[name]
        rows.append(dict(Parameter=f"delay.{name}", Value=value, Source=tag,
                         Assumed=src.is_assumed(tag)))
    return pd.DataFrame(rows)
