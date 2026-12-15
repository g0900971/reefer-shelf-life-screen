"""Products, buyer acceptance and economics for instance v2.

Quality is tracked in *standard-equivalent hours* (SEH): an hour at the
standard setpoint consumes one SEH of shelf life and an hour at the intensive
setpoint consumes ``ratio`` SEH. The damage of the paper, z = kappa_std * SEH
with kappa_std = 1 / L, is therefore a rescaling, and the cap, the ES target
Gamma and all fragilities can be read in hours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from . import sources as src

RATIO_SCENARIOS: dict[str, float] = {"fast": 0.60, "base": 0.73, "slow": 0.86}
MAX_RATIO = 2.0   # r > 1 = net chilling injury at the colder setpoint (r2 bracket reaches 1.10)
RATIO_SOURCE = src.prod(90, "kappa_int/kappa_std for 10 -> 6 C ranges 0.60 (Ea 84) to 0.86 (Ea 25); 0.73 = midpoint [D]")


@dataclass(frozen=True)
class Product:
    """A reefer product and its buyer-acceptance rule.

    Attributes:
        shelf_life_h: shelf life L at the standard setpoint (hours).
        ratio: decay-rate ratio kappa_int / kappa_std; values above 1 represent net chilling
            injury at the colder setpoint (the colder setpoint then consumes MORE shelf life).
        remaining_days: shelf life the buyer requires at delivery (days).
        value_usd: cargo value V per FEU.
    """
    key: str
    name: str
    t_std_c: float
    t_int_c: float
    t_floor_c: float
    shelf_life_h: float
    ratio: float
    remaining_days: float
    value_usd: float
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.t_int_c < self.t_floor_c - 1e-9:
            raise ValueError(f"{self.key}: intensive setpoint {self.t_int_c} C below floor {self.t_floor_c} C")
        if not 0.0 < self.ratio <= MAX_RATIO:
            raise ValueError(f"ratio must lie in (0, {MAX_RATIO}]")
        if self.cap_h <= 0.0:
            raise ValueError("remaining shelf-life requirement exceeds shelf life")

    @property
    def cap_h(self) -> float:
        """Quality cap in SEH: shelf life that transit may consume."""
        return self.shelf_life_h - 24.0 * self.remaining_days

    @property
    def phi(self) -> float:
        """Fraction of shelf life transit may consume (cap / L)."""
        return self.cap_h / self.shelf_life_h

    @property
    def kappa_std(self) -> float:
        """Paper-scale decay rate (damage z = 1 at end of standard shelf life)."""
        return 1.0 / self.shelf_life_h


def dragon_fruit(ratio: float = RATIO_SCENARIOS["base"], remaining_days: float = 14.0,
                 shelf_life_days: float = 30.0) -> Product:
    """Fresh red dragon fruit, Vietnam origin (main product); ``shelf_life_days`` = L at 10 C."""
    return Product(
        key="dragon_fruit", name="Fresh dragon fruit (Vietnam)",
        t_std_c=10.0, t_int_c=6.0, t_floor_c=5.0,
        shelf_life_h=float(shelf_life_days) * 24.0, ratio=ratio, remaining_days=remaining_days,
        value_usd=20_000.0,
        sources=dict(
            t_std_c=src.prod(60, "Maersk +8 to +10 C") + "; " + src.prod(61, "Paull 2014: 10 C recommended"),
            t_int_c=src.prod(64, "Nguyen & Woolf 2016: 6 C up to 4 weeks without CI") + "; " + src.prod(66),
            t_floor_c=src.prod(66, "no setpoint below 5 C"),
            shelf_life_h=src.assumed("modified-atmosphere packaging; the same sheet gives 14 d in air at 10 C "
                                     f"({src.prod(61)})") + "; " + src.prod(60, "Maersk approx. storage 30-35 d at 8-10 C; lower end")
            + "; consistent with " + src.prod(67, "MA bags 35 d at 10 C") + " -- NOT the 14 d air-storage figure of "
            + src.prod(61),
            ratio=RATIO_SOURCE,
            remaining_days=src.assumed("buyer requires 14 d of shelf life on receipt (minimum-life-on-receipt rule)"),
            value_usd=src.prod(103, "USD 10-40k per FEU, midpoint 20k [D]; UNVERIFIED aggregator"),
        ))


def banana(remaining_days: float = 14.0) -> Product:
    """Cavendish banana, Vietnam origin (second product): green-life model."""
    t_std, t_int = 13.5, 13.0
    green_life_d = 159.86 * math.exp(-0.124 * t_std)
    ratio = math.exp(-0.124 * (t_std - t_int))     # GP(T_std)/GP(T_int)
    return Product(
        key="banana", name="Cavendish banana (Vietnam)",
        t_std_c=t_std, t_int_c=t_int, t_floor_c=13.0,
        shelf_life_h=green_life_d * 24.0, ratio=ratio, remaining_days=remaining_days,
        value_usd=12_000.0,
        sources=dict(
            t_std_c=src.prod(122, "Maersk +13.3 to +13.9 C; 13.5 per task"),
            t_int_c=src.prod(124, "admissible floor 13.0 C"),
            t_floor_c=src.prod(123, "Jedermann 2014: avoid < 13 C"),
            shelf_life_h=src.prod(128, "GP(T)=159.86 exp(-0.124 T) d -> GP(13.5)=29.97 d [D]"),
            ratio=src.prod(138, "GP(13.5)/GP(13.0)=exp(-0.062)=0.940 [D]"),
            remaining_days=src.assumed("14 d of green life required on receipt"),
            value_usd=src.prod(145, "USD 8-16k per FEU, midpoint 12k [D]"),
        ))


PRODUCTS = {"dragon_fruit": dragon_fruit, "banana": banana}


DEADLINE_RULES = ("training_p75", "contract", "route_own")
TRIGGER_TIMINGS = ("non_anticipative", "clairvoyant")


@dataclass(frozen=True)
class Economics:
    """Prices, gates and solver-independent targets (all exposed)."""
    freight_usd: float = 1_518.0
    cool_std_per_day: float = 80.0
    ambient_c: float = 30.0
    setpoint_fee_usd: float = 100.0
    allowance_step_h: float = 12.0
    allowance_price_per_step: float = 100.0
    allowance_max_steps: int = 20
    y_ref_h: float = 12.0
    gamma_h: float = 24.0
    beta: float = 0.10
    alpha: float = 0.90
    service: float = 0.95
    eps_service_h: float = 1.0
    deadline_percentile: float = 0.75
    deadline_rule: str = "contract"          # DEADLINE_RULES; every default equals data_v2/calibration.csv
    deadline_slack_h: float = 72.0           # contract / route_own: D = planned transit + slack
    trigger_timing: str = "non_anticipative"  # TRIGGER_TIMINGS
    hub_freight_delta_usd: float = 0.0       # freight on transshipment routes minus direct freight
    cost_premiums: tuple[float, ...] = (0.05, 0.35, 0.65)
    cool_int_override: float | None = None

    def __post_init__(self) -> None:
        if self.deadline_rule not in DEADLINE_RULES:
            raise ValueError(f"deadline_rule must be one of {DEADLINE_RULES}")
        if self.trigger_timing not in TRIGGER_TIMINGS:
            raise ValueError(f"trigger_timing must be one of {TRIGGER_TIMINGS}")
        if self.deadline_slack_h < 0:
            raise ValueError("deadline slack must be nonnegative")

    def freight(self, is_hub: bool) -> float:
        """Freight of a route: transshipment routes pay ``hub_freight_delta_usd`` more (negative = cheaper)."""
        return self.freight_usd + (self.hub_freight_delta_usd if is_hub else 0.0)

    def cool_int_per_day(self, product: Product) -> float:
        """Intensive cooling cost: an explicit override, else standard cost scaled by heat load."""
        if self.cool_int_override is not None:
            return float(self.cool_int_override)
        return self.cool_std_per_day * (self.ambient_c - product.t_int_c) / (self.ambient_c - product.t_std_c)

    def pi_z(self, product: Product) -> float:
        """Spoilage ramp slope ($ per SEH of excess): V / Y_ref."""
        return product.value_usd / self.y_ref_h


ECONOMICS_SOURCES = dict(
    freight_usd=src.net(284, "Drewry IACI composite USD 1,518/FEU (all box types)") + "; "
    + src.assumed("same freight on every route of a corridor; reefer premium UNVERIFIED"),
    cool_std_per_day=src.prod(169, "Maersk SG reefer electricity SGD 103/day ~ USD 76/day; keep USD 80/day"),
    ambient_c=src.assumed("intensive cooling cost = standard x (T_amb - T_int)/(T_amb - T_std), T_amb = 30 C heat-load scaling"),
    setpoint_fee_usd=src.prod(171, "Maersk Set-Point Change Charge USD 100 (Vietnam)"),
    allowance_step_h=src.assumed("path-level schedule allowance in 12 h steps (task statement)"),
    allowance_price_per_step=src.assumed("USD 100 per 12 h of later delivery promise (~0.5% of cargo value per day)"),
    allowance_max_steps=src.assumed("at most 20 steps (240 h) of path-level allowance"),
    y_ref_h=src.assumed("spoilage ramp reaches full cargo value V after 12 SEH beyond the cap"),
    gamma_h=src.assumed("ES_0.90 target Gamma = 24 standard-setpoint hours"),
    beta=src.prod(97, "Codex class tolerance 10%") + "; " + src.assumed("mapped to breach probability P(Y>0) <= 0.10"),
    alpha=src.assumed("ES level 0.90, unchanged from v1"),
    service=src.assumed("on-time service target 0.95, unchanged from v1"),
    eps_service_h=src.assumed("service Wasserstein radius 1 h, unchanged from v1"),
    deadline_percentile=src.assumed("deadline D = P75 of training arrivals pooled over the corridor's routes, v1 rule "
                                    "(used only if deadline_rule = 'training_p75')"),
    deadline_rule=src.assumed("contract (buyer-fixed): D = planned gate-in to gate-out transit of the corridor's "
                              "documented direct service + slack, the same for every route; route_own: the chosen "
                              "route's own planned transit + slack; 'training_p75' = submitted rule. Both contract "
                              "readings are legitimate; neither is privileged"),
    deadline_slack_h=src.assumed("slack 72 h over the planned transit (swept 48 / 72 / 120 h)"),
    trigger_timing=src.assumed("non_anticipative: post-hub intensive cooling starts when the trigger is revealed "
                               "(feeder delay: on hub arrival; any missed onward sailing, endogenous or exogenous: when the "
                               "booked onward vessel departs); one setpoint-change fee per change. clairvoyant = submitted "
                               "(cooling from hub arrival)"),
    hub_freight_delta_usd=src.assumed("transshipment freight minus direct freight; 0 = equal freight (no reefer "
                                      "freight per route found, network_sheet.md:L287)"),
    cost_premiums=src.assumed("cost-target frontier premiums 5/35/65%, unchanged from v1"),
    cool_int_override=src.assumed("optional explicit intensive-cooling cost (USD/day) for sensitivity probes"),
)


def product_table(product: Product, econ: Economics) -> list[dict]:
    """Calibration-table rows for a product and the economics."""
    rows = [
        dict(Parameter=f"{product.key}.T_std", Value=product.t_std_c, Unit="C", Source=product.sources["t_std_c"]),
        dict(Parameter=f"{product.key}.T_int", Value=product.t_int_c, Unit="C", Source=product.sources["t_int_c"]),
        dict(Parameter=f"{product.key}.T_floor", Value=product.t_floor_c, Unit="C", Source=product.sources["t_floor_c"]),
        dict(Parameter=f"{product.key}.shelf_life_L", Value=round(product.shelf_life_h, 1), Unit="h",
             Source=product.sources["shelf_life_h"]),
        dict(Parameter=f"{product.key}.ratio_kint_kstd", Value=float(product.ratio), Unit="-",
             Source=product.sources["ratio"]),
        dict(Parameter=f"{product.key}.remaining_days_on_receipt", Value=product.remaining_days, Unit="d",
             Source=product.sources["remaining_days"]),
        dict(Parameter=f"{product.key}.cap", Value=round(product.cap_h, 1), Unit="SEH",
             Source=f"derived: L - 24*remaining; phi = {product.phi:.3f}"),
        dict(Parameter=f"{product.key}.value_V", Value=product.value_usd, Unit="USD/FEU", Source=product.sources["value_usd"]),
        dict(Parameter=f"{product.key}.cool_int_per_day", Value=round(econ.cool_int_per_day(product), 2), Unit="USD/d",
             Source=ECONOMICS_SOURCES["ambient_c"]),
        dict(Parameter=f"{product.key}.pi_z", Value=round(econ.pi_z(product), 2), Unit="USD/SEH",
             Source="derived: V / Y_ref"),
    ]
    for name, tag in ECONOMICS_SOURCES.items():
        rows.append(dict(Parameter=f"econ.{name}", Value=getattr(econ, name), Unit="", Source=tag))
    return rows


def with_ratio(product: Product, ratio: float) -> Product:
    return replace(product, ratio=ratio)
