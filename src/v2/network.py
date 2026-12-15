"""Ports, liner legs and candidate routes for instance v2.

A *route* is a sequence of stages: origin dwell, one or two sailing legs, an
optional hub transshipment dwell, and destination dwell. This module fixes
the physical network only (geometry, services, nominal times). Delay
parameters live in :mod:`src.v2.calibration`.

Route-inclusion rule (stated so the paper can state it):
    * the direct route is a candidate iff the network sheet documents a
      same-vessel service for the O-D pair;
    * a hub route O->H->D is a candidate iff (a) the sheet documents a
      service on both legs and (b) its detour ratio
      (d(O,H) + d(H,D)) / d(O,D) does not exceed ``MAX_DETOUR_RATIO``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from . import sources as src

# --------------------------------------------------------------------------- constants
SPEED_KN = 14.0
SPEED_SOURCE = src.assumed(
    "14 kn service speed for legs without a published transit; the network "
    f"sheet uses 14 kn for its own conversions ({src.net(294)})"
)
PORT_CALL_H = 0.8 * 24.0
PORT_CALL_SOURCE = src.net(188, "RMT25 world median container-ship time in port 0.8 d, per intermediate call; UNVERIFIED (HTTP 403)")
MAX_DETOUR_RATIO = 1.25
DETOUR_SOURCE = src.assumed("hub route admitted only if detour ratio <= 1.25")
DISTANCE_FLAG_TOL = 0.05
WEEK_H = 168.0
SERVICE_COUNT_RULE = (
    "a service counts for leg O->D iff (a) its rotation is documented in sourcing_notes/network_sheet.md sec. 2a "
    "with a 2022-2026 source (historical services such as the 2018 JTV3 and services listed without a rotation are "
    "excluded), (b) the rotation carries the box from O to D northbound with at most two intermediate calls, no "
    "southbound backtrack and no call at another instance destination port (Busan, Shanghai, Tokyo) in between, "
    "and (c) where its transit is documented, it is within 48 h of the leg's nominal transit (re-protection on a much "
    "slower service is not equivalent). "
    "k_same = most counted services of one carrier; k_all = all counted services. ASSUMED: re-protection on any "
    "counted service with evenly spaced departures (booking flexibility UNVERIFIED, network_sheet.md:L257, L314); "
    "blank sailings are not netted out of k")


@dataclass(frozen=True)
class Port:
    """A port with an approximate container-terminal position."""
    code: str
    name: str
    lat: float
    lon: float
    region: str        # "SEA" or "NEA" (CPPI 2023 regional grouping)
    role: str          # "origin", "hub", "destination" or "call"


PORTS: dict[str, Port] = {p.code: p for p in [
    Port("CLI", "Cat Lai / Cai Mep (HCMC)", 10.757, 106.790, "SEA", "origin"),
    Port("HPH", "Hai Phong", 20.840, 106.770, "SEA", "origin"),
    Port("HKG", "Hong Kong", 22.330, 114.120, "NEA", "hub"),
    Port("SIN", "Singapore", 1.264, 103.820, "SEA", "hub"),
    Port("KHH", "Kaohsiung", 22.600, 120.280, "NEA", "hub"),
    Port("BUS", "Busan", 35.100, 129.040, "NEA", "destination"),
    Port("TYO", "Tokyo", 35.620, 139.780, "NEA", "destination"),
    Port("SHA", "Shanghai", 31.350, 121.600, "NEA", "destination"),
    # intermediate calls of the documented services (regime/region only)
    Port("DAD", "Da Nang", 16.120, 108.220, "SEA", "call"),
    Port("QZH", "Qinzhou / Nansha", 21.700, 108.600, "NEA", "call"),
    Port("NGB", "Ningbo", 29.930, 121.850, "NEA", "call"),
    Port("SHK", "Shekou", 22.480, 113.880, "NEA", "call"),
    Port("HKT", "Hakata", 33.600, 130.400, "NEA", "call"),
    Port("TXG", "Taichung / Keelung", 24.300, 120.500, "NEA", "call"),
]}

# --------------------------------------------------------------------------- Pub. 151
# (from, to) -> (nm, tag, sheet line). Tag "P151", "P151-J" or "D" exactly as
# in the network sheet; "D" values are the sheet's own junction derivations.
P151: dict[tuple[str, str], tuple[float, str, int]] = {
    ("CLI", "SIN"): (649.0, "P151", 55),
    ("CLI", "HKG"): (917.0, "P151", 55),
    ("CLI", "KHH"): (1131.0, "P151 (to Tso-ying)", 55),
    ("CLI", "BUS"): (1999.0, "P151", 86),
    ("CLI", "SHA"): (1679.0, "P151", 87),
    ("CLI", "TYO"): (2429.0, "P151", 88),
    ("HPH", "SIN"): (1361.0, "D", 56),
    ("HPH", "HKG"): (477.0, "P151", 56),
    ("HPH", "KHH"): (820.0, "D (HPH-HK 477 + HK-Tso-ying 343, upper bound)", 56),
    ("HPH", "SHA"): (1285.0, "P151", 89),
    ("HPH", "BUS"): (1621.0, "D (upper bound via HK)", 90),
    ("HPH", "TYO"): (2072.0, "D (upper bound via HK)", 91),
    ("SIN", "BUS"): (2502.0, "P151", 64),
    ("SIN", "TYO"): (2899.0, "P151", 64),
    ("SIN", "SHA"): (2207.0, "P151", 64),
    ("HKG", "BUS"): (1144.0, "P151", 66),
    ("HKG", "TYO"): (1595.0, "P151", 66),
    ("HKG", "SHA"): (824.0, "P151 (HK table; 831 in Shanghai table)", 66),
    ("KHH", "BUS"): (940.0, "SEC (aggregator, UNVERIFIED)", 67),
}
# Pairs the task statement already knows to disagree (> 5 %): use Pub. 151.
KNOWN_DISAGREEING = {("SIN", "PKG"), ("HPH", "HKG"), ("HKG", "BUS")}


@lru_cache(maxsize=None)
def searoute_nm(a: str, b: str) -> float:
    """Sea-route length in nautical miles from the ``searoute`` package."""
    import searoute as sr
    pa, pb = PORTS[a], PORTS[b]
    feat = sr.searoute([pa.lon, pa.lat], [pb.lon, pb.lat], units="naut")
    return float(feat["properties"]["length"])


@dataclass(frozen=True)
class DistanceRecord:
    a: str
    b: str
    p151_nm: float | None
    p151_tag: str
    p151_line: int | None
    searoute_nm: float
    used_nm: float
    used_source: str

    @property
    def rel_diff(self) -> float:
        if self.p151_nm is None:
            return float("nan")
        return (self.searoute_nm - self.p151_nm) / self.p151_nm

    @property
    def flagged(self) -> bool:
        return self.p151_nm is not None and abs(self.rel_diff) > DISTANCE_FLAG_TOL


def distance(a: str, b: str, searoute_fn=searoute_nm) -> DistanceRecord:
    """Distance used for leg (a, b): Pub. 151 where the sheet has it, else searoute."""
    sea = float(searoute_fn(a, b))
    entry = P151.get((a, b)) or P151.get((b, a))
    if entry is None:
        return DistanceRecord(a, b, None, "", None, sea, sea, "searoute (Eurostat MARNET)")
    nm, tag, line = entry
    if tag.startswith("SEC"):
        # an aggregator figure is not Pub. 151: fall back to searoute
        return DistanceRecord(a, b, nm, tag, line, sea, sea, "searoute (sheet value is SEC only)")
    return DistanceRecord(a, b, nm, tag, line, sea, nm, src.net(line, tag))


# --------------------------------------------------------------------------- legs
@dataclass(frozen=True)
class Leg:
    """A sailing leg served by a documented liner service."""
    leg_id: str
    origin: str
    dest: str
    service: str
    service_source: str
    intermediate_calls: tuple[str, ...]
    published_transit_h: float | None = None
    published_source: str = ""
    # documented weekly services carrying the box O -> D under SERVICE_COUNT_RULE:
    services_same: int = 1         # (i) most services of ONE carrier (conservative re-booking basis)
    services_all: int = 1          # (ii) all documented services across carriers
    services_note: str = ""        # which services were counted, and ambiguities

    def __post_init__(self) -> None:
        if not 1 <= self.services_same <= self.services_all:
            raise ValueError("need 1 <= same-carrier services <= all services")

    def reprotection_hours(self, basis: str = "same") -> float:
        """Mean gap to the next documented departure, 168 h / k (services evenly spaced).

        Args:
            basis: "same" (same-carrier count) or "all" (all carriers).
        """
        if basis not in ("same", "all"):
            raise ValueError("basis must be 'same' or 'all'")
        return WEEK_H / (self.services_same if basis == "same" else self.services_all)

    def distance(self, searoute_fn=searoute_nm) -> DistanceRecord:
        return distance(self.origin, self.dest, searoute_fn)

    def nominal_hours(self, searoute_fn=searoute_nm) -> tuple[float, str]:
        """Nominal sailing time and its source.

        A published transit is used as is (it already contains intermediate
        calls). Otherwise distance / 14 kn plus one median port stay per
        intermediate call.
        """
        if self.published_transit_h is not None:
            return self.published_transit_h, self.published_source
        rec = self.distance(searoute_fn)
        hours = rec.used_nm / SPEED_KN + PORT_CALL_H * len(self.intermediate_calls)
        how = f"{rec.used_nm:.0f} nm [{rec.used_source}] / 14 kn"
        if self.intermediate_calls:
            how += f" + {len(self.intermediate_calls)} x 19.2 h port call [{PORT_CALL_SOURCE}]"
        return hours, how


LEGS: dict[str, Leg] = {leg.leg_id: leg for leg in [
    # ---- direct (same-vessel) services
    Leg("CLI-BUS", "CLI", "BUS", "PIL KCI / CNC KI8 (HCMC-Busan)", src.net(146) + "; " + src.net(149), (),
        services_same=1, services_all=2,
        services_note="PIL KCI (L146) and CNC KI8 (L149), different carriers; AMBIGUOUS: port-for-port identical "
                      "rotations launched autumn 2025, possibly one shared or slot-shared loop (then k_all = 1); "
                      "ONE KVT / MSC FE6 (L169) and the Maersk loop (L158) have no documented rotation; HMM ICN-1 "
                      "has 3 intermediate calls"),
    Leg("CLI-SHA", "CLI", "SHA", "SITC (LCB-HCM-Ningbo-Shanghai)", src.net(155), ("NGB",),
        services_note="SITC (L155); PIL KCI / CNC KI8 call Busan first, Interasia (L156) calls Tokyo first"),
    Leg("CLI-TYO", "CLI", "TYO", "ONE JTi (Cai Mep-Tokyo)", src.net(138), (),
        7.0 * 24.0, src.net(138, "CMP-TYO ~7 d, ONE pro-forma"), services_same=1, services_all=1,
        services_note="ONE JTi (L138, 7 d); ONE JID (L139, CMP-Kobe-Tokyo ~10 d) EXCLUDED by rule (c): 3 d slower "
                      "than the 7 d transit kept for the leg; JTV3 (2018) historical, JSM3 >2 calls, CNC JTVS no "
                      "rotation, Interasia 4 calls"),
    Leg("HPH-BUS", "HPH", "BUS", "ONE KCS (Haiphong-Shekou-Pusan)", src.net(144), ("SHK",),
        6.0 * 24.0, src.net(162, "Haiphong-Busan 5 d 5 h to ~6 d, aggregator SEC; upper end; UNVERIFIED: "
                             "no carrier-published transit"),
        services_note="ONE KCS (L144); SITC (L154) calls Shanghai first; Maersk (L158) no rotation"),
    Leg("HPH-TYO", "HPH", "TYO", "ONE JVH (Haiphong-Kaohsiung-Hakata-Tokyo)", src.net(142), ("KHH", "HKT"),
        7.0 * 24.0, src.net(142, "HPH-TYO ~7 d via Kaohsiung, ONE pro-forma"),
        services_note="ONE JVH (L142); SITC (L154) calls Shanghai first; COSCO (L157) 3 intermediate calls"),
    # ---- feeders into hubs
    Leg("CLI-HKG", "CLI", "HKG", "Interasia/Wan Hai (Cat Lai-Danang-HK)", src.net(156), ("DAD",),
        services_note="Interasia/Wan Hai joint loop (L156) = one service; JTV3 (2018) historical"),
    Leg("HPH-HKG", "HPH", "HKG", "COSCO/HASCO (Hai Phong-Qinzhou/Nansha-HK)", src.net(157), ("QZH",),
        services_same=1, services_all=2,
        services_note="COSCO HPH-Qinzhou-HK and HASCO HPH-Nansha-HK (L157), two carriers; Wan Hai / SITC HPH-HK "
                      "loops (L297) have no documented rotation"),
    Leg("HPH-KHH", "HPH", "KHH", "ONE JVH (Haiphong-Kaohsiung)", src.net(142), (),
        2.0 * 24.0, "ONE East Asia-Japan Service 2026, JVH northbound transit table HPH->KHH 2 d "
        "(verified, data_v2/source_verification.csv)", services_note="ONE JVH (L142) only"),
    # ---- hub onward mainlines
    Leg("HKG-BUS", "HKG", "BUS", "ONE AX1/AX2/KC2/KCI (HK-Pusan)", src.net(145), (),
        5.0 * 24.0, src.net(145, "HK-Pusan 4-7 d; median of AX2 4, KC2/KCI 5, AX1 7"),
        services_same=4, services_all=4,
        services_note="ONE AX1/AX2/KC2/KCI (L145), all ONE; blank sailings in 1-2 of 5 weeks NOT netted out"),
    Leg("HKG-TYO", "HKG", "TYO", "ONE JTV3 / COSCO (HK-Tokyo)", src.net(143) + "; " + src.net(157), (),
        5.0 * 24.0, src.net(143, "LCH-TYO 9 d minus LCH-HKG 4 d, 2018 pro-forma (derived)"),
        services_same=1, services_all=2,
        services_note="COSCO HK-Xiamen-Tokyo (L157) and Interasia/Wan Hai HK-Shekou-Xiamen-Tokyo (L156); JTV3 "
                      "(2018) historical; ONE JSM/JSM3 backtrack to Singapore"),
    Leg("HKG-SHA", "HKG", "SHA", "HASCO (HK-Taichung-Shanghai)", src.net(157), ("TXG",),
        services_note="HASCO (L157); Interasia (L156) calls Tokyo first"),
    Leg("KHH-TYO", "KHH", "TYO", ">= 8 Kaohsiung-Tokyo loops (TYO22)", src.net(249), ("TXG",),
        services_same=1, services_all=2,
        services_note="ONE JVH KHH-Hakata-Tokyo (L142) and Evergreen/YM KHH-Taipei-Tokyo (L151); the TYO22 count "
                      "'>= 8 loops calling both Kaohsiung and Tokyo' (L249) is unchecked for direction and carrier"),
]}


# --------------------------------------------------------------------------- routes
@dataclass(frozen=True)
class RouteSpec:
    """A candidate route of a corridor."""
    route_id: str
    corridor: str
    origin: str
    dest: str
    hub: str | None
    legs: tuple[str, ...]
    reason: str

    @property
    def kind(self) -> str:
        return "direct" if self.hub is None else "hub"


@dataclass(frozen=True)
class Corridor:
    corridor_id: str
    origin: str
    dest: str
    label: str


CORRIDORS: tuple[Corridor, ...] = (
    Corridor("C1", "CLI", "SHA", "Cat Lai -> Shanghai"),
    Corridor("C2", "CLI", "BUS", "Cat Lai -> Busan"),
    Corridor("C3", "CLI", "TYO", "Cat Lai -> Tokyo"),
    Corridor("C4", "HPH", "BUS", "Hai Phong -> Busan"),
    Corridor("C5", "HPH", "TYO", "Hai Phong -> Tokyo"),
)

HUBS: tuple[str, ...] = ("HKG", "SIN", "KHH")


def _leg_between(a: str, b: str) -> Leg | None:
    return next((leg for leg in LEGS.values() if leg.origin == a and leg.dest == b), None)


def _pair_nm(a: str, b: str, searoute_fn=searoute_nm) -> float:
    return distance(a, b, searoute_fn).used_nm


@dataclass(frozen=True)
class HubAssessment:
    corridor: str
    hub: str
    feeder_documented: bool
    onward_documented: bool
    detour_ratio: float
    included: bool
    reason: str


def assess_hub(corr: Corridor, hub: str, searoute_fn=searoute_nm) -> HubAssessment:
    """Apply the route-inclusion rule to hub ``hub`` on corridor ``corr``."""
    feeder = _leg_between(corr.origin, hub)
    onward = _leg_between(hub, corr.dest)
    via = _pair_nm(corr.origin, hub, searoute_fn) + _pair_nm(hub, corr.dest, searoute_fn)
    ratio = via / _pair_nm(corr.origin, corr.dest, searoute_fn)
    ok_ratio = ratio <= MAX_DETOUR_RATIO + 1e-12
    included = feeder is not None and onward is not None and ok_ratio
    parts = []
    parts.append(f"feeder {'documented: ' + feeder.service if feeder else 'NOT documented in sheet sec. 2a'}")
    parts.append(f"onward {'documented: ' + onward.service if onward else 'NOT documented in sheet sec. 2a'}")
    parts.append(f"detour {ratio:.2f} ({'<=' if ok_ratio else '>'} {MAX_DETOUR_RATIO})")
    return HubAssessment(corr.corridor_id, hub, feeder is not None, onward is not None,
                         ratio, included, "; ".join(parts))


def candidate_routes(corr: Corridor, hubs: tuple[str, ...] = HUBS,
                     searoute_fn=searoute_nm) -> list[RouteSpec]:
    """Direct route (if documented) plus each hub route passing the rule."""
    routes: list[RouteSpec] = []
    direct = _leg_between(corr.origin, corr.dest)
    if direct is not None:
        routes.append(RouteSpec(f"{corr.corridor_id}-direct", corr.corridor_id, corr.origin, corr.dest,
                                None, (direct.leg_id,), f"direct service documented: {direct.service} [{direct.service_source}]"))
    for hub in hubs:
        a = assess_hub(corr, hub, searoute_fn)
        if a.included:
            routes.append(RouteSpec(f"{corr.corridor_id}-via-{hub}", corr.corridor_id, corr.origin, corr.dest,
                                    hub, (f"{corr.origin}-{hub}", f"{hub}-{corr.dest}"), a.reason))
    return routes


def route_table(searoute_fn=searoute_nm) -> pd.DataFrame:
    """One row per (corridor, direct-or-hub) option, included or not, with the reason."""
    rows = []
    for corr in CORRIDORS:
        direct = _leg_between(corr.origin, corr.dest)
        rows.append(dict(Corridor=corr.corridor_id, Label=corr.label, Option="direct",
                         Included=direct is not None,
                         Reason=(f"documented same-vessel service: {direct.service} [{direct.service_source}]"
                                 if direct else "no documented direct service")))
        for hub in HUBS:
            a = assess_hub(corr, hub, searoute_fn)
            rows.append(dict(Corridor=corr.corridor_id, Label=corr.label, Option=f"via {hub}",
                             Included=a.included, Reason=a.reason))
    return pd.DataFrame(rows)


def distance_table(searoute_fn=searoute_nm) -> pd.DataFrame:
    """All Pub. 151 pairs plus every leg pair, with the searoute cross-check."""
    pairs = sorted(set(P151) | {(leg.origin, leg.dest) for leg in LEGS.values()})
    rows = []
    for a, b in pairs:
        rec = distance(a, b, searoute_fn)
        rows.append(dict(From=a, To=b, P151_nm=rec.p151_nm, P151_tag=rec.p151_tag,
                         Sheet_Line=rec.p151_line, Searoute_nm=round(rec.searoute_nm, 1),
                         Rel_Diff=round(rec.rel_diff, 4) if rec.p151_nm else None,
                         Flag_gt5pct=rec.flagged,
                         Known_Disagreeing=(a, b) in KNOWN_DISAGREEING or (b, a) in KNOWN_DISAGREEING,
                         Used_nm=round(rec.used_nm, 1), Used_Source=rec.used_source))
    return pd.DataFrame(rows)
