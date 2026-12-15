#!/usr/bin/env python3
"""R4 item 1a: hub-specific planned buffers that reproduce each hub's sourced MEAN transshipment dwell,
and the modelled dwell tail.

Setting: calibrated_total, fixed 168 h wait. For each hub, bisection on the planned buffer B
(tolerance 0.5 h) so that the mixed-regime mean dwell on that hub's routes equals the midpoint of
the sourced band (HKG 5.7-6.7 d -> 6.2 d; KHH 7.5-8.9 d -> 8.2 d). The B values reaching the band
ends are also reported.

Then, for the buffer variants used by the r4 map (60, 96, 120 h and the hub-specific fit), with the
168 h and per_leg_same waits, the script reports mean, p50, p90 and p95 dwell by regime. The sourcing
notes contain no dwell-tail statistic, only monthly means (network_sheet.md L206-226), so the tail is
reported without a target.

Writes results/v2/r4_dwell/{buffer_fit.csv, dwell_tails.csv, run_config.json}.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2.r2 import corridor_samples, network_draw  # noqa: E402
from src.v2.setups import (CORRIDOR_IDS, assert_base_matches_calibration, make_params, spec_of,  # noqa: E402
                           write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r4_dwell"
N = 200_000
BANDS = {"HKG": (5.7, 6.7), "KHH": (7.5, 8.9)}
FIXED168 = dict(roll_mode="calibrated_total", headway_rule="fixed", headway=168.0, origin_headway=168.0)


def hub_dwells(spec: dict, hub: str) -> list[np.ndarray]:
    """Per-route dwell days and hub-regime masks on the hub's routes."""
    params = make_params(spec)
    draw = network_draw(params, spec["seed"], N, role="truth", index=1)
    out = []
    for c in CORRIDOR_IDS:
        for s in corridor_samples(c, params, spec["seed"], draw).values():
            if s.model.is_hub and s.model.spec.hub == hub:
                out.append((s.model.hours(s.X)[:, s.model.hub_stage] / 24.0, s.congested, s.model.route_id))
    return out


def mean_dwell(B: float, hub: str) -> float:
    spec = spec_of(hub_buffer_by_hub=((hub, B),), **FIXED168)
    return float(np.mean([d.mean() for d, _, _ in hub_dwells(spec, hub)]))


def bisect(hub: str, target: float, lo: float = 24.0, hi: float = 240.0, tol: float = 0.5) -> float:
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mean_dwell(mid, hub) < target else (lo, mid)
    return 0.5 * (lo + hi)


def main() -> None:
    assert_base_matches_calibration()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    fit = []
    for hub, (a, b) in BANDS.items():
        row = dict(Hub=hub, Band_d=f"{a}-{b}", Target_mid_d=(a + b) / 2)
        for lab, tgt in (("B_low_end_h", a), ("B_mid_h", (a + b) / 2), ("B_high_end_h", b)):
            row[lab] = round(bisect(hub, tgt), 1)
        fit.append(row)
    fit = pd.DataFrame(fit)
    fit.to_csv(OUT / "buffer_fit.csv", index=False)
    print(fit.to_string(index=False))
    hubspec = tuple((r.Hub, float(r.B_mid_h)) for r in fit.itertuples())
    variants = {"B60": dict(hub_buffer=60.0), "B96": dict(hub_buffer=96.0), "B120": dict(hub_buffer=120.0),
                "Bhub": dict(hub_buffer_by_hub=hubspec)}
    waits = {"168": dict(headway_rule="fixed", headway=168.0, origin_headway=168.0),
             "leg_same": dict(headway_rule="per_leg_same")}
    specs, rows = [], []
    for vb, kb in variants.items():
        for vw, kw in waits.items():
            spec = spec_of(roll_mode="calibrated_total", **kb, **kw)
            specs.append(spec)
            for hub in BANDS:
                for d, cong, rid in hub_dwells(spec, hub):
                    for reg, m in (("mixed", np.ones(len(d), bool)), ("normal", ~cong), ("congested", cong)):
                        x = d[m]
                        rows.append(dict(Buffer=vb, Wait=vw, Hub=hub, Route=rid, Regime=reg, Mean_d=x.mean(),
                                         P50_d=np.percentile(x, 50), P90_d=np.percentile(x, 90),
                                         P95_d=np.percentile(x, 95)))
    tails = pd.DataFrame(rows)
    tails.to_csv(OUT / "dwell_tails.csv", index=False)
    write_run_config(OUT, specs, ("roll_mode", "headway_rule", "headway", "origin_headway", "hub_buffer",
                                  "hub_buffer_by_hub"), script=Path(__file__).name, n=N, bands=BANDS,
                     hub_specific=hubspec, tail_evidence="none in sourcing_notes (monthly means only)")
    pd.set_option("display.width", 200)
    print(tails[tails.Regime == "mixed"].groupby(["Buffer", "Wait", "Hub"])[["Mean_d", "P90_d", "P95_d"]]
          .agg(lambda s: f"{s.min():.1f}-{s.max():.1f}").to_string())
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
