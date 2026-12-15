#!/usr/bin/env python3
"""R3 A6: can any (planned buffer x re-protection wait x rollover mode) match BOTH sourced targets?

For each combination and hub route, on a large mixed population (and by hub regime),
the script reports:
- the total P(M >= 1);
- the mean and p90 transshipment dwell (days).

Sourced targets (network_sheet.md L211-226, L243, L259-260):
- total rollover share: normal 0.192-0.215; congested 0.30-0.42 (2020; peak 0.42);
- transshipment dwell (COGO, all boxes, regime unstated): HKG 5.7-6.7 d, KHH 7.5-8.9 d;
- regime-specific reading: pre-congestion <= 5 d, and the sheet's congested check 8.2 d
  (SIN 7.1-8.8 d), so congested 7-9 d.

Consistency tests per route:
- R (rollover): normal and congested P(M >= 1) both within the sourced ranges;
- D1 (dwell, mixed): mixed-population mean dwell within the hub's COGO band;
- D2 (dwell, by regime): normal mean <= 5 d and congested mean in [7, 9] d.
A combination is consistent iff R and (D1 or D2) hold on every hub route.

No parameter outside the grid (shared-queue weight, waits, buffer distribution) is changed.
Writes results/v2/r3_dwell/{dwell_grid.csv, consistency.csv, run_config.json}.
Usage: python experiments/run_v2_r3_dwell.py [--n 200000]
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.v2.r2 import corridor_samples, mode_evidence, network_draw  # noqa: E402
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, make_params, spec_of,  # noqa: E402
                           write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r3_dwell"
MODES = ("calibrated_total", "exogenous_literal")
BUFFERS = (36.0, 48.0, 60.0, 72.0, 96.0, 120.0)
H = {**{f"{h:g}": dict(headway_rule="fixed", headway=h, origin_headway=h) for h in (24.0, 48.0, 72.0, 120.0, 168.0)},
     "leg_same": dict(headway_rule="per_leg_same"), "leg_all": dict(headway_rule="per_leg_all")}
ROLL_NORMAL = (0.192, 0.215)
ROLL_CONG = (0.30, 0.42)
MC_TOL = 0.005
DWELL_MIXED = {"HKG": (5.7, 6.7), "KHH": (7.5, 8.9)}
DECLARED = ("roll_mode", "headway_rule", "headway", "origin_headway", "hub_buffer")


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200_000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    specs = {(m, hl, b): spec_of(roll_mode=m, hub_buffer=b, **hk)
             for m, (hl, hk), b in itertools.product(MODES, H.items(), BUFFERS)}
    write_run_config(OUT, list(specs.values()), DECLARED, script=Path(__file__).name, n_population=args.n,
                     targets=dict(roll_normal=ROLL_NORMAL, roll_congested=ROLL_CONG, dwell_mixed=DWELL_MIXED,
                                  dwell_regime="normal <= 5 d, congested 7-9 d"),
                     population="truth role index 1, mixed regime (30% congested)")
    rows = []
    for (m, hl, b), spec in specs.items():
        params = make_params(spec)
        draw = network_draw(params, spec["seed"], args.n, role="truth", index=1)
        for c in CORRIDOR_IDS:
            for rid, s in corridor_samples(c, params, spec["seed"], draw).items():
                if s.model.is_hub:
                    rows.append(dict(Mode=m, h=hl, Buffer_h=b, Corridor=c, Route=rid, Hub=s.model.spec.hub,
                                     h_hub=s.model.headway, p_exo_normal=s.rolls.p_exo_normal,
                                     p_exo_congested=s.rolls.p_exo_congested,
                                     **mode_evidence(s.model, s.X, s.congested, params)))
    df = pd.DataFrame(rows)
    lo_m = df.Hub.map(lambda h: DWELL_MIXED[h][0])
    hi_m = df.Hub.map(lambda h: DWELL_MIXED[h][1])
    tol = MC_TOL   # Monte Carlo tolerance on the share bounds (SE about 0.0015 at n = 200,000)
    df["R_ok"] = (df.normal_P_M_ge1.between(ROLL_NORMAL[0] - tol, ROLL_NORMAL[1] + tol)
                  & df.congested_P_M_ge1.between(ROLL_CONG[0] - tol, ROLL_CONG[1] + tol))
    df["D1_ok"] = df.mixed_dwell_mean_d.between(lo_m, hi_m)
    df["D2_ok"] = (df.normal_dwell_mean_d <= 5.0) & df.congested_dwell_mean_d.between(7.0, 9.0)
    df["Cong_ge_normal"] = df.congested_dwell_mean_d >= df.normal_dwell_mean_d
    df["Both_ok"] = df.R_ok & (df.D1_ok | df.D2_ok)
    df.to_csv(OUT / "dwell_grid.csv", index=False)
    con = df.groupby(["Mode", "h", "Buffer_h"]).agg(
        Routes=("Route", "count"), R_ok=("R_ok", "sum"), D1_ok=("D1_ok", "sum"), D2_ok=("D2_ok", "sum"),
        Both_ok=("Both_ok", "sum"), Cong_ge_normal=("Cong_ge_normal", "sum"),
        P_cong=("congested_P_M_ge1", lambda s: f"{s.min():.2f}-{s.max():.2f}"),
        Dwell_mixed=("mixed_dwell_mean_d", lambda s: f"{s.min():.1f}-{s.max():.1f}"),
        Dwell_normal=("normal_dwell_mean_d", lambda s: f"{s.min():.1f}-{s.max():.1f}"),
        Dwell_cong=("congested_dwell_mean_d", lambda s: f"{s.min():.1f}-{s.max():.1f}"),
        P90_mixed=("mixed_dwell_p90_d", lambda s: f"{s.min():.1f}-{s.max():.1f}")).reset_index()
    con["Consistent_all_routes"] = con.Both_ok == con.Routes
    con.to_csv(OUT / "consistency.csv", index=False)
    pd.set_option("display.width", 250)
    print(con.to_string(index=False))
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
