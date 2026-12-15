#!/usr/bin/env python3
"""R3 Part B: the conditional map (full factorial, no privileged base cell).

Axes:
- rollover mode {calibrated_total, exogenous_literal};
- re-protection wait {24, 48, 72, 120, 168 h common to origin and hub, per_leg_same, per_leg_all};
- origin rollover rate {0, 0.25, 0.5, 1.0} x the hub's sourced TOTAL share (0.20 normal / 0.42 congested);
- decay ratio r {0.60, 0.73, 0.86, 0.95, 1.00};
- quality cap {240, 288, ..., 528} SEH;
- deadline {buyer-fixed = direct plan + 72 h, route-own = own plan + 72 h};
- transshipment freight {equal, 300 USD cheaper} (ASSUMED).

Every cell is the truth evaluation of the short list (routes x {std, int, miss-only
non-anticipative} x allowance 0..240 h) on ONE common truth population (n scenarios,
role truth index 0). Jobs = (mode, wait, origin level) groups; each writes its cell
rows and policy rows once, keyed on calibration + code + spec hash (resumable).

Writes results/v2/r3_map/{cells.csv, policies.csv.gz, run_config.json}.
Usage: python experiments/run_v2_r3_map.py [--workers 12] [--n 100000]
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

from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.r3 import evaluate_group  # noqa: E402
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, make_econ, make_params,  # noqa: E402
                           make_product, spec_of, write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r3_map"
MODES = ("calibrated_total", "exogenous_literal")
H_COMMON = (24.0, 48.0, 72.0, 120.0, 168.0)
PO_LEVELS = (0.0, 0.25, 0.5, 1.0)
RATIOS = (0.60, 0.73, 0.86, 0.95, 1.00)
CAPS = (240.0, 288.0, 336.0, 384.0, 432.0, 480.0, 528.0)
DEADLINES = ("buyer", "route_own")
FREIGHT = (0.0, -300.0)
SLACK = 72.0
DECLARED = ("roll_mode", "headway_rule", "headway", "origin_headway", "origin_roll_p_normal",
            "origin_roll_p_congested")
LABELS = ("group", "h_label", "po_level")


def h_levels() -> dict[str, dict]:
    out = {f"{h:g}": dict(headway_rule="fixed", headway=h, origin_headway=h) for h in H_COMMON}
    out["leg_same"] = dict(headway_rule="per_leg_same", headway=BASE["headway"], origin_headway=BASE["origin_headway"])
    out["leg_all"] = dict(headway_rule="per_leg_all", headway=BASE["headway"], origin_headway=BASE["origin_headway"])
    return out


def group_specs(n: int) -> list[dict]:
    pn, pc = BASE["roll_p_normal"], BASE["roll_p_congested"]
    return [spec_of(roll_mode=m, origin_roll_p_normal=po * pn, origin_roll_p_congested=po * pc, n_truth=n,
                    group=f"{m}|h={hl}|po={po:g}", h_label=hl, po_level=po, **hk)
            for m, (hl, hk), po in itertools.product(MODES, h_levels().items(), PO_LEVELS)]


def job(g: dict) -> list[dict]:
    params, econ, product = make_params(g), make_econ(g), make_product(g)
    rows = []
    for c in CORRIDOR_IDS:
        cells, pols = evaluate_group(c, params, g["seed"], g["n_truth"], product, econ, RATIOS, CAPS, DEADLINES,
                                     FREIGHT, SLACK)
        lab = dict(Mode=g["roll_mode"], h=g["h_label"], po=g["po_level"], Corridor=c)
        rows += [dict(lab, Kind_row="cell", **x) for x in cells]
        rows += [dict(lab, Kind_row="policy", **x) for x in pols]
    return rows


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n", type=int, default=100_000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    groups = group_specs(args.n)
    write_run_config(OUT, groups, DECLARED, labels=LABELS, script=Path(__file__).name, n_truth=args.n,
                     axes=dict(modes=MODES, h_common=H_COMMON, h_rules=("per_leg_same", "per_leg_all"),
                               po_levels=PO_LEVELS, ratios=RATIOS, caps=CAPS, deadlines=DEADLINES,
                               freight_delta=FREIGHT, slack_h=SLACK),
                     crn="one truth draw (role truth, index 0, seed BASE) shared by every cell",
                     design="full factorial: 2 x 7 x 4 x 5 x 7 x 2 x 2 = 7,840 cells x 5 corridors")
    df = run_jobs(job, groups, lambda s: s["group"].replace("|", "_").replace("=", ""), OUT / "jobs", args.workers,
                  declared=DECLARED, labels=LABELS)
    err = df[df.get("Error", pd.Series("", index=df.index)).fillna("").astype(str).str.len() > 0]
    if len(err):
        print(err[["group", "Error"]].drop_duplicates().to_string())
    df[df.Kind_row == "cell"].dropna(axis=1, how="all").to_csv(OUT / "cells.csv", index=False)
    df[df.Kind_row == "policy"].dropna(axis=1, how="all").to_csv(OUT / "policies.csv.gz", index=False)
    print(f"{(df.Kind_row == 'cell').sum()} corridor-cells, wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
