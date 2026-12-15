#!/usr/bin/env python3
"""R4 map: corrected code (endogenous-miss timing, CLI-TYO count, guard), hub buffers, acceptance thresholds.

Jobs (each evaluates all five corridors on one common truth population of n scenarios):
- B60 x {calibrated_total, exogenous_literal} x 7 waits x 4 origin levels: the full r3 grid, rerun on the
  corrected code;
- {B96, B120, Bhub (HKG 101 h, KHH 145 h: the buffers that match each hub's sourced mean dwell under
  calibrated_total, 168 h wait; results/v2/r4_dwell/buffer_fit.csv)} x calibrated_total x 7 waits x
  4 origin levels.
Cells: r {0.60, 0.73, 0.86, 0.95, 1.00} x cap {240..528} x deadline {buyer, route_own} x freight {0, -300}.

Acceptance thresholds (B60, calibrated_total groups, buyer deadline, equal freight):
- one at a time around the base thresholds (Gamma 24, beta 0.10, service 0.95, allowance cap 240 h,
  Y_ref 12 h): Gamma {12, 24, 36, 48, 72}, beta {0.05, 0.10, 0.15, 0.20}, service {0.90, 0.95, 0.97},
  allowance cap {120, 240, 360, 480} h, Y_ref {6, 12, 24, 48} h, over all r and caps;
- jointly, on a thinned grid: Gamma {12, 24, 48, 72} x beta {0.05, 0.10, 0.20} x service {0.90, 0.95}
  x cap {120, 240, 480} h, at r {0.60, 0.73, 0.86} and caps {288, 384, 480}.

Writes results/v2/r4_map/{cells.csv.gz, acceptance.csv.gz, run_config.json}.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.r4 import cells, corridor_sims, deadline, score, cell_summary  # noqa: E402
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, make_econ, make_params,  # noqa: E402
                           make_product, spec_of, write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r4_map"
H_COMMON = (24.0, 48.0, 72.0, 120.0, 168.0)
PO_LEVELS = (0.0, 0.25, 0.5, 1.0)
RATIOS = (0.60, 0.73, 0.86, 0.95, 1.00)
CAPS = (240.0, 288.0, 336.0, 384.0, 432.0, 480.0, 528.0)
RULES = ("buyer", "route_own")
FREIGHT = (0.0, -300.0)
SLACK = 72.0
HUB_FIT = (("HKG", 101.0), ("KHH", 145.0))
BUFFERS = {"B60": dict(hub_buffer=60.0), "B96": dict(hub_buffer=96.0), "B120": dict(hub_buffer=120.0),
           "Bhub": dict(hub_buffer_by_hub=HUB_FIT)}
OAT = ([("Gamma", dict(gamma_h=g)) for g in (12.0, 24.0, 36.0, 48.0, 72.0)]
       + [("beta", dict(beta=b)) for b in (0.05, 0.10, 0.15, 0.20)]
       + [("service", dict(service=s)) for s in (0.90, 0.95, 0.97)]
       + [("allow_cap_h", dict(allowance_max_steps=m)) for m in (10, 20, 30, 40)]
       + [("Y_ref_h", dict(y_ref_h=y)) for y in (6.0, 12.0, 24.0, 48.0)])
JOINT = list(itertools.product((12.0, 24.0, 48.0, 72.0), (0.05, 0.10, 0.20), (0.90, 0.95), (10, 20, 40)))
JOINT_R, JOINT_CAPS = (0.60, 0.73, 0.86), (288.0, 384.0, 480.0)
DECLARED = ("roll_mode", "headway_rule", "headway", "origin_headway", "origin_roll_p_normal",
            "origin_roll_p_congested", "hub_buffer", "hub_buffer_by_hub")
LABELS = ("group", "h_label", "po_level", "buffer")


def h_levels() -> dict[str, dict]:
    out = {f"{h:g}": dict(headway_rule="fixed", headway=h, origin_headway=h) for h in H_COMMON}
    out["leg_same"] = dict(headway_rule="per_leg_same", headway=BASE["headway"], origin_headway=BASE["origin_headway"])
    out["leg_all"] = dict(headway_rule="per_leg_all", headway=BASE["headway"], origin_headway=BASE["origin_headway"])
    return out


def group_specs(n: int) -> list[dict]:
    pn, pc = BASE["roll_p_normal"], BASE["roll_p_congested"]
    out = []
    for buf, kb in BUFFERS.items():
        modes = ("calibrated_total", "exogenous_literal") if buf == "B60" else ("calibrated_total",)
        for m, (hl, hk), po in itertools.product(modes, h_levels().items(), PO_LEVELS):
            out.append(spec_of(roll_mode=m, origin_roll_p_normal=po * pn, origin_roll_p_congested=po * pc,
                               n_truth=n, group=f"{buf}|{m}|h={hl}|po={po:g}", h_label=hl, po_level=po, buffer=buf,
                               **hk, **kb))
    return out


def acceptance_rows(sims, c: str, params, econ0, value: float) -> list[dict]:
    rows = []
    variants = [(name, kw, RATIOS, CAPS) for name, kw in OAT]
    variants += [("joint", dict(gamma_h=g, beta=b, service=s, allowance_max_steps=m), JOINT_R, JOINT_CAPS)
                 for g, b, s, m in JOINT]
    for name, kw, ratios, caps in variants:
        econ = replace(econ0, **kw)
        for r in ratios:
            rs = [s for s in sims if s.r == r]
            for cap in caps:
                pols = [score(s, cap, deadline("buyer", c, s, params, SLACK), econ, value) for s in rs]
                cs = cell_summary(pols)
                rows.append(dict(Variant=name, Gamma=econ.gamma_h, beta=econ.beta, service=econ.service,
                                 Allow_cap_h=12.0 * econ.allowance_max_steps, Y_ref=econ.y_ref_h, r=r, Cap=cap,
                                 Feasible=cs["Feasible"], Best_Kind=cs["Best_Kind"], Best_Cooling=cs["Best_Cooling"],
                                 Best_Allow_h=cs["Best_Allow_h"], Binds_service=cs["Binds_service"],
                                 Binds_es=cs["Binds_es"], Binds_breach=cs["Binds_breach"], Knife_edge=cs["Knife_edge"]))
    return rows


def job(g: dict) -> list[dict]:
    params, econ, product = make_params(g), make_econ(g), make_product(g)
    rows = []
    for c in CORRIDOR_IDS:
        sims, _ = corridor_sims(c, params, g["seed"], g["n_truth"], product, econ, RATIOS)
        lab = dict(Buffer=g["buffer"], Mode=g["roll_mode"], h=g["h_label"], po=g["po_level"], Corridor=c)
        rows += [dict(lab, Kind_row="cell", **x)
                 for x in cells(sims, c, params, econ, product.value_usd, RATIOS, CAPS, RULES, FREIGHT, SLACK)]
        if g["buffer"] == "B60" and g["roll_mode"] == "calibrated_total":
            rows += [dict(lab, Kind_row="acc", **x) for x in acceptance_rows(sims, c, params, econ, product.value_usd)]
    return rows


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=100_000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    groups = group_specs(args.n)
    write_run_config(OUT, groups, DECLARED, labels=LABELS, script=Path(__file__).name, n_truth=args.n,
                     axes=dict(h_common=H_COMMON, po=PO_LEVELS, ratios=RATIOS, caps=CAPS, rules=RULES,
                               freight=FREIGHT, slack=SLACK, buffers={k: str(v) for k, v in BUFFERS.items()}),
                     acceptance=dict(oat=[(n, str(k)) for n, k in OAT], joint=JOINT, joint_r=JOINT_R,
                                     joint_caps=JOINT_CAPS))
    df = run_jobs(job, groups, lambda s: s["group"].replace("|", "_").replace("=", ""), OUT / "jobs", args.workers,
                  declared=DECLARED, labels=LABELS)
    if "Error" in df and df.Error.fillna("").astype(str).str.len().gt(0).any():
        print(df[df.Error.fillna("").astype(str).str.len() > 0][["group", "Error"]].drop_duplicates().to_string())
    df[df.Kind_row == "cell"].dropna(axis=1, how="all").to_csv(OUT / "cells.csv.gz", index=False)
    df[df.Kind_row == "acc"].dropna(axis=1, how="all").to_csv(OUT / "acceptance.csv.gz", index=False)
    print(f"{(df.Kind_row == 'cell').sum()} cells, {(df.Kind_row == 'acc').sum()} acceptance rows, "
          f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
