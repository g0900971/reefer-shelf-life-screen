#!/usr/bin/env python3
"""R4 item 4: conditional thresholds in physical units, interpolated on the simulator.

Setting: calibrated_total, buyer-fixed deadline (direct plan + 72 h), equal freight, 60 h hub buffer,
calibrated acceptance thresholds. Every scan runs on TWO independent truth populations (truth role
indices 0 and 1, 100,000 scenarios each). The half-difference between them is reported as the Monte
Carlo uncertainty; a threshold whose two estimates differ by more than one scan step is flagged
knife-edge.

Scans (feasibility is monotone in each scanned quantity, so a fine scan is a bisection with a fixed
tolerance of half a step):
- A. largest common wait per missed sailing h (origin and hub), scanned from 12 to 336 h in 6 h steps
  (tolerance +/- 3 h), for origin-roll levels {0.25, 0.5, 1.0} x the hub share, r {0.60, 0.73, 0.86}
  and caps 240-528 SEH;
- B. largest origin-roll level m (P(origin miss) = m x 0.20 normal / m x 0.42 congested), scanned from
  0 to 2.0 in 0.05 steps (tolerance +/- 0.025), for waits {48 h, 168 h, per_leg_same} x r x caps;
- C. smallest cap (SEH) at which the corridor has an acceptable policy, exact per policy (breach
  quantile; ES bisection to 0.25 SEH), for r {0.60, 0.73, 0.86, 0.95, 1.00} at (wait, origin level)
  {(leg_same, 0), (leg_same, 0.5), (48, 0.5), (168, 0.5)};
- D. smallest r at which the least-cost acceptable policy uses 10 C, scanned from 0.50 to 1.00 in 0.01
  steps, by cap, at (leg_same, 0) and (leg_same, 0.5); also the allowance of the least-cost policy.

Writes results/v2/r4_thresholds/{scan_rows.csv.gz, T_wait.csv, T_origin.csv, T_cap.csv, T_rstd.csv,
run_config.json}.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.r4 import cell_summary, corridor_sims, deadline, score, tail_stats  # noqa: E402
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, make_econ, make_params,  # noqa: E402
                           make_product, spec_of, write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r4_thresholds"
SEEDS = (0, 1)
CAPS = (240.0, 288.0, 336.0, 384.0, 432.0, 480.0, 528.0)
RATIOS = (0.60, 0.73, 0.86)
H_SCAN = tuple(float(h) for h in range(12, 337, 6))
M_SCAN = tuple(round(0.05 * i, 2) for i in range(41))
R_SCAN = tuple(round(0.50 + 0.01 * i, 2) for i in range(51))
SLACK = 72.0
PN, PC = BASE["roll_p_normal"], BASE["roll_p_congested"]


def wait_kw(h) -> dict:
    if h == "leg_same":
        return dict(headway_rule="per_leg_same")
    return dict(headway_rule="fixed", headway=float(h), origin_headway=float(h))


def feas_rows(spec: dict, corridor: str, ratios, caps, idx: int) -> list[dict]:
    params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
    sims, _ = corridor_sims(corridor, params, spec["seed"], spec["n_truth"], product, econ, ratios, truth_index=idx)
    out = []
    for r in ratios:
        rs = [s for s in sims if s.r == r]
        for cap in caps:
            cs = cell_summary([score(s, cap, deadline("buyer", corridor, s, params, SLACK), econ, product.value_usd)
                               for s in rs])
            out.append(dict(r=r, Cap=cap, Feasible=cs["Feasible"], Best_Cooling=cs["Best_Cooling"],
                            Best_Kind=cs["Best_Kind"], Best_Allow_h=cs["Best_Allow_h"], Knife=cs["Knife_edge"]))
    return out


def min_cap(spec: dict, corridor: str, ratios, idx: int) -> list[dict]:
    """Exact smallest cap per r: min over service-feasible policies of max(breach cap, ES cap)."""
    params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
    sims, _ = corridor_sims(corridor, params, spec["seed"], spec["n_truth"], product, econ, ratios, truth_index=idx)
    out = []
    for r in ratios:
        best = (np.inf, "")
        for s in (x for x in sims if x.r == r):
            p = score(s, 384.0, deadline("buyer", corridor, s, params, SLACK), econ, product.value_usd)
            if not p["Pass_service"]:
                continue
            n = s.n
            c_br = float(s.z[n - int(math.floor(econ.beta * n)) - 1])    # #(z > cap) <= beta n
            lo, hi = float(s.z[0]) - 1.0, float(s.z[-1])
            while hi - lo > 0.25:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if tail_stats(s, mid, econ.alpha)[0] > econ.gamma_h else (lo, mid)
            c = max(c_br, hi)
            if c < best[0]:
                best = (c, f"{s.route} {s.cooling} +{p['Allow_h']:.0f}h")
        out.append(dict(r=r, Min_cap_SEH=best[0], Min_cap_days=best[0] / 24.0, Policy=best[1]))
    return out


def job(js: dict) -> list[dict]:
    kind, c, idx = js["scan"], js["corridor"], js["truth_idx"]
    rows = []
    if kind == "A":
        for h in H_SCAN:
            spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                           origin_roll_p_congested=js["po"] * PC, **wait_kw(h))
            rows += [dict(Scan="A", Corridor=c, idx=idx, po=js["po"], h=h, **x) for x in feas_rows(spec, c, RATIOS, CAPS, idx)]
    elif kind == "B":
        for m in M_SCAN:
            spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=m * PN,
                           origin_roll_p_congested=min(1.0, m * PC), **wait_kw(js["h"]))
            rows += [dict(Scan="B", Corridor=c, idx=idx, h=str(js["h"]), m=m, **x)
                     for x in feas_rows(spec, c, RATIOS, CAPS, idx)]
    elif kind == "C":
        spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                       origin_roll_p_congested=js["po"] * PC, **wait_kw(js["h"]))
        rows += [dict(Scan="C", Corridor=c, idx=idx, h=str(js["h"]), po=js["po"], **x)
                 for x in min_cap(spec, c, (0.60, 0.73, 0.86, 0.95, 1.00), idx)]
    else:
        spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                       origin_roll_p_congested=js["po"] * PC, **wait_kw("leg_same"))
        rows += [dict(Scan="D", Corridor=c, idx=idx, h="leg_same", po=js["po"], **x)
                 for x in feas_rows(spec, c, R_SCAN, CAPS, idx)]
    return rows


def last_true(xs, fs) -> float:
    """Largest scanned value with feasibility at it and at every smaller value (monotone threshold)."""
    best = -np.inf
    for x, f in zip(xs, fs):
        if not f:
            break
        best = x
    return best


def summarise(df: pd.DataFrame) -> None:
    def two_seed(g, key, val_fn, step):
        vals = {i: val_fn(gg.sort_values(key)) for i, gg in g.groupby("idx")}
        a, b = vals.get(0, np.nan), vals.get(1, np.nan)
        both = [v for v in (a, b) if np.isfinite(v)]
        est = float(np.mean(both)) if both else (-np.inf)
        return dict(Seed0=a, Seed1=b, Estimate=est, MC_halfdiff=abs(a - b) / 2 if len(both) == 2 else np.nan,
                    Knife_edge=bool(len(both) != 2 and (np.isfinite(a) or np.isfinite(b))) or
                    (len(both) == 2 and abs(a - b) > step))
    A = df[df.Scan == "A"]
    tA = pd.DataFrame([dict(Corridor=k[0], po=k[1], r=k[2], Cap=k[3], Cap_days=k[3] / 24.0,
                            **two_seed(g, "h", lambda gg: last_true(gg.h, gg.Feasible), 6.0))
                       for k, g in A.groupby(["Corridor", "po", "r", "Cap"])])
    tA["Largest_wait_h"] = tA.Estimate.map(lambda v: "infeasible at 12 h" if not np.isfinite(v)
                                          else (">= 336 h" if v >= 336 else f"{v:.0f}"))
    tA.to_csv(OUT / "T_wait.csv", index=False)
    B = df[df.Scan == "B"]
    tB = pd.DataFrame([dict(Corridor=k[0], h=k[1], r=k[2], Cap=k[3], Cap_days=k[3] / 24.0,
                            **two_seed(g, "m", lambda gg: last_true(gg.m, gg.Feasible), 0.05))
                       for k, g in B.groupby(["Corridor", "h", "r", "Cap"])])
    tB["P_origin_normal"] = tB.Estimate * PN
    tB["P_origin_congested"] = np.minimum(tB.Estimate * PC, 1.0)
    tB.to_csv(OUT / "T_origin.csv", index=False)
    C = df[df.Scan == "C"]
    tC = C.pivot_table(index=["Corridor", "h", "po", "r"], columns="idx", values="Min_cap_SEH").reset_index()
    tC.columns = [str(x) for x in tC.columns]
    tC["Min_cap_SEH"] = tC[["0", "1"]].mean(axis=1)
    tC["MC_halfdiff"] = (tC["0"] - tC["1"]).abs() / 2
    tC["Min_cap_days"] = tC.Min_cap_SEH / 24.0
    tC["Shelf_life_left_needed_at_L30_d"] = 30.0 - tC.Min_cap_days
    tC.to_csv(OUT / "T_cap.csv", index=False)
    D = df[df.Scan == "D"]
    rows = []
    for k, g in D.groupby(["Corridor", "po", "Cap"]):
        per = {}
        for i, gg in g.groupby("idx"):
            gg = gg.sort_values("r")
            std = gg[gg.Feasible & (gg.Best_Cooling == "std")].r
            feas = gg[gg.Feasible].r
            per[i] = (float(std.min()) if len(std) else np.nan, float(feas.max()) if len(feas) else np.nan,
                      gg[gg.Feasible].Best_Allow_h.tolist())
        rows.append(dict(Corridor=k[0], po=k[1], Cap=k[2], R_std_seed0=per[0][0], R_std_seed1=per[1][0],
                         R_max_feasible_seed0=per[0][1], R_max_feasible_seed1=per[1][1],
                         Allow_h_range=(f"{min(per[0][2]):.0f}-{max(per[0][2]):.0f}" if per[0][2] else "-")))
    tD = pd.DataFrame(rows)
    tD["Knife_edge"] = (tD.R_std_seed0 - tD.R_std_seed1).abs() > 0.01
    tD.to_csv(OUT / "T_rstd.csv", index=False)


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.perf_counter()
    js = ([dict(scan="A", corridor=c, truth_idx=i, po=po) for c in CORRIDOR_IDS for i in SEEDS for po in (0.25, 0.5, 1.0)]
          + [dict(scan="B", corridor=c, truth_idx=i, h=h) for c in CORRIDOR_IDS for i in SEEDS
             for h in (48.0, 168.0, "leg_same")]
          + [dict(scan="C", corridor=c, truth_idx=i, h=h, po=po) for c in CORRIDOR_IDS for i in SEEDS
             for h, po in (("leg_same", 0.0), ("leg_same", 0.5), (48.0, 0.5), (168.0, 0.5))]
          + [dict(scan="D", corridor=c, truth_idx=i, po=po) for c in CORRIDOR_IDS for i in SEEDS for po in (0.0, 0.5)])
    write_run_config(OUT, [spec_of(roll_mode="calibrated_total")], ("roll_mode",), script=Path(__file__).name,
                     scans=dict(h=H_SCAN, m=M_SCAN, r=R_SCAN, caps=CAPS, ratios=RATIOS), seeds=SEEDS,
                     setting="calibrated_total, buyer deadline + 72 h, equal freight, B 60 h, calibrated thresholds")
    df = run_jobs(job, js, lambda s: "_".join(str(v) for v in s.values()), OUT / "jobs", args.workers)
    df.to_csv(OUT / "scan_rows.csv.gz", index=False)
    summarise(df)
    print(f"{len(df)} rows, wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
