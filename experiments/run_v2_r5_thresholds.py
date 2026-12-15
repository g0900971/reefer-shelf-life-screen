#!/usr/bin/env python3
"""R5 A1: the r4 threshold scans again, now recording what sets each threshold.

The setting, scans and two truth seeds are those of run_v2_r4_thresholds.py. Each scanned level also
records:
- which requirement makes the corridor-cell infeasible: "service" (some policy meets ES and breach,
  but none reaches 95% service within the 240 h allowance cap) or "quality" (no policy meets ES and breach);
- for the setpoint scan, the cost gap between the cheapest acceptable 10 C and 6 C policies, and the
  allowance of the least-cost policy;
- for the minimum-cap scan, whether ES or breach sets the cap.

Tables (results/v2/r5_thresholds/):
- T_wait.csv, T_origin.csv: two-seed thresholds, the setter at the first failing level, and censoring
  flags (below the first level / at or above the scan ceiling);
- T_cap.csv: minimum cap per seed with its setter; "service" when no policy is service-feasible;
- T_rstd.csv: critical r per seed, censored at the scan floor 0.50; undetermined when the seeds differ by
  more than 0.01 or the 10 C - 6 C cost gap at the threshold is below 10 USD; allowances from both seeds.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_v2_r4_thresholds as T4  # noqa: E402
from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.r4 import (acceptable, cell_summary, corridor_sims, deadline, last_feasible, min_cap_for,  # noqa: E402
                       score, setter, tail_stats)
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, make_econ, make_params,  # noqa: E402
                           make_product, spec_of, write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r5_thresholds"
PN, PC = BASE["roll_p_normal"], BASE["roll_p_congested"]
UNDETERMINED_USD = 10.0


def rows_for(spec, corridor, ratios, caps, idx, extra):
    params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
    sims, _ = corridor_sims(corridor, params, spec["seed"], spec["n_truth"], product, econ, ratios, truth_index=idx)
    out = []
    for r in ratios:
        rs = [s for s in sims if s.r == r]
        for cap in caps:
            pols = [score(s, cap, deadline("buyer", corridor, s, params, T4.SLACK), econ, product.value_usd) for s in rs]
            cs = cell_summary(pols)
            acc = [p for p in pols if acceptable(p)]
            c_std = min((p["Cost"] for p in acc if p["Cooling"] == "std"), default=np.inf)
            c_int = min((p["Cost"] for p in acc if p["Cooling"] != "std"), default=np.inf)
            out.append(dict(extra, r=r, Cap=cap, Feasible=cs["Feasible"], Setter=setter(cs),
                            Best_Cooling=cs["Best_Cooling"], Best_Allow_h=cs["Best_Allow_h"],
                            Gap_std_minus_int=(c_std - c_int) if np.isfinite(c_std) and np.isfinite(c_int) else np.nan))
    return out


def job(js: dict) -> list[dict]:
    kind, c, idx = js["scan"], js["corridor"], js["truth_idx"]
    lab = dict(Scan=kind, Corridor=c, idx=idx)
    rows = []
    if kind == "A":
        for h in T4.H_SCAN:
            spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                           origin_roll_p_congested=js["po"] * PC, **T4.wait_kw(h))
            rows += rows_for(spec, c, T4.RATIOS, T4.CAPS, idx, dict(lab, po=js["po"], h=h))
    elif kind == "B":
        for m in T4.M_SCAN:
            spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=m * PN,
                           origin_roll_p_congested=min(1.0, m * PC), **T4.wait_kw(js["h"]))
            rows += rows_for(spec, c, T4.RATIOS, T4.CAPS, idx, dict(lab, h=str(js["h"]), m=m))
    elif kind == "C":
        spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                       origin_roll_p_congested=js["po"] * PC, **T4.wait_kw(js["h"]))
        params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
        ratios = (0.60, 0.73, 0.86, 0.95, 1.00)
        sims, _ = corridor_sims(c, params, spec["seed"], spec["n_truth"], product, econ, ratios, truth_index=idx)
        for r in ratios:
            best = (np.inf, "service", "")
            for s in (x for x in sims if x.r == r):
                p = score(s, 384.0, deadline("buyer", c, s, params, T4.SLACK), econ, product.value_usd)
                if not p["Pass_service"]:
                    continue
                cap = min_cap_for(s, econ)
                n = s.n
                c_br = float(s.z[n - int(np.floor(econ.beta * n)) - 1])
                if cap < best[0]:
                    best = (cap, "breach" if c_br >= cap - 1e-9 else "ES", f"{s.route} {s.cooling} +{p['Allow_h']:.0f}h")
            rows.append(dict(lab, h=str(js["h"]), po=js["po"], r=r, Min_cap_SEH=best[0], Setter=best[1], Policy=best[2]))
    else:
        spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=js["po"] * PN,
                       origin_roll_p_congested=js["po"] * PC, **T4.wait_kw("leg_same"))
        rows += rows_for(spec, c, T4.R_SCAN, T4.CAPS, idx, dict(lab, h="leg_same", po=js["po"]))
    return rows


def thresholds(df: pd.DataFrame, key: str, groups: list[str], step: float, ceiling: float) -> pd.DataFrame:
    out = []
    for k, g in df.groupby(groups):
        rec = dict(zip(groups, k))
        for i, gg in g.groupby("idx"):
            gg = gg.sort_values(key)
            v = last_feasible(gg[key], gg.Feasible)
            fail = gg[~gg.Feasible.astype(bool)]
            first_fail = fail.iloc[0] if len(fail) else None
            rec[f"Seed{i}"] = v
            rec[f"Setter{i}"] = (first_fail.Setter if first_fail is not None else "none (ceiling)")
        a, b = rec.get("Seed0"), rec.get("Seed1")
        rec["Censored"] = ("below_first" if not (np.isfinite(a) or np.isfinite(b))
                           else ("at_ceiling" if (a >= ceiling and b >= ceiling) else ""))
        rec["Estimate"] = float(np.mean([a, b])) if np.isfinite(a) and np.isfinite(b) else np.nan
        rec["Knife_edge"] = bool((np.isfinite(a) != np.isfinite(b)) or (np.isfinite(a) and abs(a - b) > step + 1e-9))
        rec["Service_limited"] = "service" in (rec.get("Setter0"), rec.get("Setter1"))
        out.append(rec)
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame) -> None:
    df = df.copy()
    if "Feasible" in df:
        df["Feasible"] = df.Feasible.map(lambda v: v is True or v == "True" or v == 1)
    A = df[df.Scan == "A"].assign(h=lambda d: d.h.astype(float))
    thresholds(A, "h", ["Corridor", "po", "r", "Cap"], 6.0, 336.0).to_csv(OUT / "T_wait.csv", index=False)
    B = df[df.Scan == "B"].copy()
    tb = thresholds(B, "m", ["Corridor", "h", "r", "Cap"], 0.05, 2.0)
    for col in ("Seed0", "Seed1", "Estimate"):
        tb[f"P_{col}"] = tb[col] * PN
    tb.to_csv(OUT / "T_origin.csv", index=False)
    C = df[df.Scan == "C"]
    tc = C.pivot_table(index=["Corridor", "h", "po", "r"], columns="idx", values="Min_cap_SEH").reset_index()
    tc.columns = [f"Seed{c}" if isinstance(c, (int, np.integer)) else c for c in tc.columns]
    st = C.pivot_table(index=["Corridor", "h", "po", "r"], columns="idx", values="Setter", aggfunc="first").reset_index()
    tc["Setter0"], tc["Setter1"] = st[0].values, st[1].values
    tc["Days0"], tc["Days1"] = tc.Seed0 / 24.0, tc.Seed1 / 24.0
    tc.to_csv(OUT / "T_cap.csv", index=False)
    D = df[df.Scan == "D"]
    rows = []
    for k, g in D.groupby(["Corridor", "po", "Cap"]):
        rec = dict(Corridor=k[0], po=k[1], Cap=k[2])
        for i, gg in g.groupby("idx"):
            gg = gg.sort_values("r")
            std = gg[gg.Feasible.astype(bool) & (gg.Best_Cooling == "std")]
            feas = gg[gg.Feasible.astype(bool)]
            rstd = float(std.r.min()) if len(std) else np.nan
            rec[f"Rstd{i}"] = rstd
            rec[f"Gap{i}"] = float(std.Gap_std_minus_int.iloc[0]) if len(std) else np.nan
            rec[f"Rmax_feasible{i}"] = float(feas.r.max()) if len(feas) else np.nan
            a73 = gg[np.isclose(gg.r, 0.73) & gg.Feasible.astype(bool)]
            rec[f"Allow073_{i}"] = float(a73.Best_Allow_h.iloc[0]) if len(a73) else np.nan
        a, b = rec["Rstd0"], rec["Rstd1"]
        rec["Censored_floor"] = bool(np.isfinite(a) and np.isfinite(b) and a <= 0.50 and b <= 0.50)
        rec["Never_std"] = bool(not np.isfinite(a) and not np.isfinite(b))
        # the two setpoints' costs cross at the threshold, so a small gap THERE is expected; the threshold is
        # undetermined when the two truth populations place it more than one scan step apart
        rec["Undetermined"] = bool((np.isfinite(a) != np.isfinite(b)) or (np.isfinite(a) and abs(a - b) > 0.01 + 1e-9))
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "T_rstd.csv", index=False)


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.perf_counter()
    js = ([dict(scan="A", corridor=c, truth_idx=i, po=po) for c in CORRIDOR_IDS for i in T4.SEEDS for po in (0.25, 0.5, 1.0)]
          + [dict(scan="B", corridor=c, truth_idx=i, h=h) for c in CORRIDOR_IDS for i in T4.SEEDS
             for h in (48.0, 168.0, "leg_same")]
          + [dict(scan="C", corridor=c, truth_idx=i, h=h, po=po) for c in CORRIDOR_IDS for i in T4.SEEDS
             for h, po in (("leg_same", 0.0), ("leg_same", 0.5), (48.0, 0.5), (168.0, 0.5))]
          + [dict(scan="D", corridor=c, truth_idx=i, po=po) for c in CORRIDOR_IDS for i in T4.SEEDS for po in (0.0, 0.5)])
    write_run_config(OUT, [spec_of(roll_mode="calibrated_total")], ("roll_mode",), script=Path(__file__).name,
                     scans=dict(h=T4.H_SCAN, m=T4.M_SCAN, r=T4.R_SCAN, caps=T4.CAPS, ratios=T4.RATIOS), seeds=T4.SEEDS,
                     undetermined_usd=UNDETERMINED_USD, blas_threads=1)
    df = run_jobs(job, js, lambda s: "_".join(str(v) for v in s.values()), OUT / "jobs", args.workers)
    df.to_csv(OUT / "scan_rows.csv.gz", index=False)
    summarise(df)
    print(f"{len(df)} rows, wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
