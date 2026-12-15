#!/usr/bin/env python3
"""R4 item 5a/5c: screen replication study with correct denominators and the missing cell types.

5a: the r3 audit runs are re-tabulated with the right denominators: a false approval is counted only
among runs whose screen SELECTED a truly failing policy, i.e. passed the screening gate and margin and
took it to confirmation. Runs rejected at the screen have no selection.

5c: new cells are found by scanning the truth map (calibrated_total, 60 h buffer, 100,000 scenarios):
- T: a transshipment policy is the least-cost acceptable one (route-own deadline, hub USD 300 cheaper);
- S: the least-cost policy that clearly passes ES and breach (|z| > 2) fails service, with true service
  at the allowance cap in [0.93, 0.95);
- B: the least-cost policy that clearly passes service and ES fails breach, with breach in (beta, beta + 0.015];
- W (winner's curse): an acceptable policy exists, and a CHEAPER policy fails marginally
  (ES in (Gamma, 1.15 Gamma] or breach in (beta, beta + 0.015]) while passing the other requirements.
Searched over waits {24, 48, 168, leg_same, leg_all} x origin levels {0, 0.5} x r {0.60, 0.73, 0.86} x
caps x both deadline rules x freight {0, -300} x Gamma {24, 36, 48}; the cell with the largest margin of
its defining property is taken per class (two for W). Each new cell runs 50 replications with fresh
training, screening and confirmation draws.

Writes results/v2/r4_screen/{r3_recomputed.csv, candidates.csv, cells.csv, rows.csv, per_cell.csv,
run_config.json}.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.r4 import acceptable, corridor_sims, deadline, score  # noqa: E402
from src.v2.setups import (BASE, CORRIDOR_IDS, assert_base_matches_calibration, build, make_econ, make_params,  # noqa: E402
                           make_product, spec_of, write_run_config)
from src.v2.shortlist import shortlist_screen  # noqa: E402

OUT = PROJECT_ROOT / "results" / "v2" / "r4_screen"
R3_ROWS = PROJECT_ROOT / "results" / "v2" / "r3_screen_audit" / "rows.csv"
WAITS = ("24", "48", "168", "leg_same", "leg_all")
POS = (0.0, 0.5)
RATIOS = (0.60, 0.73, 0.86)
CAPS = (288.0, 336.0, 384.0, 432.0, 480.0)
GAMMAS = (24.0, 36.0, 48.0)
DECLARED = ("roll_mode", "headway_rule", "headway", "origin_headway", "origin_roll_p_normal",
            "origin_roll_p_congested", "ratio", "remaining", "deadline_rule", "hub_freight_delta_usd", "gamma_h")
LABELS = ("cell", "cell_class")


def cp(k: int, n: int) -> str:
    if n == 0:
        return "n/a (no opportunity)"
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return f"{k}/{n} [{lo:.3f}, {hi:.3f}]"


def tabulate(d: pd.DataFrame) -> dict:
    sel = d[d.Stage != "screen"]                     # a policy passed the screen and went to confirmation
    sel_fail, sel_pass = sel[~sel.truth_pass], sel[sel.truth_pass]
    return dict(Runs=len(d), Rejected_at_screen=int((d.Stage == "screen").sum()), Selected=len(sel),
                Selected_truly_fail=len(sel_fail), Selected_truly_pass=len(sel_pass),
                Selected_hub=int((sel.Route.astype(str).str.contains("via")).sum()),
                False_approvals=cp(int((sel_fail.Verdict == "deploy").sum()), len(sel_fail)),
                Deployed_truly_pass=cp(int((sel_pass.Verdict == "deploy").sum()), len(sel_pass)),
                Rejected_at_confirmation_truly_pass=int((sel_pass.Verdict == "reject").sum()),
                Deployed_any=cp(int((d.Verdict == "deploy").sum()), len(d)))


def wait_kw(h: str) -> dict:
    return (dict(headway_rule=f"per_leg_{h.split('_')[1]}") if h.startswith("leg_")
            else dict(headway_rule="fixed", headway=float(h), origin_headway=float(h)))


def scan() -> pd.DataFrame:
    rows = []
    for h, po in itertools.product(WAITS, POS):
        spec = spec_of(roll_mode="calibrated_total", origin_roll_p_normal=po * BASE["roll_p_normal"],
                       origin_roll_p_congested=po * BASE["roll_p_congested"], **wait_kw(h))
        params, econ0, product = make_params(spec), make_econ(spec), make_product(spec)
        for c in CORRIDOR_IDS:
            sims, _ = corridor_sims(c, params, spec["seed"], spec["n_truth"], product, econ0, RATIOS)
            for r, cap, rule, fd, g in itertools.product(RATIOS, CAPS, ("buyer", "route_own"), (0.0, -300.0), GAMMAS):
                econ = make_econ(dict(spec, gamma_h=g))
                pols = []
                for s in (x for x in sims if x.r == r):
                    p = score(s, cap, deadline(rule, c, s, params, 72.0), econ, product.value_usd)
                    p["Cost"] = p["Cost"] + (fd if p["Kind"] == "hub" else 0.0)
                    if not p["Pass_service"]:   # cost at the cap allowance, for ranking service-failing policies
                        p["Cost_cap"] = (econ.freight_usd + (fd if p["Kind"] == "hub" else 0.0) + s.run_cost
                                         + econ.allowance_price_per_step * econ.allowance_max_steps)
                    pols.append(p)
                acc = [p for p in pols if acceptable(p)]
                best = min(acc, key=lambda p: p["Cost"]) if acc else None
                lab = dict(h=h, po=po, Corridor=c, r=r, Cap=cap, Deadline=rule, Freight_delta=fd, Gamma=g)
                if best is not None and best["Kind"] == "hub":
                    other = min((p["Cost"] for p in acc if p["Kind"] == "direct"), default=np.inf)
                    rows.append(dict(lab, Class="T", Policy=f"{best['Route']} {best['Cooling']}",
                                     Margin=min(other - best["Cost"], 1e4)))
                for p in pols:
                    if p["Pass_es"] and p["Pass_breach"] and min(p["z_es"], p["z_breach"]) > 2 and not p["Pass_service"] \
                            and 0.93 <= p["Service"] < 0.95 and (best is None or p["Cost_cap"] < best["Cost"]):
                        rows.append(dict(lab, Class="S", Policy=f"{p['Route']} {p['Cooling']}", Margin=0.95 - p["Service"],
                                         True_service=p["Service"]))
                    if p["Pass_service"] and p["Pass_es"] and p["z_es"] > 2 and econ.beta < p["Breach"] <= econ.beta + 0.015 \
                            and (best is None or p["Cost"] < best["Cost"]):
                        rows.append(dict(lab, Class="B", Policy=f"{p['Route']} {p['Cooling']}",
                                         Margin=p["Breach"] - econ.beta, True_breach=p["Breach"], True_ES=p["ES"]))
                    marg = ((p["Pass_service"] and p["Pass_breach"] and econ.gamma_h < p["ES"] <= 1.15 * econ.gamma_h)
                            or (p["Pass_service"] and p["Pass_es"] and econ.beta < p["Breach"] <= econ.beta + 0.015))
                    if best is not None and marg and p["Cost"] < best["Cost"] - 50:
                        rows.append(dict(lab, Class="W", Policy=f"{p['Route']} {p['Cooling']}",
                                         Margin=best["Cost"] - p["Cost"], True_ES=p["ES"], True_breach=p["Breach"],
                                         Passing=f"{best['Route']} {best['Cooling']}", Passing_ES=best["ES"]))
    return pd.DataFrame(rows)


def cell_spec(row) -> dict:
    return spec_of(corridor=row.Corridor, roll_mode="calibrated_total", ratio=float(row.r),
                   remaining=(24.0 * BASE["shelf_life_days"] - float(row.Cap)) / 24.0,
                   origin_roll_p_normal=float(row.po) * BASE["roll_p_normal"],
                   origin_roll_p_congested=float(row.po) * BASE["roll_p_congested"],
                   deadline_rule="contract" if row.Deadline == "buyer" else "route_own",
                   hub_freight_delta_usd=float(row.Freight_delta), gamma_h=float(row.Gamma), **wait_kw(str(row.h)))


def job(spec: dict) -> dict:
    ci, product, econ, _ = build(spec)
    res = shortlist_screen(ci, product, econ, spec["margin"], spec["gate_seed"], spec["n_boot"])
    r = res.record
    return dict(cell=spec["cell"], cell_class=spec["cell_class"], replicate=spec["replicate"], Verdict=res.verdict,
                Stage=res.stage, Policy=r.get("Policy"), Route=r.get("Route"), Cooling=r.get("Cooling"),
                Allowance_h=r.get("Allowance_h"), truth_service=r.get("truth_service"),
                truth_breach=r.get("truth_breach"), truth_es=r.get("truth_es"), truth_pass=bool(r.get("truth_pass")))


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    r3 = pd.read_csv(R3_ROWS)
    pd.DataFrame([dict(cell_class=k, **tabulate(g)) for k, g in r3.groupby("cell_class")]
                 + [dict(cell_class="all", **tabulate(r3))]).to_csv(OUT / "r3_recomputed.csv", index=False)
    cand_path = OUT / "candidates.csv"
    cand = pd.read_csv(cand_path) if cand_path.exists() else scan()
    cand.to_csv(cand_path, index=False)
    picks = []
    for cls, k in (("T", 1), ("S", 1), ("B", 1), ("W", 2)):
        d = cand[cand.Class == cls].sort_values("Margin", ascending=cls != "T" and cls != "W")
        if cls == "W":
            d = d.drop_duplicates(subset=["Corridor"])
        picks.append(d.head(k))
    cells = pd.concat(picks).reset_index(drop=True)
    cells.to_csv(OUT / "cells.csv", index=False)
    print(cand.Class.value_counts().to_dict())
    print(cells.to_string())
    specs = [dict(cell_spec(row), cell=f"{row.Class}_{i}_{row.Corridor}", cell_class=row.Class, replicate=rep)
             for i, row in cells.iterrows() for rep in range(1, args.reps + 1)]
    write_run_config(OUT, specs, DECLARED, labels=LABELS, script=Path(__file__).name, reps=args.reps,
                     cells=cells.to_dict(orient="records"))
    df = run_jobs(job, specs, lambda s: f"{s['cell']}_r{s['replicate']}", OUT / "jobs", args.workers,
                  declared=DECLARED, labels=LABELS)
    df.to_csv(OUT / "rows.csv", index=False)
    per = pd.DataFrame([dict(cell=k, **tabulate(g)) for k, g in df.groupby("cell")]
                       + [dict(cell="all_new", **tabulate(df))])
    per.to_csv(OUT / "per_cell.csv", index=False)
    pd.set_option("display.width", 260)
    print(per.to_string(index=False))
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
