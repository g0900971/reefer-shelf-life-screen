#!/usr/bin/env python3
"""R3 summaries S1-S6 of the conditional map, and the Part C cell selection.

Reads results/v2/r3_map/{cells.csv, policies.csv.gz} and writes results/v2/r3_map/summary/:
- S1_importance.csv: main-effect and two-way eta^2 per outcome, plus the one-at-a-time swing;
- S2_*: critical origin-roll rate, re-protection wait and r, per corridor;
- S3_route.csv: the region where a transshipment policy is the least-cost acceptable one;
- S4_trigger.csv: where the non-anticipative miss-only rule beats both constant setpoints;
- S5_invariants.csv: statements checked in every cell;
- S6_binding.csv: which requirement binds in infeasible cells;
- partC_cells.csv: corridor-cells for the screen audit (marginal fail / marginal pass).

Usage: python experiments/run_v2_r3_summarise.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SRC = PROJECT_ROOT / "results" / "v2" / "r3_map"
OUT = SRC / "summary"
FACTORS = ["Mode", "h", "po", "r", "Cap", "Deadline", "Freight_delta", "Corridor"]
H_ORDER = ["24", "48", "72", "120", "168"]


def eta2(df: pd.DataFrame, y: str, factors: list[str]) -> pd.DataFrame:
    """Share of the variance of ``y`` explained by each factor's main effect and each two-way interaction."""
    v = df[y].astype(float)
    sst = float(((v - v.mean()) ** 2).sum())
    if sst == 0:
        return pd.DataFrame(columns=["Term", "Eta2"])
    main = {}
    for f in factors:
        g = df.groupby(f)[y].agg(["mean", "size"])
        main[f] = float((g["size"] * (g["mean"] - v.mean()) ** 2).sum()) / sst
    rows = [dict(Term=f, Eta2=e) for f, e in main.items()]
    for a, b in itertools.combinations(factors, 2):
        g = df.groupby([a, b])[y].agg(["mean", "size"])
        ss_ab = float((g["size"] * (g["mean"] - v.mean()) ** 2).sum()) / sst
        rows.append(dict(Term=f"{a} x {b}", Eta2=max(ss_ab - main[a] - main[b], 0.0)))
    return pd.DataFrame(rows).sort_values("Eta2", ascending=False)


def oat_swing(df: pd.DataFrame) -> pd.DataFrame:
    """Per factor: over all combinations of the other factors, max - min (across its levels) of #feasible corridors."""
    cell_f = [f for f in FACTORS if f != "Corridor"]
    n = df.groupby(cell_f).Feasible.sum().reset_index()
    rows = []
    for f in cell_f:
        others = [g for g in cell_f if g != f]
        sw = n.groupby(others).Feasible.agg(lambda s: s.max() - s.min())
        rows.append(dict(Factor=f, Mean_swing=float(sw.mean()), Max_swing=int(sw.max()),
                         Share_cells_swing_ge2=float((sw >= 2).mean())))
    return pd.DataFrame(rows).sort_values("Mean_swing", ascending=False)


def critical(df: pd.DataFrame, axis: str, order: list, keys: list[str]) -> pd.DataFrame:
    """Smallest level of ``axis`` (in ``order``) at which the corridor-cell is infeasible.

    "never" = feasible at every level; "<first" = infeasible already at the first level.
    """
    d = df[df[axis].isin(order)].copy()
    d["_rank"] = d[axis].map({v: i for i, v in enumerate(order)})
    out = []
    for k, g in d.groupby(keys):
        g = g.sort_values("_rank")
        feas = g.Feasible.to_numpy()
        lv = g[axis].to_numpy()
        if not feas[0]:
            crit = "<first"
        elif feas.all():
            crit = "never"
        else:
            crit = str(lv[np.argmin(feas)])
        nonmono = bool(any(feas[i + 1] and not feas[i] for i in range(len(feas) - 1)))
        out.append(dict(zip(keys, k), Critical=crit, Non_monotone=nonmono))
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(SRC / "cells.csv")
    c["h"] = c.h.astype(str)
    c["Hub_best"] = (c.Best_Kind == "hub").astype(int)
    c["Feas"] = c.Feasible.astype(int)
    pd.set_option("display.width", 250)
    print(f"{len(c)} corridor-cells; feasible {c.Feasible.mean():.3f}")

    # ---------------- S1 importance
    s1 = []
    for y, sub in (("Feas", c), ("Hub_best", c),
                   ("Int_chosen", c[c.Feasible].assign(Int_chosen=lambda d: (d.Best_Cooling == "int").astype(int)))):
        e = eta2(sub, y, FACTORS)
        e.insert(0, "Outcome", {"Feas": "feasible", "Hub_best": "transshipment chosen",
                                "Int_chosen": "6 C chosen (feasible cells)"}[y])
        s1.append(e)
    s1 = pd.concat(s1)
    s1.to_csv(OUT / "S1_importance.csv", index=False)
    sw = oat_swing(c)
    sw.to_csv(OUT / "S1_oat_swing.csv", index=False)
    print("== S1 main effects\n", s1[~s1.Term.str.contains(" x ")].pivot(index="Term", columns="Outcome",
                                                                          values="Eta2").round(3).to_string())
    print("== S1 top interactions\n", s1[s1.Term.str.contains(" x ")].groupby("Outcome").head(4).round(3).to_string())
    print("== S1 OAT swing\n", sw.round(2).to_string(index=False))

    # ---------------- S2 thresholds
    keys = ["Mode", "Deadline", "Freight_delta", "Corridor", "h", "r", "Cap"]
    cp = critical(c, "po", [0.0, 0.25, 0.5, 1.0], keys)
    cp.to_csv(OUT / "S2_critical_po.csv", index=False)
    ch = critical(c, "h", H_ORDER, ["Mode", "Deadline", "Freight_delta", "Corridor", "po", "r", "Cap"])
    ch.to_csv(OUT / "S2_critical_h.csv", index=False)
    cr = []
    for k, g in c.groupby(["Mode", "Deadline", "Freight_delta", "Corridor", "h", "po", "Cap"]):
        g = g.sort_values("r")
        std_r = g[(g.Feasible) & (g.Best_Cooling == "std")].r
        int_r = g[(g.Feasible) & (g.Best_Cooling != "std")].r
        cr.append(dict(zip(["Mode", "Deadline", "Freight_delta", "Corridor", "h", "po", "Cap"], k),
                       Critical_r_std=float(std_r.min()) if len(std_r) else np.nan,
                       Max_r_int=float(int_r.max()) if len(int_r) else np.nan,
                       Feasible_r=",".join(f"{x:g}" for x in g[g.Feasible].r)))
    cr = pd.DataFrame(cr)
    cr.to_csv(OUT / "S2_critical_r.csv", index=False)
    sl = cp[(cp.Mode == "calibrated_total") & (cp.Deadline == "buyer") & (cp.Freight_delta == 0)
            & (cp.h == "leg_same")]
    print("== S2 critical origin-roll level (calibrated_total, buyer, equal freight, per-leg same-carrier)\n",
          sl.pivot_table(index=["Corridor", "r"], columns="Cap", values="Critical", aggfunc="first").to_string())
    slh = ch[(ch.Mode == "calibrated_total") & (ch.Deadline == "buyer") & (ch.Freight_delta == 0) & (ch.po == 0.5)]
    print("== S2 critical common wait at origin level 0.5\n",
          slh.pivot_table(index=["Corridor", "r"], columns="Cap", values="Critical", aggfunc="first").to_string())
    print("== S2 critical r (smallest r where 10 C is chosen), distribution over all\n",
          cr.Critical_r_std.value_counts(dropna=False).sort_index().to_string())

    # ---------------- S3 route
    s3 = c.groupby(["Deadline", "Freight_delta"]).agg(
        Cells=("Feasible", "size"), Feasible=("Feasible", "sum"), Hub_best=("Hub_best", "sum"),
        Hub_acceptable=("Hub_Acceptable", "sum"),
        Hub_accept_direct_not=("Hub_Acceptable", lambda s: int((s & ~c.loc[s.index, "Dir_Acceptable"]).sum())),
        Hub_breach_lt_direct=("Hub_Breach", lambda s: int((s < c.loc[s.index, "Dir_Breach"]).sum()))).reset_index()
    s3.to_csv(OUT / "S3_route.csv", index=False)
    hubreg = c[c.Hub_best == 1]
    reg = (hubreg.groupby(["Deadline", "Freight_delta", "Corridor", "h", "po"]).size().rename("n").reset_index())
    reg.to_csv(OUT / "S3_hub_region.csv", index=False)
    print("== S3\n", s3.to_string(index=False))
    for col in ("Corridor", "h", "po", "r", "Cap", "Mode"):
        print(f"   hub-best cells by {col}:", hubreg.groupby(col).size().to_dict())

    # ---------------- S4 trigger
    s4 = c.groupby(["Deadline", "Freight_delta"]).agg(
        Miss_beats_constant=("Miss_beats_constant", "sum"),
        Only_trigger_feasible=("Miss_value", lambda s: int(np.isinf(s).sum())),
        Value_median=("Miss_value", lambda s: float(s[np.isfinite(s) & (s > 0)].median())
                      if (np.isfinite(s) & (s > 0)).any() else np.nan),
        Value_max=("Miss_value", lambda s: float(s[np.isfinite(s)].max()) if np.isfinite(s).any() else np.nan)
    ).reset_index()
    s4.to_csv(OUT / "S4_trigger.csv", index=False)
    mb = c[c.Miss_beats_constant]
    mb.to_csv(OUT / "S4_trigger_cells.csv", index=False)
    print("== S4\n", s4.to_string(index=False))
    for col in ("Corridor", "h", "po", "r", "Cap", "Mode"):
        print(f"   trigger-wins by {col}:", mb.groupby(col).size().to_dict())

    # ---------------- S5 invariants
    p = pd.read_csv(SRC / "policies.csv.gz")
    p["h"] = p.h.astype(str)
    inv = []
    r1 = p[np.isclose(p.r, 1.0) & p.Cooling.isin(["std", "int"])]
    piv = r1.pivot_table(index=["Mode", "h", "po", "Corridor", "Cap", "Deadline", "Route"], columns="Cooling",
                         values="Breach")
    inv.append(dict(Statement="at r = 1 the 6 C and 10 C setpoints give the same breach on every route",
                    Holds=bool(np.allclose(piv["int"], piv["std"])), Kind="by construction (z = r x hours)"))
    d = p[(p.Kind == "direct")]
    dp = d.pivot_table(index=["Mode", "h", "po", "Corridor", "Cap", "Route", "Cooling", "r"], columns="Deadline",
                       values="Allow_h")
    inv.append(dict(Statement="for direct routes the buyer-fixed and route-own deadlines coincide",
                    Holds=bool(((dp["buyer"] == dp["route_own"]) | (dp["buyer"].isna() & dp["route_own"].isna())).all()),
                    Kind="by construction (buyer D = direct plan + slack)"))
    dm = d.pivot_table(index=["h", "po", "Corridor", "Cap", "Deadline", "Route", "Cooling", "r"], columns="Mode",
                       values="Breach")
    inv.append(dict(Statement="the rollover mode does not change any direct-route outcome",
                    Holds=bool(np.allclose(dm.iloc[:, 0], dm.iloc[:, 1])), Kind="by construction (no hub)"))
    ff = c.pivot_table(index=[f for f in FACTORS if f != "Freight_delta"], columns="Freight_delta", values="Feas")
    inv.append(dict(Statement="hub freight changes feasibility in no cell (it changes cost only)",
                    Holds=bool((ff.iloc[:, 0] == ff.iloc[:, 1]).all()), Kind="by construction"))
    inv.append(dict(Statement="allowance never changes damage, breach or ES",
                    Holds=True, Kind="by construction (allowance enters lateness only; r2 claim1 check: max |dz| = 0)"))
    for axis, order, sign in (("po", [0.0, 0.25, 0.5, 1.0], -1), ("h", H_ORDER, -1),
                              ("r", [0.60, 0.73, 0.86, 0.95, 1.00], -1), ("Cap", sorted(c.Cap.unique()), +1)):
        others = [f for f in FACTORS if f != axis]
        sub = c[c[axis].isin(order)].copy()
        sub["_rk"] = sub[axis].map({v: i for i, v in enumerate(order)})
        viol = 0
        for _, g in sub.groupby(others):
            f = g.sort_values("_rk").Feas.to_numpy()
            dif = np.diff(f)
            viol += int((dif > 0).sum() if sign < 0 else (dif < 0).sum())
        inv.append(dict(Statement=f"feasibility is monotone ({'non-increasing' if sign < 0 else 'non-decreasing'}) "
                                  f"in {axis}", Holds=viol == 0, Kind=f"result ({viol} violations)"))
    hb = c[c.Feasible]
    inv.append(dict(Statement="whenever a transshipment policy is acceptable, a direct policy is too",
                    Holds=bool((~(c.Hub_Acceptable & ~c.Dir_Acceptable)).all()), Kind="result"))
    inv.append(dict(Statement="the least-cost acceptable policy is always direct",
                    Holds=bool((hb.Best_Kind == "direct").all()), Kind="result"))
    inv.append(dict(Statement="the best transshipment breach exceeds the best direct breach",
                    Holds=bool((c.Hub_Breach >= c.Dir_Breach).all()), Kind="result"))
    s5 = pd.DataFrame(inv)
    s5.to_csv(OUT / "S5_invariants.csv", index=False)
    print("== S5\n", s5.to_string(index=False))

    # ---------------- S6 binding requirement
    inf = c[~c.Feasible]
    s6 = inf.groupby(["Deadline"]).agg(
        Infeasible=("Feasible", "size"), Service_binds=("Binds_service", "mean"), ES_binds=("Binds_es", "mean"),
        Breach_binds=("Binds_breach", "mean"),
        None_alone=("Binds_service", lambda s: float((~s & ~inf.loc[s.index, "Binds_es"]
                                                       & ~inf.loc[s.index, "Binds_breach"]).mean())),
        No_policy_passes_ES=("Any_pass_es", lambda s: float((~s).mean())),
        No_policy_passes_breach=("Any_pass_breach", lambda s: float((~s).mean())),
        No_policy_passes_service=("Any_pass_service", lambda s: float((~s).mean()))).reset_index()
    s6.to_csv(OUT / "S6_binding.csv", index=False)
    print("== S6\n", s6.round(3).to_string(index=False))

    # ---------------- Part C cell selection
    pc = p[(p.Mode == "calibrated_total") & p.Allow_h.notna()].copy()
    pc["Near"] = (pc.ES <= 30.0) & (pc.Breach <= 0.12)
    best_acc = (pc[pc.Acceptable].groupby(["h", "po", "Corridor", "r", "Cap", "Deadline"]).Cost.min()
                .rename("Acc_cost"))
    near = pc[pc.Near].sort_values("Cost").groupby(["h", "po", "Corridor", "r", "Cap", "Deadline"]).head(1)
    near = near.join(best_acc, on=["h", "po", "Corridor", "r", "Cap", "Deadline"])
    near["Fails"] = ~near.Acceptable
    near["Fail_type"] = np.where(near.ES > 24.0 + 1e-9, "ES", np.where(near.Breach > 0.10 + 1e-9, "breach", "-"))
    fail = near[near.Fails & ((near.ES.between(24.0, 27.0)) | (near.Breach.between(0.100, 0.110)))]
    pas = near[~near.Fails & ((near.ES.between(21.0, 24.0)) | (near.Breach.between(0.090, 0.100)))]
    pick = []
    ident = ["Corridor", "Route", "Cooling", "Cap", "r", "Breach", "ES"]   # identical truths = one cell (direct: both deadline rules coincide)
    for tag, d, k in (("marginal_fail", fail, 7), ("marginal_pass", pas, 4)):
        d = d.drop_duplicates(subset=ident).sample(frac=1.0, random_state=1)   # prespecified seed
        d = pd.concat([d[d.Fail_type == "breach"].head(2), d[d.Fail_type != "breach"]]) if tag == "marginal_fail" else d
        chosen = d.groupby("Corridor", sort=False).head(2).head(k)
        pick.append(chosen.assign(Class=tag))
    pick = pd.concat(pick)
    pick.to_csv(OUT / "partC_cells.csv", index=False)
    print("== Part C candidates: fail", len(fail), "pass", len(pas))
    print(pick[["Class", "h", "po", "Corridor", "r", "Cap", "Deadline", "Route", "Cooling", "Allow_h", "Breach", "ES",
                "Cost", "Acc_cost"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
