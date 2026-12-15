#!/usr/bin/env python3
"""R4 summaries (items 1, 2, 3, 6 and the S5 relabelling) and the paper figures (item 7).

Reads results/v2/r4_map, r4_thresholds, r4_gate_power, r4_dwell and r3_map. Writes
results/v2/r4_summary/*.csv and results/v2/r4_figures/*.{pdf,eps} (Okabe-Ito / cividis, no titles).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = PROJECT_ROOT / "results" / "v2"
OUT = R / "r4_summary"
FIG = R / "r4_figures"
FACTORS = ["Mode", "h", "po", "r", "Cap", "Deadline", "Freight_delta", "Corridor"]
OK = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "ps.fonttype": 42, "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def eta2_main(df, y, factors):
    v = df[y].astype(float)
    sst = float(((v - v.mean()) ** 2).sum())
    return {f: (float((df.groupby(f)[y].agg(["mean", "size"]).pipe(
        lambda g: (g["size"] * (g["mean"] - v.mean()) ** 2).sum()))) / sst if sst > 0 else np.nan) for f in factors}


def type2_partial_r2(df, y, factors):
    """Type-II partial R^2 of each factor in an additive dummy-coded linear model (valid when unbalanced)."""
    factors = [f for f in factors if df[f].nunique() > 1]
    yv = df[y].astype(float).to_numpy()

    def sse(fs):
        X = np.ones((len(df), 1))
        if fs:
            X = np.hstack([X, pd.get_dummies(df[fs].astype(str), drop_first=True).to_numpy(float)])
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        return float(((yv - X @ beta) ** 2).sum())
    full = sse(factors)
    return {f: (sse([g for g in factors if g != f]) - full) / sse([g for g in factors if g != f]) for f in factors}


LEVEL_SETS = {
    "full grid": {},
    "sourced range (r 0.60-0.86, cap 336-432)": dict(r=[0.60, 0.73, 0.86], Cap=[336.0, 384.0, 432.0]),
    "wide extremes (r 0.60/1.00, cap 240/528, h 24/168, po 0/1)": dict(r=[0.60, 1.00], Cap=[240.0, 528.0],
                                                                       h=["24", "168"], po=[0.0, 1.0]),
    "central (h 48-120, po 0.25-0.5, r 0.73-0.86, cap 336-432)": dict(h=["48", "72", "120"], po=[0.25, 0.5],
                                                                      r=[0.73, 0.86], Cap=[336.0, 384.0, 432.0]),
    "per-leg waits only, sourced r": dict(h=["leg_same", "leg_all"], r=[0.60, 0.73, 0.86]),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c4 = pd.read_csv(R / "r4_map" / "cells.csv.gz")
    c4["h"] = c4.h.astype(str)
    base = c4[c4.Buffer == "B60"]
    pd.set_option("display.width", 250)

    # ---------- item 6: r3 -> r4 changes on identical cells
    c3 = pd.read_csv(R / "r3_map" / "cells.csv")
    c3["h"] = c3.h.astype(str)
    key = ["Mode", "h", "po", "Corridor", "r", "Cap", "Deadline", "Freight_delta"]
    m = base.merge(c3[key + ["Feasible", "Best_Kind", "Best_Cooling", "Best_Allow_h"]], on=key, suffixes=("", "_r3"))
    ch = dict(Cells=len(m), Feasibility_flips=int((m.Feasible != m.Feasible_r3).sum()),
              Route_changes=int((m.Best_Kind != m.Best_Kind_r3).sum()),
              Setpoint_changes=int((m.Best_Cooling != m.Best_Cooling_r3).sum()))
    ch.update({f"Flips_{k}": int(v) for k, v in m[m.Feasible != m.Feasible_r3].groupby("Corridor").size().items()})
    ch.update({f"Flips_h_{k}": int(v) for k, v in m[m.Feasible != m.Feasible_r3].groupby("h").size().items()})
    pd.DataFrame([ch]).to_csv(OUT / "item6_r3_vs_r4.csv", index=False)
    print("== item 6 changes r3 -> r4\n", ch)
    print("   miss chosen r4:", int((base.Best_Cooling == "miss").sum()), " miss beats constant:",
          int(base.Miss_beats_constant.sum()), " knife-edge share:", round(base.Knife_edge.mean(), 4))

    # ---------- item 1: transshipment statements by hub buffer
    cal = c4[c4.Mode == "calibrated_total"].copy()
    cal["Hub_below_dir"] = cal.Hub_MinBreach < cal.Dir_MinBreach
    t1 = cal.groupby(["Buffer", "Deadline", "Freight_delta"]).agg(
        Cells=("Feasible", "size"), Feasible=("Feasible", "sum"), Hub_acceptable=("Hub_Acceptable", "sum"),
        Hub_least_cost=("Best_Kind", lambda s: int((s == "hub").sum())),
        Hub_breach_below_direct=("Hub_below_dir", "sum"),
        Hub_least_cost_knife=("Knife_edge", lambda s: int((s & (cal.loc[s.index, "Best_Kind"] == "hub")).sum())),
        Hub_cost_gap_lt50=("Route_cost_gap", lambda s: int((s.abs() < 50).sum()))).reset_index()
    t1.to_csv(OUT / "item1_transshipment_by_buffer.csv", index=False)
    print("== item 1\n", t1.to_string(index=False))

    # ---------- item 2: acceptance thresholds
    acc = pd.read_csv(R / "r4_map" / "acceptance.csv.gz")
    oat = acc[acc.Variant != "joint"]
    lvl = {"Gamma": "Gamma", "beta": "beta", "service": "service", "allow_cap_h": "Allow_cap_h", "Y_ref_h": "Y_ref"}
    rows = []
    for v, col in lvl.items():
        for val, g in oat[oat.Variant == v].groupby(col):
            inf = g[~g.Feasible]
            rows.append(dict(Threshold=v, Level=val, Feasible_share=g.Feasible.mean(),
                             Feasible_corridors_mean=g.groupby(["h", "po", "r", "Cap"]).Feasible.sum().mean(),
                             Direct_int=(g.Best_Cooling.eq("int") & g.Best_Kind.eq("direct")).mean(),
                             Direct_std=(g.Best_Cooling.eq("std") & g.Best_Kind.eq("direct")).mean(),
                             Hub=g.Best_Kind.eq("hub").mean(), Miss=g.Best_Cooling.eq("miss").mean(),
                             Binds_service=inf.Binds_service.mean() if len(inf) else np.nan,
                             Binds_es=inf.Binds_es.mean() if len(inf) else np.nan,
                             Binds_breach=inf.Binds_breach.mean() if len(inf) else np.nan,
                             Knife=g.Knife_edge.mean(), Allow_median=g.Best_Allow_h.median()))
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "item2_acceptance_oat.csv", index=False)
    print("== item 2 OAT\n", t2.round(3).to_string(index=False))
    jt = acc[acc.Variant == "joint"]
    jt.groupby(["Gamma", "beta", "service", "Allow_cap_h"]).Feasible.mean().reset_index().to_csv(
        OUT / "item2_acceptance_joint.csv", index=False)
    jfac = ["Gamma", "beta", "service", "Allow_cap_h", "r", "Cap", "h", "po", "Corridor"]
    je = eta2_main(jt.assign(F=jt.Feasible.astype(int)), "F", jfac)
    pd.DataFrame([je]).to_csv(OUT / "item2_joint_eta2.csv", index=False)
    print("== item 2 joint main-effect eta2 (feasible):", {k: round(v, 3) for k, v in je.items()})

    # ---------- item 3: grid dependence
    b = base.assign(F=base.Feasible.astype(int))
    rows = []
    for name, sel in LEVEL_SETS.items():
        d = b
        for col, vals in sel.items():
            d = d[d[col].isin(vals)]
        e = eta2_main(d, "F", FACTORS)
        f = d[d.Feasible].assign(I=lambda x: (x.Best_Cooling == "int").astype(int))
        t2r = type2_partial_r2(f, "I", FACTORS) if len(f) > 50 and f.I.nunique() > 1 else {}
        for fac in FACTORS:
            rows.append(dict(Level_set=name, Factor=fac, Cells=len(d), Feasible_share=d.F.mean(),
                             Eta2_feasible=e.get(fac, np.nan), TypeII_partialR2_int_chosen=t2r.get(fac, np.nan)))
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "item3_grid_dependence.csv", index=False)
    print("== item 3\n", t3.pivot(index="Factor", columns="Level_set", values="Eta2_feasible").round(3).to_string())
    print(t3.pivot(index="Factor", columns="Level_set", values="TypeII_partialR2_int_chosen").round(3).to_string())

    # ---------- S5 relabelled
    s5 = pd.DataFrame([
        dict(Statement="allowance never changes damage, breach or ES", Kind="structural (model identity)"),
        dict(Statement="at r = 1 the 6 C and 10 C setpoints give identical damage", Kind="structural"),
        dict(Statement="deadline rule does not affect direct routes", Kind="structural (buyer D = direct plan + slack)"),
        dict(Statement="rollover mode does not affect direct routes", Kind="structural"),
        dict(Statement="hub freight never changes feasibility", Kind="structural (cost only)"),
        dict(Statement="feasibility monotone in origin roll, wait, r (down) and cap (up)",
             Kind="structural (each acts monotonically on damage or elapsed time; 0 violations on the grid)"),
        dict(Statement="miss-only trigger never least-cost", Kind=f"result ({int((base.Best_Cooling == 'miss').sum())} cells)"),
        dict(Statement="transshipment never least-cost under the buyer-fixed deadline",
             Kind=f"result ({int(((cal.Best_Kind == 'hub') & (cal.Deadline == 'buyer')).sum())} cells, all buffers)"),
    ])
    s5.to_csv(OUT / "S5_relabelled.csv", index=False)

    # ---------- figures
    import run_v2_r3_figures as f3
    f3.FIG = FIG
    f3.f1_two_clocks()
    for src_name, dst in (("R3F1_two_clocks", "R4F1_two_clocks"),):
        for ext in ("pdf", "eps"):
            (FIG / f"{src_name}.{ext}").replace(FIG / f"{dst}.{ext}")
    if not (R / "r4_thresholds" / "T_rstd.csv").exists():
        print("thresholds not finished: threshold figures skipped")
        tw = None
    else:
        tw = pd.read_csv(R / "r4_thresholds" / "T_wait.csv")
    threshold_figures(tw, R) if tw is not None else None
    route_power_importance(cal, t3)
    print("figures in", FIG)


def threshold_figures(tw, R):
    fig, axs = plt.subplots(5, 3, figsize=(7.0, 9.0), sharex=True, sharey=True)
    for i, c in enumerate(sorted(tw.Corridor.unique())):
        for j, po in enumerate([0.25, 0.5, 1.0]):
            ax = axs[i, j]
            for k, rr in enumerate([0.60, 0.73, 0.86]):
                g = tw[(tw.Corridor == c) & np.isclose(tw.po, po) & np.isclose(tw.r, rr)].sort_values("Cap")
                y = g.Estimate.replace(-np.inf, np.nan).clip(upper=336)
                ax.plot(g.Cap_days, y, marker="o", ms=3, color=OK[k], label=f"r = {rr:.2f}")
                kn = g[g.Knife_edge]
                ax.plot(kn.Cap_days, kn.Estimate.clip(upper=336), "x", color="black", ms=5)
            ax.set_ylim(0, 345)
            if i == 0:
                ax.text(0.02, 1.02, f"origin roll {po:g} x hub share", transform=ax.transAxes, fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{c}\nlargest wait (h)")
            if i == 4:
                ax.set_xlabel("transit shelf-life budget (days at 10 C)")
    axs[0, 0].legend(fontsize=6, frameon=False)
    save(fig, "R4F2_wait_thresholds")
    tr = pd.read_csv(R / "r4_thresholds" / "T_rstd.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for j, po in enumerate([0.0, 0.5]):
        for k, c in enumerate(sorted(tr.Corridor.unique())):
            g = tr[(tr.Corridor == c) & np.isclose(tr.po, po)].sort_values("Cap")
            axs[j].plot(g.Cap / 24, g[["R_std_seed0", "R_std_seed1"]].mean(axis=1), marker="o", ms=3, color=OK[k], label=c)
        axs[j].set_xlabel("transit shelf-life budget (days at 10 C)")
        axs[j].text(0.02, 1.02, f"origin roll {po:g} x hub share; per-leg waits", transform=axs[j].transAxes, fontsize=7)
    axs[0].set_ylabel("smallest r at which 10 C is chosen")
    axs[0].legend(fontsize=6, frameon=False)
    save(fig, "R4F3_setpoint")


def route_power_importance(cal, t3):
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    hs = ["24", "48", "72", "120", "168", "leg_same", "leg_all"]
    vmax = 1
    mats = {}
    for i, rule in enumerate(["buyer", "route_own"]):
        for j, buf in enumerate(["B60", "B96", "Bhub"]):
            g = cal[(cal.Deadline == rule) & (cal.Buffer == buf) & (cal.Freight_delta == -300.0)]
            M = g.assign(hub=g.Best_Kind == "hub").pivot_table(index="h", columns="po", values="hub", aggfunc="sum") \
                .reindex(index=hs, columns=[0.0, 0.25, 0.5, 1.0]).fillna(0).to_numpy(float)
            mats[(i, j)] = M
            vmax = max(vmax, M.max())
    for (i, j), M in mats.items():
        ax = axs[i, j]
        im = ax.imshow(M, origin="lower", cmap="cividis", vmin=0, vmax=vmax, aspect="auto")
        for (a, bb), v in np.ndenumerate(M):
            ax.text(bb, a, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v < 0.55 * vmax else "black")
        ax.set_xticks(range(4), ["0", "0.25", "0.5", "1"])
        ax.set_yticks(range(7), ["24", "48", "72", "120", "168", "leg\nsame", "leg\nall"])
        if i == 1:
            ax.set_xlabel(f"origin roll (x hub)\nbuffer {['60 h', '96 h', 'HKG 101 / KHH 145 h'][j]}")
        if j == 0:
            ax.set_ylabel(f"{'buyer-fixed' if i == 0 else 'route-own'} deadline\nwait (h)")
    fig.colorbar(im, ax=axs, shrink=0.6, label="cells with transshipment least-cost\n(hub USD 300 cheaper)")
    save(fig, "R4F4_route")
    pw = pd.read_csv(R / "r4_gate_power" / "power.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for j, (req, lab, limit) in enumerate((("es", "true ES / Gamma", 1.0), ("breach", "true breach / beta", 1.0),
                                           ("service", "true service", 0.95))):
        for k, n in enumerate([250, 1000, 4000]):
            g = pw[(pw.Requirement == req) & (pw.n == n)].sort_values("Target_multiple")
            x = g.Target_multiple if req != "service" else g.True_value
            axs[j].errorbar(x, g.P_pass, yerr=[g.P_pass - g.CI_lo, g.CI_hi - g.P_pass], color=OK[k], marker="o", ms=3,
                            capsize=2, label=f"n = {n}")
        axs[j].axvline(limit, color="black", ls=":", lw=1)
        axs[j].set_xlabel(lab)
    axs[0].set_ylabel("probability the gate passes")
    axs[0].legend(fontsize=6, frameon=False)
    save(fig, "R4F5_gate_power")
    t3p = t3.pivot(index="Factor", columns="Level_set", values="Eta2_feasible").fillna(0)
    t3p = t3p.loc[t3p.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    w = 0.8 / t3p.shape[1]
    for k, col in enumerate(t3p.columns):
        ax.barh(np.arange(len(t3p)) + (k - t3p.shape[1] / 2) * w, t3p[col], height=w, color=OK[k], label=col)
    ax.set_yticks(range(len(t3p)), t3p.index)
    ax.set_xlabel("main-effect share of the variance of feasibility (eta squared)")
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    save(fig, "R4F6_importance_grid_dependence")


if __name__ == "__main__":
    main()
