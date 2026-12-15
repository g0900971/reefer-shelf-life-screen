#!/usr/bin/env python3
"""R3 figures (PDF + EPS, colour-blind-safe: Okabe-Ito / cividis, no titles inside plots).

- R3F1_two_clocks: the two clocks under the current model on C5 (Hai Phong -> Tokyo):
  direct; direct with one origin roll; via Kaohsiung; via Kaohsiung with one exogenous missed
  sailing under the non-anticipative miss-only rule. The buyer-fixed and route-own deadlines are marked.
- R3F2_feasibility: number of feasible corridors over origin-roll level x re-protection wait,
  panels by cap and r.
- R3F3_route: cells where a transshipment policy is least-cost acceptable, by deadline rule and
  freight, over origin-roll level x wait.
- R3F4_setpoint: share of feasible corridor-cells choosing 6 C over r x cap.
- R3F5_importance: main-effect eta^2 of each factor for feasibility, route choice and setpoint.

Usage: python experiments/run_v2_r3_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.v2.instance import contract_deadline, corridor_by_id  # noqa: E402
from src.v2.network import candidate_routes  # noqa: E402
from src.v2.routes import build_route_model  # noqa: E402
from src.v2.setups import BASE, make_params, make_product  # noqa: E402

MAP = PROJECT_ROOT / "results" / "v2" / "r3_map"
FIG = PROJECT_ROOT / "results" / "v2" / "r3_figures"
OK = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7")
H_ORDER = ["24", "48", "72", "120", "168", "leg_same", "leg_all"]
H_LAB = ["24", "48", "72", "120", "168", "leg\nsame", "leg\nall"]
PO = [0.0, 0.25, 0.5, 1.0]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "ps.fonttype": 42, "pdf.fonttype": 42})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def f1_two_clocks() -> None:
    params, product = make_params(BASE), make_product(BASE)
    routes = {r.route_id: build_route_model(r, params) for r in candidate_routes(corridor_by_id("C5"))}
    d, h = routes["C5-direct"], routes["C5-via-KHH"]
    D_buyer = contract_deadline(corridor_by_id("C5"), params, BASE["deadline_slack_h"])
    D_own = h.nominal_total() + BASE["deadline_slack_h"]
    h_o, h_h = d.origin_headway, h.headway
    exo_reveal = h.h0[h.hub_stage]                       # roll revealed at the planned onward departure
    voyages = [("Direct", d.h0, None, OK["blue"]),
               (f"Direct, one origin roll (+{h_o:.0f} h)", d.h0 + np.array([h_o, 0, 0]), None, OK["sky"]),
               ("Via Kaohsiung", h.h0, None, OK["orange"]),
               (f"Via Kaohsiung, one missed sailing (+{h_h:.0f} h)", h.h0 + np.array([0, 0, h_h, 0, 0]),
                exo_reveal, OK["vermillion"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for i, (lab, hh, _, col) in enumerate(voyages):
        a.barh(i, hh.sum(), color=col)
    a.axvline(D_buyer, color=OK["black"], ls="--", lw=1)
    a.axvline(D_own, color=OK["black"], ls=":", lw=1)
    a.text(D_buyer, -0.75, "buyer-fixed D ", fontsize=7, ha="right")
    a.text(D_own, len(voyages) - 0.35, " route-own D\n (via KHH)", fontsize=7)
    a.set_yticks(range(len(voyages)), [v[0] for v in voyages], fontsize=7)
    a.set_xlabel("planned hours, gate-in to gate-out")
    for k, (lab, hh, reveal, col) in enumerate(voyages):
        t = np.concatenate([[0], np.cumsum(hh)])
        b.plot(t, t, color=col, lw=1.3, zorder=2)                   # 10 C throughout: damage = hours
        b.plot(t[-1], t[-1], "o", color=col, ms=5, zorder=4)        # arrival
        if reveal is not None:   # miss-only rule: 6 C from the reveal time on
            t_rev = t[2] + reveal
            zz = t_rev + product.ratio * (t[-1] - t_rev)
            b.plot([t_rev, t[-1]], [t_rev, zz], color=col, lw=1.1, ls=":", zorder=3)
            b.plot(t[-1], zz, "s", color=col, ms=4, zorder=4)
            b.plot(t_rev, t_rev, "v", color=OK["black"], ms=5, zorder=5)
    t = np.concatenate([[0], np.cumsum(voyages[1][1])])
    b.plot(t, product.ratio * t, color=voyages[1][3], lw=1.1, ls="--", zorder=3)   # direct with roll at 6 C
    b.plot(t[-1], product.ratio * t[-1], "s", color=voyages[1][3], ms=4, zorder=4)
    b.axhline(product.cap_h, color=OK["black"], lw=1)
    b.text(5, product.cap_h + 8, f"quality cap {product.cap_h:.0f} SEH", fontsize=7)
    handles = [Line2D([], [], color=v[3], lw=1.5, marker="o", ms=4, label=v[0] + ", 10 C") for v in voyages]
    handles += [Line2D([], [], color=voyages[1][3], ls="--", marker="s", ms=3, label="direct with origin roll, 6 C"),
                Line2D([], [], color=voyages[3][3], ls=":", marker="s", ms=3,
                       label="miss-only rule: 6 C from the reveal (triangle) on")]
    b.legend(handles=handles, fontsize=5.8, frameon=False, loc="lower right")
    b.set_xlabel("hours since gate-in")
    b.set_ylabel("cumulative damage (standard-equivalent h)")
    save(fig, "R3F1_two_clocks")


def heat(ax, M: np.ndarray, vmax: float, fmt: str = "{:.0f}") -> object:
    im = ax.imshow(M, origin="lower", cmap="cividis", vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6,
                color="white" if v < 0.55 * vmax else "black")
    return im


def f2_feasibility(c: pd.DataFrame) -> None:
    base = c[(c.Mode == "calibrated_total") & (c.Deadline == "buyer") & (c.Freight_delta == 0)]
    caps, ratios = [288.0, 384.0, 480.0], [0.60, 0.73, 0.86]
    fig, axs = plt.subplots(len(ratios), len(caps), figsize=(7.2, 6.4), sharex=True, sharey=True)
    for i, r in enumerate(ratios):
        for j, cap in enumerate(caps):
            g = base[np.isclose(base.r, r) & (base.Cap == cap)]
            M = g.pivot_table(index="h", columns="po", values="Feasible", aggfunc="sum").reindex(index=H_ORDER,
                                                                                                columns=PO)
            im = heat(axs[i, j], M.to_numpy(float), 5)
            axs[i, j].set_xticks(range(4), ["0", "0.25", "0.5", "1"])
            axs[i, j].set_yticks(range(7), H_LAB)
            if i == len(ratios) - 1:
                axs[i, j].set_xlabel(f"origin roll (x hub)\ncap {cap:.0f} SEH")
            if j == 0:
                axs[i, j].set_ylabel(f"r = {r:.2f}\nre-protection wait (h)")
    fig.colorbar(im, ax=axs, shrink=0.6, label="feasible corridors (of 5)")
    save(fig, "R3F2_feasibility")


def f3_route(c: pd.DataFrame) -> None:
    sub = c[c.Mode == "calibrated_total"]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex=True, sharey=True)
    vmax = max(1, int(sub.groupby(["Deadline", "Freight_delta", "h", "po"]).apply(
        lambda g: (g.Best_Kind == "hub").sum()).max()))
    for i, rule in enumerate(["buyer", "route_own"]):
        for j, fd in enumerate([0.0, -300.0]):
            g = sub[(sub.Deadline == rule) & (sub.Freight_delta == fd)]
            M = g.assign(hub=(g.Best_Kind == "hub")).pivot_table(index="h", columns="po", values="hub",
                                                                 aggfunc="sum").reindex(index=H_ORDER, columns=PO)
            im = heat(axs[i, j], M.to_numpy(float), vmax)
            axs[i, j].set_xticks(range(4), ["0", "0.25", "0.5", "1"])
            axs[i, j].set_yticks(range(7), H_LAB)
            if i == 1:
                axs[i, j].set_xlabel(f"origin roll level\n{'equal freight' if fd == 0 else 'hub USD 300 cheaper'}")
            if j == 0:
                axs[i, j].set_ylabel(f"{'buyer-fixed' if rule == 'buyer' else 'route-own'} deadline\nwait (h)")
    fig.colorbar(im, ax=axs, shrink=0.6, label="corridor-cells where transshipment is least-cost acceptable\n"
                                               "(summed over 5 corridors x 5 r x 7 caps)")
    save(fig, "R3F3_route")


def f4_setpoint(c: pd.DataFrame) -> None:
    f = c[c.Feasible & (c.Mode == "calibrated_total")]
    share = f.assign(int6=(f.Best_Cooling != "std")).pivot_table(index="r", columns="Cap", values="int6",
                                                                 aggfunc="mean")
    feas = c[c.Mode == "calibrated_total"].pivot_table(index="r", columns="Cap", values="Feasible", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    M = share.reindex(index=sorted(c.r.unique()), columns=sorted(c.Cap.unique())).to_numpy(float)
    im = ax.imshow(np.nan_to_num(M, nan=-1), origin="lower", cmap="cividis", vmin=0, vmax=1, aspect="auto")
    F = feas.reindex(index=sorted(c.r.unique()), columns=sorted(c.Cap.unique())).to_numpy(float)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, "-" if np.isnan(v) else f"{v:.2f}\n({F[i, j]:.2f})", ha="center", va="center", fontsize=5.5,
                color="white" if (np.isnan(v) or v < 0.55) else "black")
    ax.set_xticks(range(M.shape[1]), [f"{x:.0f}" for x in sorted(c.Cap.unique())])
    ax.set_yticks(range(M.shape[0]), [f"{x:.2f}" for x in sorted(c.r.unique())])
    ax.set_xlabel("quality cap (standard-equivalent h)")
    ax.set_ylabel("decay ratio r (6 C / 10 C)")
    fig.colorbar(im, ax=ax, label="share of feasible cells choosing 6 C\n(in brackets: share feasible)")
    save(fig, "R3F4_setpoint")


def f5_importance() -> None:
    s1 = pd.read_csv(MAP / "summary" / "S1_importance.csv")
    m = s1[~s1.Term.str.contains(" x ")].pivot(index="Term", columns="Outcome", values="Eta2").fillna(0)
    m = m.loc[m.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    y = np.arange(len(m))
    cols = [OK["blue"], OK["orange"], OK["green"]]
    for k, (name, col) in enumerate(zip(m.columns, cols)):
        ax.barh(y + (k - 1) * 0.26, m[name], height=0.25, color=col, label=name)
    ax.set_yticks(y, m.index)
    ax.set_xlabel("share of variance explained by the main effect (eta squared)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "R3F5_importance")


def main() -> None:
    c = pd.read_csv(MAP / "cells.csv")
    c["h"] = c.h.astype(str)
    f1_two_clocks()
    f2_feasibility(c)
    f3_route(c)
    f4_setpoint(c)
    f5_importance()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
