#!/usr/bin/env python3
"""R5 B/C: paper-ready LaTeX table fragments and figures, written entirely from result files.

Inputs:
- data_v2/calibration.csv and the network module (routes and legs);
- results/v2/r5_thresholds (thresholds with setter, censoring and knife-edge flags);
- results/v2/r4_map + r5_map_exo (route choice);
- results/v2/r5_gate_power, r5_screen;
- results/v2/r3_dwell, r4_dwell (dwell);
- results/v2/r4_summary (importance, acceptance).

Outputs: results/v2/r5_paper/tables/*.tex (one float each; supplement tables use longtable) and
results/v2/r5_paper/figures/*.{pdf,eps}, plus run_config.json. No LaTeX is compiled here.
Marks: dagger = the entry is set by service within the allowance cap; asterisk = knife-edge (the two
truth seeds disagree by more than one scan step, or the cost gap is below 10 USD); inequality signs =
censored at the scan bound.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.v2 import network as nw  # noqa: E402
from src.v2.instance import contract_deadline, corridor_by_id  # noqa: E402
from src.v2.routes import build_route_model  # noqa: E402
from src.v2.setups import (BASE, CALIBRATION_CSV, calibration_hash, code_version, make_params,  # noqa: E402
                           make_product)

R = PROJECT_ROOT / "results" / "v2"
OUT = R / "r5_paper"
TAB, FIG = OUT / "tables", OUT / "figures"
NAMES = {"C1": "C1 Cat Lai--Shanghai", "C2": "C2 Cat Lai--Busan", "C3": "C3 Cat Lai--Tokyo",
         "C4": "C4 Hai Phong--Busan", "C5": "C5 Hai Phong--Tokyo"}
PORTN = {p: v.name.split(" (")[0].split(" /")[0] for p, v in nw.PORTS.items()}
OK = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "ps.fonttype": 42, "pdf.fonttype": 42})
PN = BASE["roll_p_normal"]
DAG, AST = r"$^{\dagger}$", r"$^{*}$"
CALLN = {"TXG": "Taichung/Keelung", "QZH": "Qinzhou/Nansha"}


def marks(rows: list[list[str]]) -> str:
    """Explain only the marks that occur in the table body."""
    body = " ".join(" ".join(r) for r in rows)
    out = []
    if DAG in body:
        out.append(r"$^{\dagger}$ set by on-time service: no policy reaches 95\% service within the 240\,h "
                   r"allowance cap.")
    if AST in body:
        out.append(r"$^{*}$ the two independent populations (100{,}000 scenarios each) disagree by more than one "
                   r"search step.")
    if any(k in body for k in (r"$<", r"$\geq", r"$\leq")):
        out.append("Inequality signs mark values beyond the range searched.")
    return (" " + " ".join(out)) if out else ""


def brk(s: str) -> str:
    """Let long slash-separated strings break in narrow columns."""
    return s.replace("/", "/\\allowbreak ")


def pname(code: str) -> str:
    return CALLN.get(code, PORTN.get(code, code))


# --------------------------------------------------------------------------- helpers
def esc(s: str) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"), (">=", r"$\geq$"),
                 ("<=", r"$\leq$"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s


def clean_source(s: str) -> str:
    """Strip file paths, line numbers and working notes from a calibration source string."""
    s = str(s)
    for a, b in (("the same sheet gives", "the same source gives"), ("sheet range", "reported range"),
                 ("[searoute (Eurostat MARNET)]", "(searoute network)"), ("-> sd", "gives sd"), ("->", " to "),
                 ("M in {0,1,2}", "0, 1 or 2 sailings"), ("w.p. coupling", "with that probability"),
                 ("uses extra_roll_*", "uses the probabilities that the next sailing is also missed"),
                 ("swept 0 / half / equal", "varied in the study"), ("(swept 48 / 72 / 120 h)", ""),
                 ("without CI", "without chilling injury"),
                 ("second-roll / blank-sailing b = 0.2", "second roll or blank sailing, 0.2"),
                 ("(b = 0.3-0.4 congested, midpoint)", "(0.3-0.4 congested, midpoint)")):
        s = s.replace(a, b)
    s = re.sub(r"\(verified[^)]*\)", "(verified)", s)
    s = re.sub(r"(?:sourcing_notes/)?\w+_sheet\.md(?::L\d+(?:-\d+)?)?(?:,\s*L\d+)*\s*", "", s)
    s = re.sub(r"data_v2/\S+", "", s)
    s = re.sub(r"\(L\d+(?:-\d+)?,\s*", "(", s)
    s = re.sub(r"\(L\d+(?:-\d+)?(?:,\s*L?\d+)*\)", "", s)
    s = re.sub(r"\bL\d+\b", "", s)
    for pat in (r"\(task statement\)", r";?\s*13\.5 per task", r"\btask statement\b", r",?\s*unchanged from v1",
                r"\(v1 rule\)", r"\bv1 rule\b", r"\(v1 [^)]*\)", r"\bv1\b", r"\(stage-1 behaviour\)",
                r"stage-1 behaviour", r"in sheet sec\. 2a", r"sheet sec\. 2a", r"\bthe sheet's\b", r"\bsheet\b",
                r"\[D\]", r"rule network\.service_count_rule;\s*", r"ASSUMED:\s*", r"\s*\(see nominal_h\)"):
        s = re.sub(pat, "", s, flags=re.I)
    for a, b in (("UNVERIFIED (HTTP 403)", "not checked against the original"), ("UNVERIFIED", "unverified"),
                 ("ASSUMED", "assumed"), ("AMBIGUOUS:", "the two have"), ("EXCLUDED by rule (c):", "excluded,"),
                 ("NOT", "not"), ("TOTAL", "total"), ("PLANNED", "planned"), ("MEAN", "mean"),
                 ("EXOGENOUS", "exogenous"), ("(then k_all = 1)", "(the all-carrier count would then be 1)"),
                 ("k_same", "same-carrier count"), ("k_all", "all-carrier count"),
                 ("RMT25", "UNCTAD Review of Maritime Transport 2025,"), ("CPPI23", "CPPI 2023,"),
                 ("(P151 (HK table; 831 in Shanghai table))", "(Pub. 151, Hong Kong table; 831 in the Shanghai table)"),
                 ("(P151)", "(Pub. 151)"), ("the TYO22 count", "the Port of Tokyo liner list's count of"),
                 ("COGO ", "forwarder "), ("read by the author", "read in the original"),
                 ("re-protection", "re-booking"), ("Re-protection", "Re-booking"), ("rollover share", "missed-sailing share"),
                 ("rolled box", "rolled container"), ("carries the box", "carries the container"),
                 ("calibrated_total", "the share imposed as a total"),
                 ("derived: (", "derived from ("), ("derived: ", "derived: "), ("kappa_int/kappa_std", "decay ratio"),
                 ("T_amb", "ambient"), ("T_int", "intensive"), ("T_std", "standard"), ("Y_ref", "the loss ramp"),
                 ("L - 24*remaining; phi = 0.533", "shelf life minus 24 h per day required on receipt")):
        s = s.replace(a, b)
    s = re.sub(r"\[\s*\(", "(", s)
    s = re.sub(r"\)\s*\]", ")", s)
    s = re.sub(r"\[\s*\]", "", s)
    s = re.sub(r"[:,;]?[\s,]*\)", ")", s)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\(\s*\(", "(", s)
    s = re.sub(r";\s*\(([^()]*)\)", r"; \1", s)
    s = re.sub(r"\s+([;,])", r"\1", s)
    s = re.sub(r";\s*;", ";", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ;,")
    while s.startswith("(") and s.endswith(")"):   # drop parentheses that wrap the whole string
        depth, wraps = 0, True
        for i, ch in enumerate(s):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i < len(s) - 1:
                wraps = False
                break
        if not wraps:
            break
        s = s[1:-1].strip()
    return s


def table_float(name: str, label: str, caption: str, colspec: str, header: list[str], rows: list[list[str]],
                notes: str, size: str = r"\footnotesize") -> None:
    lines = [r"\begin{table}[!ht]", r"\centering", size, r"\setlength{\tabcolsep}{3.5pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    lines += header + [r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{0.95\linewidth}" + size + r" \emph{Notes.} " + notes + r"\end{minipage}",
              r"\end{table}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def longtable(name: str, label: str, caption: str, colspec: str, header: list[str], rows: list[list[str]],
              notes: str) -> None:
    ncol = len(colspec.replace("@{}", "").replace("|", "").split()) if " " in colspec else None
    lines = [r"{\scriptsize\setlength{\tabcolsep}{3pt}", rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule"] + header + [r"\midrule", r"\endfirsthead",
             r"\toprule"] + header + [r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\end{longtable}", r"\par\emph{Notes.} " + notes, "}"]
    _ = ncol
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def fmt(v, nd=1):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


FIXED = (r"Fixed conditions: hub missed-sailing share imposed as a total (0.20 normal, 0.42 congested), "
         r"buyer-fixed deadline (planned direct gate-to-gate transit + 72\,h), equal freight on all "
         r"routes, 60\,h planned hub buffer, expected-shortfall (ES) target $\Gamma=24$\,SEH, breach limit "
         r"$\beta=0.10$, on-time service 0.95, allowance in 12\,h steps up to 240\,h. Transit budget = quality "
         r"limit in days of shelf life at the standard setpoint (10\,$^\circ$C); with a shelf life of 30\,d it equals $30-R$ days, "
         r"where $R$ is the shelf life required on receipt in days.")
PROB = {0.0: "0", 0.25: "0.05", 0.5: "0.10", 1.0: "0.20"}   # origin level (multiple of the hub share) -> P(miss)


def pom(po: float) -> str:
    return PROB.get(round(float(po), 2), f"{float(po) * PN:.2f}")


# --------------------------------------------------------------------------- main-text tables
def tab_routes() -> None:
    params = make_params(BASE)
    rows = []
    for corr in nw.CORRIDORS:
        D = contract_deadline(corr, params, BASE["deadline_slack_h"])
        for spec in nw.candidate_routes(corr):
            m = build_route_model(spec, params)
            legs = "; ".join(f"{PORTN[nw.LEGS[l].origin]}--{PORTN[nw.LEGS[l].dest]} "
                             f"{nw.LEGS[l].services_same}/{nw.LEGS[l].services_all}" for l in spec.legs)
            rows.append([esc(NAMES[corr.corridor_id]) if spec.hub is None else "",
                         "direct" if spec.hub is None else f"via {PORTN[spec.hub]}",
                         f"{m.nominal_total():.0f}", f"{m.nominal_total() / 24:.1f}",
                         f"{D:.0f}" if spec.hub is None else "", esc(legs)])
    table_float("tab_routes", "tab:routes", "Candidate routes: planned transit, buyer-fixed deadline and "
                "documented weekly services per leg", "llrrrp{4.6cm}",
                [r"Corridor & Route & \multicolumn{2}{c}{Planned gate-to-gate} & Deadline $D$ (h) & "
                 r"Weekly services per leg (same carrier / all) \\", r" & & (h) & (d) & & \\"], rows,
                r"Planned transit = planned origin dwell (36\,h) + sailing (published transit, or distance at 14\,kn "
                r"plus 19.2\,h per intermediate call) + planned hub buffer (60\,h) + planned destination dwell. "
                r"The buyer-fixed deadline is the direct route's planned transit + 72\,h and applies to every route "
                r"of the corridor. Service counts follow one rule (rotation documented 2022--2026, at most two "
                r"intermediate calls, no backtracking, no other destination port in between, transit within 48\,h of "
                r"the leg's); re-booking on another service is an assumption. Cat Lai--Busan: the two counted "
                r"services have identical rotations and may be one shared loop.")


KEY_ROWS = [("delay.p_congested", "Share of congested regime", ""),
            ("delay.wait_cong_hub", "Mean berth wait at a congested hub", "h"),
            ("delay.hub_buffer", "Planned hub connection buffer", "h"),
            ("delay.mct", "Minimum connection time", "h"),
            ("delay.roll_p_normal", "Total missed-sailing share at hub, normal", ""),
            ("delay.roll_p_congested", "Total missed-sailing share at hub, congested", ""),
            ("delay.extra_roll_normal", "Next sailing also missed (blank/full), normal", ""),
            ("delay.origin_roll_p_normal", "Origin missed-sailing probability, normal (reference)", ""),
            ("delay.headway_rule", "Re-booking wait rule", ""),
            ("dragon_fruit.shelf_life_L", "Shelf life at 10\\,$^\\circ$C", "h"),
            ("dragon_fruit.ratio_kint_kstd", "Decay ratio $r$ (6\\,$^\\circ$C / 10\\,$^\\circ$C)", ""),
            ("dragon_fruit.remaining_days_on_receipt", "Shelf life required on receipt", "d"),
            ("dragon_fruit.value_V", "Cargo value per forty-foot container", "USD"),
            ("econ.gamma_h", "Expected-shortfall target $\\Gamma$", "SEH"),
            ("econ.beta", "Breach limit $\\beta$", ""),
            ("econ.service", "On-time service target", ""),
            ("econ.allowance_max_steps", "Allowance cap", "h"),
            ("econ.deadline_slack_h", "Deadline slack over planned transit", "h"),
            ("econ.freight_usd", "Freight per forty-foot container", "USD"),
            ("econ.cool_std_per_day", "Reefer operation at the standard setpoint", "USD/d"),
            ("dragon_fruit.cool_int_per_day", "Reefer operation at the intensive setpoint", "USD/d"),
            ("econ.setpoint_fee_usd", "Setpoint-change fee", "USD"),
            ("econ.allowance_price_per_step", "Price of allowance per 12\\,h", "USD")]


def tab_calibration(cal: pd.DataFrame) -> None:
    c = cal.set_index("Parameter")
    def val(p: str) -> str:
        v = str(c.loc[p, "Value"])
        if p == "delay.headway_rule":
            return "per leg, same carrier"
        if p == "econ.allowance_max_steps":
            return f"{int(v) * 12}"
        f = float(v)
        return f"{f:.2f}" if f < 1 else f"{f:,.0f}".replace(",", "{,}")
    rows = [[t, val(p), u] for p, t, u in KEY_ROWS]
    table_float("tab_calibration", "tab:calibration", "Parameters that drive the results", "lll",
                [r"Parameter & Value & Unit \\"], rows,
                r"The source or basis of every value is given in "
                r"Table~\ref{tab:calibration_full}. The allowance is set in 12\,h steps. "
                r"The origin missed-sailing probability and the wait rule are varied in every threshold table.")


def cap_cell(d0, d1, s0, s1) -> str:
    if not (np.isfinite(d0) or np.isfinite(d1)):
        return DAG.join(["never", ""]) if "service" in (s0, s1) else "never"
    v = np.nanmean([d0, d1])
    mark = (DAG if "service" in (s0, s1) else "") + (AST if (np.isfinite(d0) != np.isfinite(d1) or abs(d0 - d1) > 0.25) else "")
    return f"{v:.1f}{mark}"


def tab_budget(tc: pd.DataFrame, full: bool = False) -> None:
    cols = [("leg_same", 0.0, 0.60), ("leg_same", 0.0, 0.73), ("leg_same", 0.0, 0.86), ("168.0", 0.5, 0.73)]
    tc = tc.assign(h=tc.h.astype(str))
    if not full:
        rows = []
        for c in nw.CORRIDORS:
            cid = c.corridor_id
            row = [esc(NAMES[cid])]
            for h, po, r in cols:
                g = tc[(tc.Corridor == cid) & (tc.h == h) & np.isclose(tc.po, po) & np.isclose(tc.r, r)].iloc[0]
                row.append(cap_cell(g.Days0, g.Days1, g.Setter0, g.Setter1))
            rows.append(row)
        table_float("tab_budget", "tab:budget", "Smallest transit budget (days of shelf life at 10\\,$^\\circ$C) at "
                    "which an acceptable policy exists", "lrrrr",
                    [r" & \multicolumn{3}{c}{No origin missed sailings} & Origin miss probability 0.10, weekly \\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
                     r"Corridor & $r=0.60$ & $r=0.73$ & $r=0.86$ & $r=0.73$ \\"], rows,
                    FIXED + r" Without origin missed sailings the wait at the origin is irrelevant; the last column "
                    r"uses a common 168\,h wait at origin and hub and an origin miss probability of 0.10 in the "
                    r"normal and 0.21 in the congested regime. Mean of two independent populations (largest "
                    r"half-difference 0.12\,d)." + marks(rows))
        return
    rows = []
    for _, g in tc.sort_values(["Corridor", "h", "po", "r"]).iterrows():
        rows.append([g.Corridor, "per-leg" if g.h == "leg_same" else f"{float(g.h):.0f}",
                     pom(g.po), f"{g.r:.2f}", fmt(g.Days0, 2), fmt(g.Days1, 2), esc(g.Setter0), esc(g.Setter1)])
    longtable("tab_budget_full", "tab:budget_full", "Smallest transit budget (days), both populations",
              "lllrrrll", [r"Corridor & Wait (h) & Origin P(miss) & $r$ & Pop.\ 1 & Pop.\ 2 & Set by (1) & Set by (2) \\"],
              rows, FIXED + " " + ORIGINP + r" ``--'': no policy meets the service requirement within the allowance cap.")


ORIGINP = (r"Origin P(miss): probability of missing a sailing at the origin in the normal regime (2.1 times as "
           r"large in the congested regime). Per-leg wait: a week divided by the same-carrier service count of the leg.")


def wait_val(g) -> str:
    if g.Censored == "below_first":
        v = r"$<12$"
    elif g.Censored == "at_ceiling":
        v = r"$\geq 336$"
    elif not np.isfinite(g.Estimate):
        v = "--"
    else:
        v = f"{g.Estimate:.0f}"
    return v + (DAG if g.Service_limited and g.Censored != "below_first" else "") + (AST if g.Knife_edge else "")


def tab_wait(tw: pd.DataFrame) -> None:
    pos, rs = (0.25, 0.5, 1.0), (0.60, 0.73, 0.86)
    rows = []
    for c in nw.CORRIDORS:
        cid = c.corridor_id
        row = [esc(NAMES[cid])]
        for po in pos:
            for r in rs:
                g = tw[(tw.Corridor == cid) & np.isclose(tw.po, po) & np.isclose(tw.r, r) & (tw.Cap == 384.0)].iloc[0]
                row.append(wait_val(g))
        rows.append(row)
    hdr = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{Origin miss probability {po * PN:.2f}}}" for po in pos) + r" \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
           "Corridor & " + " & ".join(rf"$r={r:.2f}$" for _ in pos for r in rs) + r" \\"]
    table_float("tab_wait", "tab:wait", "Largest tolerable wait per missed sailing (hours) at a 16-day transit budget",
                "l" + "r" * 9, hdr, rows,
                FIXED + r" The wait applies at origin and hub (one common value); the origin miss probability is "
                r"that of the normal regime (2.1 times as large in the congested regime). Searched 12--336\,h in "
                r"6\,h steps ($\pm$3\,h); mean of two independent populations. A single weekly service corresponds "
                r"to 168\,h." + marks(rows))


def tab_wait_full(tw: pd.DataFrame) -> None:
    rows = [[g.Corridor, pom(g.po), f"{g.r:.2f}", f"{g.Cap / 24:.0f}", fmt(g.Seed0, 0), fmt(g.Seed1, 0),
             esc(g.Setter0), esc(g.Setter1), wait_val(g)] for _, g in tw.sort_values(["Corridor", "po", "r", "Cap"]).iterrows()]
    longtable("tab_wait_full", "tab:wait_full", "Largest tolerable wait per missed sailing (hours), both "
              "populations", "lrrrrrlll",
              [r"Corridor & Origin P(miss) & $r$ & Budget (d) & Pop.\ 1 & Pop.\ 2 & Fails first on (1) & (2) & Reported \\"],
              rows, FIXED + " " + ORIGINP.split(" Per-leg")[0] + r" ``--'' in a population column: not shippable "
              r"even at a 12\,h wait." + marks(rows))


def origin_val(g) -> str:
    if g.Censored == "below_first":
        return "none"
    if g.Censored == "at_ceiling":
        v = r"$\geq 0.40$"
    else:
        v = f"{g.P_Estimate:.2f}" if np.isfinite(g.P_Estimate) else "--"
    return v + (DAG if g.Service_limited else "") + (AST if g.Knife_edge else "")


def tab_origin(to: pd.DataFrame, full: bool = False) -> None:
    to = to.assign(h=to.h.astype(str))
    if not full:
        rows = []
        for c in nw.CORRIDORS:
            cid = c.corridor_id
            row = [esc(NAMES[cid])]
            for h in ("168.0", "48.0"):
                for cap in (384.0, 480.0, 528.0):
                    g = to[(to.Corridor == cid) & (to.h == h) & np.isclose(to.r, 0.73) & (to.Cap == cap)].iloc[0]
                    row.append(origin_val(g))
            rows.append(row)
        table_float("tab_origin", "tab:origin", "Largest tolerable normal-regime origin missed-sailing probability "
                    "($r=0.73$)", "lrrrrrr",
                    [r" & \multicolumn{3}{c}{Weekly re-booking (168\,h)} & \multicolumn{3}{c}{Re-booking within 48\,h} \\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                     r"Corridor & 16\,d & 20\,d & 22\,d & 16\,d & 20\,d & 22\,d \\"], rows,
                    FIXED + r" Columns: transit budget. The congested-regime probability is 2.1 times the normal one "
                    r"(capped at 1). Searched 0--0.40 in steps of 0.01." + marks(rows))
        return
    rows = [[g.Corridor, "per-leg" if g.h == "leg_same" else f"{float(g.h):.0f}", f"{g.r:.2f}", f"{g.Cap / 24:.0f}",
             fmt(g.P_Seed0, 2), fmt(g.P_Seed1, 2), esc(g.Setter0).replace("none (ceiling)", "none to 0.40"),
             esc(g.Setter1).replace("none (ceiling)", "none to 0.40"), origin_val(g)]
            for _, g in to.sort_values(["Corridor", "h", "r", "Cap"]).iterrows()]
    longtable("tab_origin_full", "tab:origin_full", "Largest tolerable origin missed-sailing probability (normal "
              "regime), both populations", "llrrrrlll",
              [r"Corridor & Wait (h) & $r$ & Budget (d) & Pop.\ 1 & Pop.\ 2 & Fails first on (1) & (2) & Reported \\"],
              rows, FIXED + r" Per-leg wait: a week divided by the same-carrier service count of the leg. ``--'' in a "
              r"population column and ``none'' in the last: not shippable even without missed sailings at the "
              r"origin." + marks(rows))


def rstd_val(g) -> str:
    if g.Never_std:
        return "never"
    if g.Censored_floor:
        return r"$\leq 0.50$"
    if g.Undetermined:
        a, b = g.Rstd0, g.Rstd1
        return f"{fmt(a, 2)}/{fmt(b, 2)}" + AST
    return f"{np.nanmean([g.Rstd0, g.Rstd1]):.2f}"


def tab_setpoint(td: pd.DataFrame, full: bool = False) -> None:
    caps = (384.0, 432.0, 480.0, 528.0)
    if not full:
        al = td[np.isclose(td.po, 0.5)][["Allow073_0", "Allow073_1"]].to_numpy().ravel()
        al = al[np.isfinite(al)]
        rows = []
        for c in nw.CORRIDORS:
            cid = c.corridor_id
            row = [esc(NAMES[cid])]
            for po in (0.0, 0.5):
                for cap in caps:
                    g = td[(td.Corridor == cid) & np.isclose(td.po, po) & (td.Cap == cap)].iloc[0]
                    row.append(rstd_val(g))
            g0 = td[(td.Corridor == cid) & np.isclose(td.po, 0.0) & (td.Cap == 384.0)].iloc[0]
            g5 = td[(td.Corridor == cid) & np.isclose(td.po, 0.5) & (td.Cap == 384.0)].iloc[0]
            a, b = g0.Allow073_0, g0.Allow073_1
            row.append("--" if not np.isfinite(a) else (f"{a:.0f}" if a == b else f"{a:.0f}/{fmt(b, 0)}"))
            _ = g5
            rows.append(row)
        table_float("tab_setpoint", "tab:setpoint", "Smallest decay ratio $r$ at which 10\\,$^\\circ$C is the "
                    "least-cost acceptable setpoint, and the allowance of the least-cost policy",
                    "l" + "r" * 9,
                    [r" & \multicolumn{4}{c}{No origin missed sailings} & \multicolumn{4}{c}{Origin miss prob.\ 0.10, weekly} & Allowance (h) \\",
                     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-10}",
                     r"Corridor & 16\,d & 18\,d & 20\,d & 22\,d & 16\,d & 18\,d & 20\,d & 22\,d & no misses, 16\,d \\"],
                    rows, FIXED + r" Waits per leg from the same-carrier service counts, which give a week on every "
                    r"direct leg. Searched $r=0.50$--1.00 in steps of "
                    r"0.01. ``never'': 10\,$^\circ$C is not the least-cost acceptable choice at any $r\leq 1$ (6\,$^\circ$C "
                    r"is, or no policy is acceptable). This is a cost comparison (cooling \$80 against \$96 per day, "
                    r"setpoint fee, spoilage loss, allowance price). Last column: allowance of the least-cost policy "
                    r"at $r=0.73$ and a 16-day budget without missed sailings at the origin; with an origin miss "
                    r"probability of 0.10 no policy is acceptable at 16 days, and at 18--22 days the least-cost "
                    rf"allowance is {al.min():.0f}--{al.max():.0f}\,h (supplementary Table~\ref{{tab:setpoint_full}})."
                    + marks(rows))
        return
    def gap(v):
        return "--" if not np.isfinite(v) else f"{0.0 if abs(v) < 0.5 else v:.0f}"
    rows = [[g.Corridor, pom(g.po), f"{g.Cap / 24:.0f}", fmt(g.Rstd0, 2), fmt(g.Rstd1, 2), gap(g.Gap0),
             gap(g.Gap1), fmt(g.Rmax_feasible0, 2), fmt(g.Rmax_feasible1, 2), fmt(g.Allow073_0, 0),
             fmt(g.Allow073_1, 0), rstd_val(g)] for _, g in td.sort_values(["Corridor", "po", "Cap"]).iterrows()]
    longtable("tab_setpoint_full", "tab:setpoint_full", "Setpoint thresholds, both populations",
              "lrrrrrrrrrrl",
              [r"Corridor & Origin P(miss) & Budget (d) & $r_{10}$ (1) & (2) & Gap (1) & (2) & $r_{\max}$ (1) & (2) & "
               r"Allow. (1) & (2) & Reported \\"], rows,
              FIXED + " " + ORIGINP + r" Waits are per leg. (1) and (2) are the two populations. $r_{10}$: smallest $r$ at which 10\,$^\circ$C is least-cost; Gap: cost of the cheapest acceptable "
              r"10\,$^\circ$C policy minus the cheapest acceptable 6\,$^\circ$C policy at $r_{10}$ (USD); $r_{\max}$: largest "
              r"$r$ with an acceptable policy; Allow.: allowance (h) of the least-cost policy at $r=0.73$." + marks(rows))


def route_counts() -> pd.DataFrame:
    a = pd.read_csv(R / "r4_map" / "cells.csv.gz")
    b = pd.read_csv(R / "r5_map_exo" / "cells.csv.gz")
    c = pd.concat([a, b], ignore_index=True)
    c["h"] = c.h.astype(str)
    hpk = c.Best_Route.isin(["C4-via-HKG", "C5-via-HKG"]) & (c.h == "leg_all")
    c["hub_best"] = c.Best_Kind == "hub"
    c["dep_kall"] = c.hub_best & hpk
    g = c.groupby(["Buffer", "Deadline", "Freight_delta", "Mode"]).agg(
        Cells=("hub_best", "size"), Hub_acceptable=("Hub_Acceptable", "sum"), Hub_least_cost=("hub_best", "sum"),
        Least_cost_needing_kall=("dep_kall", "sum")).reset_index()
    g.to_csv(OUT / "route_counts.csv", index=False)
    return g


def tab_route_choice(g: pd.DataFrame) -> None:
    bl = {"B60": "60", "B96": "96", "B120": "120", "Bhub": "101/145"}
    rows = []
    for buf in ("B60", "B96", "B120", "Bhub"):
        for rule in ("buyer", "route_own"):
            row = [bl[buf] if rule == "buyer" else "", "buyer-fixed" if rule == "buyer" else "route-own"]
            for fd in (0.0, -300.0):
                for mode in ("calibrated_total", "exogenous_literal"):
                    x = g[(g.Buffer == buf) & (g.Deadline == rule) & (g.Freight_delta == fd) & (g.Mode == mode)].iloc[0]
                    row.append(f"{int(x.Hub_acceptable)} / {int(x.Hub_least_cost)}"
                               + (f" ({int(x.Least_cost_needing_kall)})" if x.Hub_least_cost else ""))
            rows.append(row)
    total = int(g.Cells.iloc[0])
    tot = f"{total:,}".replace(",", "{,}")
    table_float("tab_route_choice", "tab:routechoice", "Corridor-cells in which a transshipment policy is "
                "acceptable / least-cost", "llrrrr",
                [r" & & \multicolumn{2}{c}{Equal freight} & \multicolumn{2}{c}{Transshipment \$300 cheaper} \\",
                 r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
                 r"Hub buffer (h) & Deadline & total & added & total & added \\"], rows,
                rf"Each entry counts corridor-cells out of {tot} (7 waits $\times$ 4 origin miss probabilities $\times$ 5 "
                r"decay ratios $\times$ 7 budgets $\times$ 5 corridors), one population of 100{,}000 scenarios. "
                r"``total'': the reported missed-sailing share at the hub is imposed as a total; ``added'': the "
                r"reported share is added to the misses caused by late feeders. Hub buffer 101/145: Hong Kong / "
                r"Kaohsiung buffers that reproduce each hub's reported mean "
                r"transshipment dwell. In brackets: least-cost transshipment cells that exist only under the "
                r"all-carrier service count on the Hai Phong--Hong Kong feeder (re-booking across carriers). Other "
                r"conditions as in Table~\ref{tab:budget}.".replace("{,}", "{,}"))


def tab_cost() -> None:
    """Expected cost per container of the least-cost acceptable policy, and its rise with missed sailings."""
    c = pd.read_csv(R / "r4_map" / "cells.csv.gz", low_memory=False)
    c["h"] = c.h.astype(str)
    f = c[(c.Buffer == "B60") & (c.Mode == "calibrated_total") & (c.Deadline == "buyer") & (c.Freight_delta == 0)
          & c.Feasible].copy()
    cal = pd.read_csv(CALIBRATION_CSV, dtype=str, keep_default_na=False).set_index("Parameter").Value
    step_h, step_usd = float(cal["econ.allowance_step_h"]), float(cal["econ.allowance_price_per_step"])
    f["Allow_cost"] = f.Best_Allow_h / step_h * step_usd
    key = ["Corridor", "r", "Cap"]
    total = c[(c.Buffer == "B60") & (c.Mode == "calibrated_total") & (c.Deadline == "buyer") & (c.Freight_delta == 0)
              & (c.po == 0) & (c.h == "168")].shape[0]
    base = f[(f.po == 0) & (f.h == "168")][key + ["Best_Cost", "Allow_cost"]]

    def usd(v: float) -> str:
        return f"{v:,.0f}".replace(",", "{,}")

    def rng(s) -> str:
        return f"{usd(s.median())} ({usd(s.min())}--{usd(s.max())})"

    rows = [["0", "any", str(len(base)), rng(base.Best_Cost), "--", "--", "--"]]
    recs = [dict(po=0.0, h="any", n=len(base), cost_median=base.Best_Cost.median())]
    for po in (0.25, 0.5, 1.0):
        first = True
        for h in ("48", "72", "120", "168"):
            a = f[(f.po == po) & (f.h == h)]
            m = a.merge(base, on=key, suffixes=("", "_0"))
            assert len(m) == len(a), "a cell shippable with origin misses must be shippable without them"
            if not len(a):
                rows.append([pom(po) if first else "", h, "0", "--", "--", "--", "--"])
            else:
                d, da = m.Best_Cost - m.Best_Cost_0, m.Allow_cost - m.Allow_cost_0
                rows.append([pom(po) if first else "", h, str(len(a)), rng(a.Best_Cost), rng(d),
                             f"{100 * (d / m.Best_Cost_0).median():.0f}", f"{100 * da.sum() / d.sum():.0f}"])
                recs.append(dict(po=float(pom(po)), h=h, n=len(a), cost_median=a.Best_Cost.median(),
                                 increase_median=d.median(), increase_min=d.min(), increase_max=d.max(),
                                 increase_pct_median=100 * (d / m.Best_Cost_0).median(),
                                 allowance_share_pct=100 * da.sum() / d.sum()))
            first = False
    for po in (0.25, 0.5, 1.0):   # value of re-booking within 48 h instead of weekly, same cell
        m = f[(f.po == po) & (f.h == "168")].merge(f[(f.po == po) & (f.h == "48")], on=key, suffixes=("", "_48"))
        if len(m):
            d = m.Best_Cost - m.Best_Cost_48
            recs.append(dict(po=float(pom(po)), h="168 minus 48", n=len(m), increase_median=d.median(),
                             increase_min=d.min(), increase_max=d.max()))
    pd.DataFrame(recs).to_csv(OUT / "cost_summary.csv", index=False)
    table_float("tab_cost", "tab:cost", "Expected cost per container of the least-cost acceptable policy, and its "
                "increase with missed sailings at the origin", "llrrrrr",
                [r" & & & & \multicolumn{3}{c}{Increase over no origin misses} \\", r"\cmidrule(lr){5-7}",
                 r"Miss prob. & Wait (h) & Shippable & Cost (USD) & USD & \% & Allowance (\%) \\"],
                rows,
                rf"Reference slice of the map; each row covers {total} corridor-cells (5 corridors $\times$ 5 decay ratios $\times$ 7 budgets), one "
                r"population of 100{,}000 scenarios. Miss prob.: origin miss probability in the normal regime. "
                r"Shippable: number of shippable corridor-cells. Cost: expected cost per forty-foot container of the least-cost "
                r"acceptable policy (freight, reefer operation, setpoint-change fees, the price of the allowance, and "
                r"expected spoilage loss), median over the shippable corridor-cells with the range in brackets. Increase: "
                r"difference from the same corridor-cell without missed sailings at the origin, where the cost does not depend "
                r"on the wait; median with the range in brackets, and the median percentage. Allowance: part of "
                r"the total increase that is the price of the longer allowance, at the price in "
                r"supplementary Table~\ref{tab:calibration}. The cargo value is \$20{,}000 per container. "
                r"Other conditions as in Table~\ref{tab:budget}.")


def tab_gate(pw: pd.DataFrame) -> None:
    rows = []
    lab = {"es": r"ES / $\Gamma$", "breach": r"breach / $\beta$", "service": "service"}
    for req in ("es", "breach", "service"):
        g = pw[pw.Requirement == req]
        for t in sorted(g.Target_multiple.unique()):
            row = [lab[req] if t == sorted(g.Target_multiple.unique())[0] else "", f"{t:g}"]
            for n in (250, 1000, 4000):
                x = g[(g.Target_multiple == t) & (g.n == n)].iloc[0]
                row.append(f"{x.P_pass:.3f}")
            rows.append(row)
    table_float("tab_gate", "tab:gate", "Probability that each screening test passes a policy, against its true value",
                "llrrr", [r"Requirement & True value & $n=250$ & $n=1{,}000$ & $n=4{,}000$ \\"], rows,
                r"A fixed policy (Cat Lai--Busan direct, 6\,$^\circ$C) whose true value is set by moving the quality "
                r"limit (ES, breach) or the deadline (service); 1{,}000 samples of $n$ scenarios each. Tests: bootstrap "
                r"upper bound of ES (2{,}000 resamples) $\leq\Gamma$; Clopper--Pearson upper bound of the breach "
                r"probability $\leq\beta$; Clopper--Pearson lower bound of service $\geq0.95$; all one-sided at 95\%. "
                r"Rows at 1 (ES, breach) and 0.95 (service) give the size of each test. Binomial standard errors "
                r"are at most 0.016.")


def tab_screen(st: pd.DataFrame) -> None:
    def iv(k, n):
        from scipy.stats import beta as bd
        if n == 0:
            return "--"
        lo = 0.0 if k == 0 else bd.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else bd.ppf(0.975, k + 1, n - k)
        return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"
    cls = {"marginal_fail": "fails ES by a small margin", "marginal_pass": "passes by a small margin", "T": "transshipment least-cost",
           "S": "fails service", "B": "fails breach"}
    rows = []
    for _, x in st.iterrows():
        if str(x.cell).startswith("pooled"):
            name = "Pooled: " + ("all cases" if x.Class == "all" else cls.get(x.Class, x.Class))
            desc = ""
        else:
            name = f"{x.Corridor}, {cls.get(x.Class, x.Class)}"
            w = "per-leg" if str(x.h).startswith("leg") else f"{float(x.h):.0f}\\,h"
            desc = (f"$r$ {x.r:.2f}, {x.Cap / 24:.0f}\\,d, miss {pom(x.po)}, {w}, "
                    + ("BF" if x.Deadline == "buyer" else "RO")
                    + (rf", $\Gamma$ {x.Gamma:.0f}" if x.Gamma != 24 else "")
                    + (r", $-$\$300" if x.Freight_delta else ""))
        rows.append([esc(name), desc, f"{int(x.Runs)}", f"{int(x.Selected)}", f"{int(x.Selected_fail)}",
                     iv(int(x.False_approvals), int(x.Selected_fail)), iv(int(x.Deployed_pass), int(x.Selected_pass))])
    table_float("tab_screen", "tab:screen", "Replications of the whole screen on cases near the acceptance boundary (50 per case)",
                "p{3.6cm}p{4.5cm}rrrll", [r"Case & Setting & Runs & Selec- & Failing & False approvals & "
                            r"Passing selections \\", r" & & & tions & selections & & deployed \\"], rows,
                r"Setting: decay ratio, transit budget, origin miss probability (normal regime), wait per missed "
                r"sailing, deadline reading (BF buyer-fixed, RO route-own), and where they differ from the reference, "
                r"$\Gamma$ in SEH and a transshipment freight \$300 lower. "
                r"A selection is a candidate that passes the screening tests with a service lower bound $\geq0.955$ "
                r"and is taken to the single confirmation; runs with no such candidate are rejected at the screen. "
                r"Failing/passing: whether the selected policy meets the requirements on the reference population "
                r"(100{,}000 scenarios). False approvals = deployed failing selections / failing selections; "
                r"intervals are exact two-sided 95\%. Each replication draws fresh screening and confirmation "
                r"samples of 1{,}000 scenarios each. The cases were chosen from the map to "
                r"sit near the boundary, so the rates are not rates over the map.",
                size=r"\scriptsize")


# --------------------------------------------------------------------------- supplement tables
# Rows of data_v2/calibration.csv that configure components this paper does not use (a second product,
# the retired robust pipeline, stress options that are switched off) are left out of the printed table.
UNUSED = ("banana.", "econ.eps_service_h", "econ.cost_premiums", "econ.deadline_percentile", "econ.cool_int_override",
          "delay.support_factor", "delay.n_support", "delay.metric_mode", "delay.pareto_share", "delay.pareto_alpha")
LEGF = {"published_transit_h": "published transit (h)", "nominal_h": "transit used (h)",
        "intermediate_calls": "intermediate calls", "services_same_carrier": "weekly services, same carrier",
        "services_all": "weekly services, all carriers"}
PLAB = {
    "network.speed_kn": "Service speed (kn)", "network.port_call_h": "Time per intermediate call (h)",
    "network.max_detour_ratio": "Largest detour ratio of a hub route",
    "network.service_count_rule": "Service counting rule", "network.week_h": "Hours in a week",
    "network.hubs": "Candidate hubs",
    "delay.p_congested": "Share of voyages in the congested regime",
    "delay.coupling": "Regime coupling across ports",
    "delay.wait_normal_sea": "Mean berth wait, normal, SE Asia (h)",
    "delay.wait_normal_nea": "Mean berth wait, normal, NE Asia (h)",
    "delay.wait_cong_hub": "Mean berth wait, congested hub (h)",
    "delay.wait_cong_other": "Mean berth wait, congested, other ports (h)",
    "delay.hub_wait_common": "Common share of a hub's berth wait",
    "delay.origin_dwell_planned": "Planned origin dwell (h)", "delay.origin_dwell_floor": "Shortest origin dwell (h)",
    "delay.origin_yard_sd": "Origin dwell, standard deviation (h)",
    "delay.hub_buffer": "Planned hub connection buffer (h)", "delay.mct": "Minimum connection time (h)",
    "delay.hub_yard_sd": "Onward departure, standard deviation (h)",
    "delay.headway": "Wait per missed sailing at hub, common value (h)",
    "delay.max_missed": "Most sailings missed at one port",
    "delay.roll_p_normal": "Missed-sailing share at hub, normal",
    "delay.roll_p_congested": "Missed-sailing share at hub, congested",
    "delay.extra_roll_normal": "Next sailing also missed, normal",
    "delay.extra_roll_congested": "Next sailing also missed, congested",
    "delay.roll_mode": "How the hub share is imposed",
    "delay.dest_dwell_planned": "Planned destination dwell (h)",
    "delay.dest_dwell_floor": "Shortest destination dwell (h)",
    "delay.dest_sd_normal": "Destination dwell, standard deviation (h)",
    "delay.dest_extra_cong_mean": "Extra destination dwell, congested, mean (h)",
    "delay.sea_cv": "Sailing time, coefficient of variation",
    "delay.sea_floor_frac": "Shortest sailing time, margin below plan",
    "delay.headway_rule": "Rule for the wait per missed sailing",
    "delay.origin_headway": "Wait per missed sailing at origin, common value (h)",
    "delay.origin_roll": "Missed sailings at the origin modeled",
    "delay.origin_roll_p_normal": "Origin missed-sailing probability, normal (reference)",
    "delay.origin_roll_p_congested": "Origin missed-sailing probability, congested (reference)",
    "delay.hub_buffer_by_hub": "Hub-specific planned buffer",
    "dragon_fruit.T_std": r"Standard setpoint ($^\circ$C)", "dragon_fruit.T_int": r"Intensive setpoint ($^\circ$C)",
    "dragon_fruit.T_floor": r"Lowest admissible setpoint ($^\circ$C)",
    "dragon_fruit.shelf_life_L": "Shelf life at the standard setpoint (h)",
    "dragon_fruit.ratio_kint_kstd": r"Decay ratio $r$ (reference)",
    "dragon_fruit.remaining_days_on_receipt": "Shelf life required on receipt (d)",
    "dragon_fruit.cap": "Quality limit (SEH)", "dragon_fruit.value_V": "Cargo value (USD per FEU)",
    "dragon_fruit.cool_int_per_day": "Reefer cost, intensive setpoint (USD per day)",
    "dragon_fruit.pi_z": "Spoilage loss per SEH of excess damage (USD)",
    "econ.freight_usd": "Freight (USD per FEU)", "econ.cool_std_per_day": "Reefer cost, standard setpoint (USD per day)",
    "econ.ambient_c": r"Ambient temperature for cooling cost ($^\circ$C)",
    "econ.setpoint_fee_usd": "Setpoint-change fee (USD)", "econ.allowance_step_h": "Allowance step (h)",
    "econ.allowance_price_per_step": "Price of allowance (USD per step)",
    "econ.allowance_max_steps": "Allowance cap (steps)",
    "econ.y_ref_h": "Excess damage at which the full value is lost (SEH)",
    "econ.gamma_h": r"Expected-shortfall target $\Gamma$ (SEH)", "econ.beta": r"Breach limit $\beta$",
    "econ.alpha": "Expected-shortfall level", "econ.service": "On-time service requirement",
    "econ.deadline_rule": "Deadline reading (reference)", "econ.deadline_slack_h": "Deadline slack (h)",
    "econ.trigger_timing": "When the trigger acts",
    "econ.hub_freight_delta_usd": "Transshipment freight minus direct freight (USD)",
}
VALS = {"network.service_count_rule": "see basis", "delay.roll_mode": "as a total",
        "delay.headway_rule": "per leg, same carrier", "delay.origin_roll": "yes", "delay.hub_buffer_by_hub": "none",
        "econ.deadline_rule": "buyer-fixed", "econ.trigger_timing": "when the miss is known"}
BASIS = {
    "network.speed_kn": "Service speed assumed for legs without a published transit.",
    "delay.wait_cong_hub": "Low end of the reported range of 2--7 d (Singapore, 2024).",
    "delay.hub_buffer": "Midpoint of the reported planned connection buffer of 2--3 d.",
    "dragon_fruit.shelf_life_L":
        "Packaged fruit: the carrier's commodity database gives 30--35 d at 8--10 C, of which the lower end is "
        "used; fruit in modified-atmosphere bags is reported to keep 35 d at 10 C. In ordinary air storage the "
        "figure is 14 d at 10 C.",
    "dragon_fruit.pi_z": "Derived: cargo value divided by the excess damage at which the full value is lost.",
    "econ.y_ref_h": "The spoilage loss reaches the full cargo value at 12 SEH beyond the quality limit.",
    "econ.gamma_h": "Modeling choice; varied in the study.",
    "network.service_count_rule":
        "A service is counted on a leg when its rotation is documented in a 2022--2026 source, it carries the "
        "container northbound between the two ports with at most two intermediate calls, without backtracking and "
        "without calling another destination of the study in between, and its transit is within 48 h of the leg's. "
        "The same-carrier count is the largest number of counted services of one carrier; the all-carrier count "
        "is all counted services. Re-booking on any counted service with evenly spaced departures is assumed and "
        "unverified; blank sailings are not netted out.",
    "delay.hub_wait_common":
        "Chosen so that the reported share can be imposed as a total: 0.8 of a hub's berthing delay is common to "
        "all vessels calling there in a scenario; with independent waits, late feeders alone gave a congested "
        "missed-sailing share of 0.46--0.47, above every reported share.",
    "delay.headway": "A weekly loop; used only when one common wait is imposed.",
    "delay.origin_headway": "A weekly loop; used only when one common wait is imposed.",
    "delay.roll_mode":
        "Modeling choice. The reported ratio is the share of cargo leaving on a different vessel, that is, a "
        "total; the model's own probability of a roll is set so that total misses match it. The alternative adds "
        "the reported share to the misses caused by late feeders.",
    "delay.headway_rule":
        "Per leg, same carrier: a week divided by the same-carrier service count of the leg. Alternatives: the "
        "all-carrier count, or one common value. Re-booking on another sailing is unverified booking flexibility.",
    "delay.origin_roll":
        "Every route, direct ones included, can miss sailings at the origin; a rolled container is re-booked on "
        "the next eligible first-leg departure, the downstream itinerary shifts by the wait, and the hub "
        "connection is planned afresh.",
    "delay.hub_buffer_by_hub":
        "The reported planned buffer is 2--3 d. Matching the reported mean transshipment dwell (Hong Kong "
        "5.7--6.7 d, Kaohsiung 7.5--8.9 d) with a 168 h wait needs about 4--6 d, which is a fit to dwell and not a "
        "reported buffer; it is used only in the robustness runs.",
    "econ.deadline_rule":
        "Buyer-fixed: planned gate-to-gate transit of the corridor's direct service plus slack, the same for "
        "every route. Route-own: the chosen route's planned transit plus slack. Both readings are reported.",
    "econ.trigger_timing":
        "Post-hub intensive cooling starts when the trigger is revealed: on hub arrival for feeder delay, and when "
        "the booked onward vessel departs for a missed onward sailing; one setpoint-change fee per change.",
}
REGION = {"NEA": "NE Asia", "SEA": "SE Asia"}


def cal_label(p: str) -> str:
    if p.startswith("port."):
        return PORTN[p[5:]] + ": region, role, position"
    if p.startswith("leg."):
        _, od, f = p.split(".")
        o, d = od.split("-")
        return f"{PORTN[o]}--{PORTN[d]}: {LEGF[f]}"
    return PLAB[p]


def cal_value(p: str, v: str) -> str:
    if p in VALS:
        return VALS[p]
    if p.startswith("port."):
        reg, role, lat, lon = v.split("|")
        return f"{REGION[reg]}; {role}; {float(lat):.2f} N, {float(lon):.2f} E"
    if p == "network.hubs" or p.endswith("intermediate_calls"):
        return v if v == "none" else ", ".join(pname(c) for c in v.split("|"))
    if p == "delay.dest_dwell_planned":
        import ast
        return "; ".join(f"{PORTN[c]} {h:g}" for c, h in ast.literal_eval(v))
    if v == "":
        return "none"
    try:
        f = float(v)
    except ValueError:
        return esc(v)
    if 0 < abs(f) < 1:
        return f"{f:.2f}"
    return f"{f:,.6g}".replace(",", "{,}") if abs(f) >= 10000 else f"{f:.4g}"


def cal_rows(cal: pd.DataFrame) -> pd.DataFrame:
    return cal[~cal.Parameter.map(lambda p: p.startswith(UNUSED))]


def tab_calibration_full(cal: pd.DataFrame) -> None:
    cal = cal_rows(cal)
    rows = [[cal_label(p), cal_value(p, v),
             brk(esc(BASIS[p] if p in BASIS else clean_source(s)))
             or ("documented rotation" if p.endswith("intermediate_calls") else "")]
            for p, v, a, s in zip(cal.Parameter, cal.Value, cal.Assumed, cal.Source)]
    for r in rows:
        r[2] = r[2].replace("region (CPPI grouping) | role | approximate terminal position",
                            "region as grouped in the port performance index; approximate terminal position")
    (OUT / "calibration_counts.json").write_text(json.dumps(dict(
        rows=len(rows), assumed=int((cal.Assumed == "True").sum()))))
    longtable("tab_calibration_full", "tab:calibration_full", "Calibration parameters of the instance",
              "p{4.4cm}p{2.9cm}p{9.6cm}",
              [r"Parameter & Value & Source or basis \\"], rows,
              r"Leg and port rows list the network geometry and service "
              r"counts. SEH: standard-equivalent hours; FEU: forty-foot container; CPPI: Container Port Performance "
              r"Index. Carrier and service names (for example ONE JVH) are those of the published schedules. "
              r"Port codes in the basis column: HPH Hai Phong, CMP Cai Mep, LCH Laem Chabang, HK Hong Kong, KHH "
              r"Kaohsiung, TYO Tokyo, SG Singapore.")


def tab_legs() -> None:
    rows = []
    for lid, leg in nw.LEGS.items():
        rec = leg.distance()
        hours, how = leg.nominal_hours()
        note = brk(esc(clean_source(leg.services_note)))
        rows.append([esc(f"{PORTN[leg.origin]}--{PORTN[leg.dest]}"), f"{rec.used_nm:.0f}",
                     f"{hours:.0f}", "published" if leg.published_transit_h is not None else "computed",
                     esc(", ".join(pname(p) for p in leg.intermediate_calls) or "none"),
                     f"{leg.services_same}/{leg.services_all}", note])
    longtable("tab_legs", "tab:legs", "Sailing legs", "lrrlp{2.2cm}lp{6.0cm}",
              [r"Leg & Distance (nm) & Transit (h) & Basis & Intermediate calls & Services & Services counted "
               r"and excluded \\"], rows,
              r"Distance: NGA Pub.~151 where available, else the \texttt{searoute} network. Computed transit = "
              r"distance at 14\,kn + 19.2\,h per intermediate call. Services: same carrier / all carriers under the "
              r"counting rule of Section~S1.1. Carrier and service names are those of the published schedules; "
              r"``no rotation'' means that no port rotation was documented for the service. HPH: Hai Phong; "
              r"HK: Hong Kong; KHH: Kaohsiung; CMP: Cai Mep.")


def tab_dwell() -> None:
    g = pd.read_csv(R / "r3_dwell" / "dwell_grid.csv")
    g["h"] = g.h.astype(str)
    g = g[g.h.isin(["168", "leg_same"]) & g.Buffer_h.isin([60.0, 96.0, 120.0])]
    rows = []
    for (mode, h, b, hub), x in g.groupby(["Mode", "h", "Buffer_h", "Hub"]):
        def rng(col):
            lo, hi = x[col].min(), x[col].max()
            return rng_nd(col, 1)

        def rng_nd(col, nd):
            lo, hi = f"{x[col].min():.{nd}f}", f"{x[col].max():.{nd}f}"
            return lo if lo == hi else f"{lo}--{hi}"
        rows.append(["total" if mode == "calibrated_total" else "added", "168" if h == "168" else "per-leg",
                     f"{b:.0f}", PORTN[hub],
                     rng("normal_dwell_mean_d"), rng("congested_dwell_mean_d"), rng("mixed_dwell_mean_d"),
                     rng("mixed_dwell_p90_d"), rng_nd("congested_P_M_ge1", 2),
                     "yes" if x.R_ok.all() else "no", "yes" if x.D1_ok.all() else ("some" if x.D1_ok.any() else "no"),
                     "yes" if x.D2_ok.all() else ("some" if x.D2_ok.any() else "no")])
    t = pd.read_csv(R / "r4_dwell" / "dwell_tails.csv")
    fit = pd.read_csv(R / "r4_dwell" / "buffer_fit.csv")
    longtable("tab_dwell", "tab:dwell", "Modeled transshipment dwell (days) against the reported figures",
              "llrlrrrrrlll",
              [r"Share & Wait (h) & Buffer (h) & Hub & Normal & Congested & Mixed & Mixed p90 & P(miss), cong. & "
               r"Share ok & Mean ok & Regime ok \\"], rows,
              r"Share: the reported missed-sailing share is imposed as a total, or added to the misses caused by "
              r"late feeders. Dwell columns are means by regime and over the mixture of regimes, and the 90th "
              r"percentile of the mixture. Reported: total missed-sailing share 0.19--0.22 normal, 0.30--0.42 congested (Singapore, 2019--20, all "
              r"cargo); mean transshipment dwell Hong Kong 5.7--6.7\,d, Kaohsiung 7.5--8.9\,d (2025--26, all boxes, "
              r"regime not stated); pre-congestion $\leq5$\,d and congested about 8\,d. ``Share ok'': both shares "
              r"within range ($\pm0.005$); ``Mean ok'': mixed mean within the hub's band; ``Regime ok'': normal "
              r"$\leq5$\,d and congested 7--9\,d. Ranges are over the hub's routes. The buffers matching each hub's "
              rf"mean dwell (share as a total, 168\,h wait) are {fit.B_mid_h.iloc[0]:.0f}\,h (Hong Kong) and "
              rf"{fit.B_mid_h.iloc[1]:.0f}\,h (Kaohsiung), against a reported planned buffer of 48--72\,h. Modeled "
              rf"p95 dwell at these buffers: {t[(t.Buffer == 'Bhub') & (t.Wait == '168') & (t.Regime == 'mixed')].P95_d.min():.1f}--"
              rf"{t[(t.Buffer == 'Bhub') & (t.Wait == '168') & (t.Regime == 'mixed')].P95_d.max():.1f}\,d; no "
              r"statistic on the tail of dwell was found.")


def tab_importance() -> None:
    t = pd.read_csv(R / "r4_summary" / "item3_grid_dependence.csv")
    p = t.pivot(index="Factor", columns="Level_set", values="Eta2_feasible")
    order = {"central": "A", "full grid": "B", "per-leg waits only": "C", "sourced range": "D", "wide extremes": "E"}
    sets = sorted(p.columns, key=lambda c: next(v for k, v in order.items() if c.startswith(k)))
    assert len(sets) == 5
    lab = {"Cap": "Transit budget", "r": "Decay ratio $r$", "po": "Origin miss probability",
           "h": "Wait per missed sailing", "Corridor": "Corridor", "Deadline": "Deadline reading",
           "Freight_delta": "Transshipment freight", "Mode": "How the hub share is imposed"}
    rows = [[lab[f]] + [f"{p.loc[f, s]:.3f}" for s in sets] for f in ["Cap", "r", "po", "h", "Corridor", "Deadline",
                                                                       "Freight_delta", "Mode"]]
    table_float("tab_importance", "tab:importance", "Share of the variance of feasibility explained by each factor "
                "(main effects) under five choices of factor levels", "l" + "r" * len(sets),
                ["Factor & A & B & C & D & E " + r"\\"], rows,
                r"Levels: (A) waits 48--120\,h, origin miss probability 0.05--0.10, $r$ 0.73--0.86, budget 14--18\,d; "
                r"(B) the full map; (C) per-leg waits only, $r$ 0.60--0.86; (D) $r$ 0.60--0.86 and budget "
                r"14--18\,d; (E) extremes only: $r$ 0.60 and 1.00, budget 10 and 22\,d, waits 24 and 168\,h, origin "
                r"miss probability 0 and 0.20. The deadline reading, transshipment freight and the way the hub "
                r"share is imposed do not affect direct routes, which account for almost all shippable cells, so "
                r"their shares are zero to three decimals. The order of the factors changes with the levels; the "
                r"shares describe a design and are not a property of the problem.",
                size=r"\scriptsize")


def tab_acceptance() -> None:
    t = pd.read_csv(R / "r4_summary" / "item2_acceptance_oat.csv")
    lab = {"Gamma": r"$\Gamma$ (SEH)", "beta": r"$\beta$", "service": "Service target", "allow_cap_h": "Allowance cap (h)",
           "Y_ref_h": "Excess damage at full loss (SEH)"}
    rows = []
    for th, g in t.groupby("Threshold", sort=False):
        for i, (_, x) in enumerate(g.iterrows()):
            rows.append([lab[th] if i == 0 else "", f"{x.Level:g}", f"{x.Feasible_share:.3f}",
                         f"{x.Direct_int:.3f}", f"{x.Direct_std:.3f}", f"{x.Hub:.3f}", f"{x.Binds_es:.3f}",
                         f"{x.Binds_service:.3f}", f"{x.Binds_breach:.3f}"])
    table_float("tab_acceptance", "tab:acceptance", "Feasibility, least-cost policy and binding requirement as each "
                "acceptance requirement varies", "lrrrrrrrr",
                [r" & & & \multicolumn{3}{c}{Least-cost policy (share of cells)} & \multicolumn{3}{c}{Binds alone (share of unshippable)} \\",
                 r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
                 r"Requirement & Level & Shippable & direct 6\,$^\circ$C & direct 10\,$^\circ$C & transship. & ES & service & breach \\"],
                rows, r"One requirement at a time, the others at their reference values ($\Gamma=24$\,SEH, $\beta=0.10$, "
                r"service 0.95, allowance cap 240\,h, full loss at 12\,SEH of excess damage); shares of the 4{,}900 "
                r"corridor-cells of the map under the buyer-fixed deadline, equal freight, the hub share imposed as "
                r"a total, and a 60\,h hub buffer. ES: expected shortfall of excess damage. A requirement binds "
                r"alone if relaxing it alone would make a policy acceptable.", size=r"\scriptsize")


# --------------------------------------------------------------------------- figures
def fig1() -> None:
    params, product = make_params(BASE), make_product(BASE)
    routes = {r.route_id: build_route_model(r, params) for r in nw.candidate_routes(corridor_by_id("C5"))}
    d, h = routes["C5-direct"], routes["C5-via-KHH"]
    D = contract_deadline(corridor_by_id("C5"), params, BASE["deadline_slack_h"])
    allow = 48.0
    hh = h.h0 + np.array([0, 0, h.headway, 0, 0])
    voy = [("Direct", d.h0, OK[0]), (f"Via Kaohsiung, one missed sailing (+{h.headway:.0f} h)", hh, OK[3])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for i, (lab, x, col) in enumerate(voy):
        a.barh(i, x.sum(), color=col, height=0.5)
    a.axvline(D, color="black", ls="--", lw=1)
    a.axvline(D + allow, color="black", ls=":", lw=1)
    a.annotate("", xy=(D + allow, 1.55), xytext=(D, 1.55), arrowprops=dict(arrowstyle="->", lw=1))
    a.text(D + allow / 2, 1.68, f"allowance {allow:.0f} h", ha="center", fontsize=8)
    a.text(D - 4, -0.62, "promise $D$", ha="right", fontsize=8)
    a.set_ylim(-0.8, 1.95)
    a.set_yticks([0, 1], ["Direct", "Via Kaohsiung,\none missed sailing"], fontsize=8)
    a.set_xlabel("lateness test: hours since gate-in", fontsize=8)
    for z, (lab, x, col) in zip((3, 2), voy):   # direct drawn on top; end points marked (arrival)
        t = np.concatenate([[0], np.cumsum(x)])
        b.plot(t, t, color=col, lw=2.4 if z == 3 else 1.4, zorder=z)
        b.plot(t, t * product.ratio, color=col, lw=1.2, ls="--", zorder=z)
        b.plot([t[-1]] * 2, [t[-1], t[-1] * product.ratio], "o", color=col, ms=4, zorder=4)
    b.axhline(product.cap_h, color="black", lw=1)
    b.text(10, product.cap_h + 10, f"quality limit ({product.cap_h / 24:.0f}-day budget)", fontsize=8)
    b.set_xlabel("deterioration test: hours since gate-in", fontsize=8)
    b.set_ylabel("damage (SEH)")
    handles = [Line2D([], [], color=OK[0], lw=1.6, label="direct"), Line2D([], [], color=OK[3], lw=1.6, label="via Kaohsiung, missed sailing"),
               Line2D([], [], color="black", lw=1.6, label="10 °C"), Line2D([], [], color="black", lw=1.2, ls="--", label="6 °C")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.55, -0.1))
    fig.text(0.78, 0.86, "allowance has no term\nin the deterioration test", fontsize=7, ha="center")
    save(fig, "fig1_two_clocks")


def fig2(tw: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.7), sharey=True)
    for j, po in enumerate((0.25, 0.5, 1.0)):
        ax = axs[j]
        for k, r in enumerate((0.60, 0.73, 0.86)):
            g = tw[np.isclose(tw.po, po) & np.isclose(tw.r, r)]
            agg = g.groupby("Cap").agg(lo=("Estimate", "min"), hi=("Estimate", "max"), mid=("Estimate", "median"),
                                       svc=("Service_limited", "any"))
            x = agg.index / 24
            light = tuple(cc + (1 - cc) * 0.8 for cc in matplotlib.colors.to_rgb(OK[k]))   # EPS: no alpha
            ax.fill_between(x, agg.lo, agg.hi, color=light, lw=0, zorder=0)
            ax.plot(x, agg.mid, color=OK[k], lw=1.4, label=f"r = {r:.2f}")
            sv = agg[agg.svc]
            ax.plot(sv.index / 24, sv.mid, "o", mfc="white", mec=OK[k], ms=4)
            q = agg[~agg.svc]
            ax.plot(q.index / 24, q.mid, "o", color=OK[k], ms=3)
        ax.axhline(168, color="black", ls=":", lw=1)
        ax.text(10.2, 172, "one weekly service", fontsize=7)
        ax.set_xlabel("transit budget (days)")
        ax.set_title(f"origin miss probability {po * PN:.2f}", fontsize=8, loc="left")
    axs[0].set_ylabel("largest tolerable wait (h)")
    axs[0].set_ylim(0, 345)
    h1 = [Line2D([], [], color=OK[k], lw=1.4, label=f"r = {r:.2f}") for k, r in enumerate((0.60, 0.73, 0.86))]
    h1 += [Line2D([], [], color="grey", marker="o", ls="", ms=4, label="set by quality"),
           Line2D([], [], color="grey", marker="o", mfc="white", ls="", ms=4, label="set by service (allowance cap)")]
    fig.legend(handles=h1, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig2_wait")


def fig3(df: pd.DataFrame, td: pd.DataFrame) -> None:
    D = df[df.Scan == "D"].copy()
    caps = sorted(D.Cap.unique())
    rs = sorted(D.r.unique())
    fig, axs = plt.subplots(2, 5, figsize=(6.3, 3.6), sharex=True, sharey=True)
    cmap = matplotlib.colors.ListedColormap(["#DDDDDD", OK[0], OK[1], "#000000"])
    for i, po in enumerate((0.0, 0.5)):
        for j, c in enumerate(sorted(D.Corridor.unique())):
            ax = axs[i, j]
            M = np.zeros((len(rs), len(caps)))
            for a, r in enumerate(rs):
                for bb, cap in enumerate(caps):
                    g = D[(D.Corridor == c) & np.isclose(D.po, po) & np.isclose(D.r, r) & (D.Cap == cap)]
                    cat = set()
                    for _, x in g.iterrows():
                        cat.add(0 if not x.Feasible else (2 if x.Best_Cooling == "std" else 1))
                    M[a, bb] = 3 if len(cat) > 1 else cat.pop()
            und = td[(td.Corridor == c) & np.isclose(td.po, po) & td.Undetermined]
            for _, u in und.iterrows():   # cost gap below 10 USD: undetermined region around the threshold
                bb = caps.index(u.Cap)
                lo = np.nanmin([u.Rstd0, u.Rstd1])
                M[[a for a, r in enumerate(rs) if r >= lo - 1e-9 and M[a, bb] != 0], bb] = 3
            ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest",
                      extent=(caps[0] / 24 - 1, caps[-1] / 24 + 1, rs[0] - 0.005, rs[-1] + 0.005))
            if i == 0:
                ax.set_title(c, fontsize=8)
            if j == 0:
                ax.set_ylabel(("no origin misses" if po == 0 else "origin P(miss) 0.10") + "\ndecay ratio r", fontsize=8)
            if i == 1:
                ax.set_xlabel("budget (d)", fontsize=8)
            ax.axhline(0.505, color="white", lw=0.6, ls=":")
    leg = [Patch(color="#DDDDDD", label="no acceptable policy"), Patch(color=OK[0], label="6 °C least-cost"),
           Patch(color=OK[1], label="10 °C least-cost"), Patch(color="black", label="undetermined (populations disagree)")]
    fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, 1.0, "r = 0.50 is the lowest ratio searched: 10 °C least-cost there means r ≤ 0.50", fontsize=7, ha="center")
    save(fig, "fig3_setpoint")


def fig4(g: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    bufs, bl = ["B60", "B96", "B120", "Bhub"], ["60", "96", "120", "101/145"]
    combos = [("route_own", "calibrated_total"), ("route_own", "exogenous_literal")]
    labs = ["route-own deadline, hub share as a total", "route-own deadline, hub share added"]
    w = 0.36
    for j, fd in enumerate((0.0, -300.0)):
        ax = axs[j]
        for k, (rule, mode) in enumerate(combos):
            ys = [int(g[(g.Buffer == b) & (g.Deadline == rule) & (g.Freight_delta == fd) & (g.Mode == mode)].Hub_least_cost.iloc[0])
                  for b in bufs]
            ax.bar(np.arange(4) + (k - 0.5) * w, ys, width=w, color=OK[1 + 2 * k], label=labs[k],
                   hatch="///" if mode == "exogenous_literal" else None, edgecolor="white", lw=0)
        buyer = int(g[(g.Deadline == "buyer") & (g.Freight_delta == fd)].Hub_least_cost.sum())
        ax.set_xticks(range(4), bl)
        ax.set_xlabel("hub buffer (h)")
        ax.text(0.98, 0.95, f"buyer-fixed deadline: {buyer} cells\nat every buffer", transform=ax.transAxes,
                ha="right", va="top", fontsize=7)
        ax.set_title("equal freight" if fd == 0 else "transshipment \\$300 cheaper", fontsize=8, loc="left")
    axs[0].set_ylabel("cells with transshipment least-cost")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig4_route")


def fig5(pw: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
    for j, (req, lab, lim) in enumerate((("es", "true ES / Γ", 1.0), ("breach", "true breach / β", 1.0),
                                         ("service", "true service", 0.95))):
        for k, n in enumerate((250, 1000, 4000)):
            g = pw[(pw.Requirement == req) & (pw.n == n)].sort_values("Target_multiple")
            x = g.Target_multiple if req != "service" else g.True_value
            axs[j].errorbar(x, g.P_pass, yerr=[g.P_pass - g.CI_lo, g.CI_hi - g.P_pass], color=OK[k], marker="o",
                            ms=3, capsize=2, lw=1.2, label=f"n = {n:,}")
        axs[j].axvline(lim, color="black", ls=":", lw=1)
        axs[j].axhline(0.05, color="grey", ls="-", lw=0.6)
        axs[j].set_xlabel(lab)
    axs[0].set_ylabel("probability the test passes")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig5_gate")


def fig6() -> None:
    """Illustration of the structural properties on Hai Phong--Tokyo (C5) at the reference settings.

    Also writes properties_illustration.json, the numbers quoted with Propositions 1, 2, 4 and 5.
    """
    from scipy import stats

    from src.v2.gates import cp_lower, es_alpha
    from src.v2.policy import evaluate
    from src.v2.r2 import corridor_samples, network_draw, policy_of
    from src.v2.setups import make_econ
    product, econ, seed, n = make_product(BASE), make_econ(BASE), BASE["seed"], 200_000
    steps = np.arange(0, 12 * econ.allowance_max_steps + 1, econ.allowance_step_h)
    out: dict = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.7))
    cases = (("no origin misses", dict(origin_roll_p_normal=0.0, origin_roll_p_congested=0.0), OK[0]),
             ("1 in 10 misses a weekly sailing", {}, OK[3]))
    for name, over, col in cases:                        # Proposition 1: direct route, intensive setpoint
        params = make_params(BASE, **over)
        d = corridor_samples("C5", params, seed, network_draw(params, seed, n))["C5-direct"]
        D = contract_deadline(corridor_by_id("C5"), params, BASE["deadline_slack_h"])
        o = evaluate(d.model, policy_of(d.model, "int"), d.X, product, econ)
        ontime = np.array([(o.elapsed - s <= D).mean() for s in steps])
        breach = float((o.excess > 0).mean())
        ok = np.flatnonzero(ontime >= econ.service)
        astar = float(steps[ok[0]]) if len(ok) else None
        out[name] = dict(breach=breach, es=float(es_alpha(o.excess, econ.alpha)), ontime_0=float(ontime[0]),
                         ontime_max=float(ontime[-1]), a_star_h=astar,
                         a_star_price=None if astar is None else astar / econ.allowance_step_h * econ.allowance_price_per_step)
        a.plot(steps, ontime, color=col, lw=1.6)
        a.plot(steps, np.full(len(steps), breach), color=col, lw=1.2, ls="--")
        if astar is not None:
            a.plot([astar], [ontime[ok[0]]], "o", color=col, ms=4)
            a.annotate(f"$a^*$ = {astar:.0f} h", (astar, ontime[ok[0]]), (astar + 6, 0.66), fontsize=7, ha="left",
                       arrowprops=dict(arrowstyle="-", lw=0.6))
    a.axhline(econ.service, color="black", ls=":", lw=1)
    a.text(4, econ.service + 0.015, "service requirement", fontsize=7)
    a.set_xlabel("schedule allowance (h)", fontsize=8)
    a.set_ylabel("probability")
    a.set_xticks(range(0, 241, 48))
    a.set_ylim(0, 1.04)
    a.set_title("(a) Allowance moves the promise only", fontsize=8)
    params = make_params(BASE)                            # Proposition 2: the hub connection
    hub = build_route_model(next(r for r in nw.candidate_routes(corridor_by_id("C5")) if r.route_id == "C5-via-KHH"), params)
    B, c = float(hub.h0[hub.hub_stage]), float(hub.mct)
    S = np.linspace(0, 120, 1201)
    for w, col in ((168.0, OK[3]), (48.0, OK[0])):
        m = np.zeros(len(S))
        for k in (1, 2):
            m = np.where(B - S + (k - 1) * w < c, k, m)
        b.plot(S, w * m, color=col, lw=1.6, label=f"wait {w:.0f} h")
    b.axvline(B - c, color="black", ls=":", lw=1)
    b.text(B - c - 2, 96, f"buffer $-$ connection\ntime = {B - c:.0f} h", fontsize=7, ha="right")
    b.set_xlabel("lateness of the feeder at the hub (h)", fontsize=8)
    b.set_ylabel("added transit time (h)")
    b.set_yticks(range(0, 169, 48))
    b.set_title("(b) Feeder lateness is a cliff", fontsize=8)
    b.legend(fontsize=7, frameon=False, loc="lower right")
    b.set_xticks(range(0, 121, 24))
    handles = [Line2D([], [], color=OK[0], lw=1.6, label=cases[0][0]), Line2D([], [], color=OK[3], lw=1.6, label=cases[1][0]),
               Line2D([], [], color="black", lw=1.6, label="on time"), Line2D([], [], color="black", lw=1.2, ls="--", label="breach")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.28, -0.16))
    fig.tight_layout()
    save(fig, "fig6_properties")
    out["hub"] = dict(buffer_h=B, connection_h=c, free_lateness_h=B - c)
    h = corridor_samples("C5", params, seed, network_draw(params, seed, n))["C5-via-KHH"]   # Proposition 4
    I = evaluate(h.model, policy_of(h.model, "int"), h.X, product, econ)
    T = evaluate(h.model, policy_of(h.model, "miss"), h.X, product, econ)
    G = (T.z - product.ratio * T.elapsed) / (1.0 - product.ratio)
    spoil = lambda o: np.minimum(econ.pi_z(product) * o.excess, product.value_usd)   # noqa: E731
    rate = econ.cool_int_per_day(product) - econ.cool_std_per_day
    out["trigger"] = dict(route="C5-via-KHH", transit_days=float(T.elapsed.mean() / 24), standard_days=float(G.mean() / 24),
                          energy_saving=float(rate / 24 * G.mean()), fee=float(econ.setpoint_fee_usd * T.fire.mean()),
                          added_spoilage=float((spoil(T) - spoil(I)).mean()), cost_difference=float((T.cost - I.cost).mean()),
                          usd_per_excess_seh=float(econ.pi_z(product)), saving_per_day=float(rate),
                          days_of_saving_per_excess_seh=float(econ.pi_z(product) / rate))
    k = np.arange(1001)                                   # Proposition 5: exact pass probabilities, n = 1,000
    passes = np.array([cp_lower(int(i), 1000) >= econ.service for i in k])
    out["confirmation_n1000"] = {str(t): float(stats.binom.pmf(k, 1000, t)[passes].sum()) for t in (0.94, 0.945, 0.9499)}
    (OUT / "properties_illustration.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cal = pd.read_csv(CALIBRATION_CSV, dtype=str, keep_default_na=False)
    T = R / "r5_thresholds"
    tc, tw, to, td = (pd.read_csv(T / f) for f in ("T_cap.csv", "T_wait.csv", "T_origin.csv", "T_rstd.csv"))
    scan = pd.read_csv(T / "scan_rows.csv.gz", low_memory=False)
    scan["Feasible"] = scan.Feasible.map(lambda v: v is True or v == "True" or v == 1)
    pw = pd.read_csv(R / "r5_gate_power" / "power.csv")
    st = pd.read_csv(R / "r5_screen" / "table.csv")
    tab_routes(); tab_calibration(cal); tab_budget(tc); tab_budget(tc, full=True)
    tab_wait(tw); tab_wait_full(tw); tab_origin(to); tab_origin(to, full=True)
    tab_setpoint(td); tab_setpoint(td, full=True)
    g = route_counts(); tab_route_choice(g); tab_cost(); tab_gate(pw); tab_screen(st)
    tab_calibration_full(cal); tab_legs(); tab_dwell(); tab_importance(); tab_acceptance()
    fig1(); fig2(tw); fig3(scan, td); fig4(g); fig5(pw); fig6()
    (OUT / "run_config.json").write_text(json.dumps(dict(
        script=Path(__file__).name, calibration_sha256=calibration_hash(), code=code_version(),
        inputs=["data_v2/calibration.csv", "results/v2/r5_thresholds", "results/v2/r4_map", "results/v2/r5_map_exo",
                "results/v2/r5_gate_power", "results/v2/r5_screen", "results/v2/r3_dwell", "results/v2/r4_dwell",
                "results/v2/r4_summary"],
        marks=dict(dagger="service-limited", asterisk="knife-edge", inequality="censored")), indent=2))
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
