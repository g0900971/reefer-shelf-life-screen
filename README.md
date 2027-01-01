# Reproducibility package

**When Can Perishable Cargo Go by Sea? Shelf-Life Budgets, Missed Sailings, and a Deployment
Screen for Reefer Shipments under Port Disruption**

This package contains the code, the instance data and the result files behind every table and
figure of the manuscript and its supplementary material. All scenario data are synthetic draws
from a generator calibrated to published sources; no proprietary data are used.

## Contents

```
README.md            this file
LICENSE              MIT license
requirements.txt     Python dependencies with the versions used
src/v2/              model code
  network.py           ports, sailing legs, candidate routes, distances
  products.py          product (dragon fruit), acceptance requirements, economics
  calibration.py       delay-model parameters and the calibration table
  sources.py           source tags (a line of a sourcing note, or ASSUMED)
  routes.py            route model: uncertainty coordinates -> stage hours
  generator.py         scenario generator: regimes, hub queue, missed sailings, seed streams
  instance.py          corridor instances, deadlines and scenario roles
  policy.py            cooling policies, missed-sailing trigger, vectorized evaluation
  gates.py             statistical tests of the screen (expected shortfall, breach, service)
  shortlist.py         the short-list deployment screen
  r2.py, r3.py, r4.py  evaluation of the policy short list on a scenario population
  setups.py            base configuration, read from data_v2/calibration.csv and checked against it
  jobs.py              resumable parallel job runner
  gate_study.py, pipeline.py, ccg.py, separation.py, service.py, gurobi_env.py
                       supporting modules; the last five implement a robust-optimization
                       benchmark that the paper does not report, and are included because
                       shortlist.py imports two helper functions from pipeline.py
experiments/         one script per experiment (see the tables below)
tests/               test suite (pytest); test_v2_propositions.py checks Propositions 1-5 numerically
sourcing_notes/      desk-research notes giving the primary reference for every sourced value;
                     the calibration table cites them by line
data_v2/             instance tables: routes, stage times, distances, calibration, source checks
results/v2/          output of every experiment, and the generated tables and figures
```

Job caches and console logs are not included; every script recomputes what it needs.

## Environment

* Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
* Gurobi is needed only to import `src/v2/shortlist.py` (through `pipeline.py`), i.e. for the three
  screen-replication scripts and for two test files. It needs a valid licence. All other
  scripts, including the table and figure generator, run without it.
* Run every command from the package root.

## From result files to the paper

`python experiments/run_v2_r5_paper.py` writes every generated table and figure to
`results/v2/r5_paper/` from the stored result files (about 10 seconds).

| Paper item | File in `results/v2/r5_paper/` | Read from |
|---|---|---|
| Table 2 | `tables/tab_budget.tex` | `r5_thresholds/T_cap.csv` |
| Table 3, Figure 3 | `tables/tab_wait.tex`, `figures/fig2_wait` | `r5_thresholds/T_wait.csv` |
| Table 4 | `tables/tab_origin.tex` | `r5_thresholds/T_origin.csv` |
| Table 5 | `tables/tab_cost.tex` (figures in `cost_summary.csv`) | `r4_map/cells.csv.gz`, `data_v2/calibration.csv` |
| Table 6, Figure 4 | `tables/tab_setpoint.tex`, `figures/fig3_setpoint` | `r5_thresholds/T_rstd.csv`, `scan_rows.csv.gz` |
| Table 7, Figure S1 | `tables/tab_route_choice.tex`, `figures/fig4_route` | `r4_map/cells.csv.gz`, `r5_map_exo/cells.csv.gz` |
| Figure 5, Table S12 | `figures/fig5_gate`, `tables/tab_gate.tex` | `r5_gate_power/power.csv` |
| Table S13 | `tables/tab_screen.tex` | `r5_screen/table.csv` |
| Figure 1 | `figures/fig1_two_clocks` | the instance (no result file) |
| Figure 2 and the numbers quoted with Propositions 1, 2, 4 and 5 | `figures/fig6_properties`, `properties_illustration.json` | the instance (no result file) |
| Table S1 | `tables/tab_legs.tex` | `src/v2/network.py` |
| Table S2 | `tables/tab_routes.tex` | `src/v2/network.py`, `src/v2/routes.py` |
| Table S3 | `tables/tab_calibration.tex` | `data_v2/calibration.csv` |
| Table S4 | `tables/tab_calibration_full.tex` | `data_v2/calibration.csv` |
| Table S5 | `tables/tab_dwell.tex` | `r3_dwell/dwell_grid.csv`, `r4_dwell/*.csv` |
| Tables S6-S9 | `tables/tab_{budget,wait,origin,setpoint}_full.tex` | `r5_thresholds/` |
| Table S10 | `tables/tab_importance.tex` | `r4_summary/item3_grid_dependence.csv` |
| Table S11 | `tables/tab_acceptance.tex` | `r4_summary/item2_acceptance_oat.csv` |

Table 1 (notation) is written by hand in the manuscript.

## Rerunning the experiments

Run the scripts in this order; later scripts read the output of earlier ones. All output goes to
`results/v2/<folder>/`. Each script accepts `--workers` where it runs jobs in parallel.

| Step | Command | Output folder | Time* |
|---|---|---|---|
| Instance tables | `python experiments/build_v2_instance.py` | `data_v2/` | < 1 min |
| Dwell and missed-sailing consistency | `python experiments/run_v2_r3_dwell.py` | `r3_dwell` | 1.5 min |
| First map | `python experiments/run_v2_r3_map.py` | `r3_map` | 5 min |
| Summary of the first map | `python experiments/run_v2_r3_summarise.py` | `r3_map/summary` | < 1 min |
| Screen replications, boundary cases | `python experiments/run_v2_r3_screen_audit.py` | `r3_screen_audit` | 2 min |
| Hub buffers fitted to reported dwell | `python experiments/run_v2_r4_dwell.py` | `r4_dwell` | 1 min |
| Map (4,900 corridor-cells per setting) | `python experiments/run_v2_r4_map.py` | `r4_map` | 13 min |
| Threshold scans | `python experiments/run_v2_r4_thresholds.py` | `r4_thresholds` | several min |
| Power of the tests (200 replications) | `python experiments/run_v2_r4_gate_power.py` | `r4_gate_power` | 2 min |
| Screen replications, further cases | `python experiments/run_v2_r4_screen.py` | `r4_screen` | 12 min |
| Factor importance, acceptance sensitivity | `python experiments/run_v2_r4_summarise.py` | `r4_summary` | < 1 min |
| Thresholds with the binding requirement | `python experiments/run_v2_r5_thresholds.py` | `r5_thresholds` | 3 min |
| Map, remaining hub settings | `python experiments/run_v2_r5_map_exo.py` | `r5_map_exo` | 1.5 min |
| Size and power of the tests (1,000 replications) | `python experiments/run_v2_r5_gate_power.py` | `r5_gate_power` | 1.5 min |
| Replications of the whole screen | `python experiments/run_v2_r5_screen.py` | `r5_screen` | 3 min |
| Tables and figures | `python experiments/run_v2_r5_paper.py` | `r5_paper` | < 1 min |
| Tests | `python -m pytest -q tests` | | 1 min |

\* Wall time recorded on a 22-core workstation with 16 worker processes.

Every experiment draws its scenarios from fixed seeds (`data_v2/build_config.json` and the
`run_config.json` written next to each result), so a rerun with the listed package versions
reproduces the stored files. Each `run_config.json` also records the calibration hash and a hash
of `src/v2`.

## Terms used in the code

The code keeps the working names of the study. Where they differ from the paper:

| Code | Paper |
|---|---|
| roll, rollover | missed sailing |
| `calibrated_total` / `exogenous_literal` | hub missed-sailing share imposed as "total" / "added" |
| re-protection wait, `h` | wait per missed sailing |
| cap (SEH) | quality limit; cap / 24 is the transit budget in days |
| `r`, `rstd` | decay ratio |
| gate | statistical test of the screen |
| buyer / route_own deadline | buyer-fixed / route-own deadline |
| truth population | ground-truth scenario population |
| ES, breach, service | tail-quality, breach and service requirements |
