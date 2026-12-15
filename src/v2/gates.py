"""Deployment gates for instance v2.

Pooled design (primary):
    service  : exact one-sided 95% Clopper-Pearson LOWER bound >= service target
    quality  : one-sided 95% percentile-bootstrap UPPER bound on ES_alpha <= Gamma
    breach   : exact one-sided 95% Clopper-Pearson UPPER bound on P(Y>0) <= beta
Five-fold t gate (comparison only): one-sided 95% t bounds and fold extremes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .policy import Outcomes, es_alpha

TOL = 1e-9


def cp_lower(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson lower bound for a binomial proportion k / n."""
    return 0.0 if k == 0 else float(stats.beta.ppf(1.0 - conf, k, n - k + 1))


def cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion k / n."""
    return 1.0 if k == n else float(stats.beta.ppf(conf, k + 1, n - k))


def es_bootstrap_ucb(excess: np.ndarray, n_boot: int, rng: np.random.Generator,
                     alpha: float, conf: float = 0.95, k_max: int = 400) -> float:
    """One-sided percentile-bootstrap upper bound for ES_alpha of ``excess``.

    Exact nonparametric bootstrap computed through multinomial counts on the
    positive excesses sorted in descending order (only those can enter the
    top (1 - alpha) n of a resample).
    """
    excess = np.asarray(excess, float)
    n = len(excess)
    k_tail = n - int(np.floor(alpha * n))
    pos = np.sort(excess[excess > 0])[::-1]
    m = len(pos)
    if m == 0:
        return 0.0
    k = min(m, k_max)
    p = np.append(np.full(k, 1.0 / n), 1.0 - k / n)
    counts = rng.multinomial(n, p, size=n_boot)[:, :k]
    cum = np.cumsum(counts, axis=1)
    take = np.minimum(cum, k_tail) - np.minimum(cum - counts, k_tail)
    es_b = (take * pos[:k]).sum(axis=1).astype(float)
    short = np.flatnonzero(cum[:, -1] < k_tail) if k < m else np.array([], int)
    for b in short:
        rest_n = n - cum[b, -1]
        p2 = np.append(np.full(m - k, 1.0 / (n - k)), 1.0 - (m - k) / (n - k))
        c2 = rng.multinomial(rest_n, p2)[:-1]
        cum2 = np.cumsum(c2)
        need = k_tail - cum[b, -1]
        t2 = np.minimum(cum2, need) - np.minimum(cum2 - c2, need)
        es_b[b] += (t2 * pos[k:]).sum()
    return float(np.quantile(es_b / k_tail, conf))


@dataclass(frozen=True)
class GateSpec:
    gamma_h: float
    beta: float
    service: float
    alpha: float
    n_boot: int = 2_000
    conf: float = 0.95


def pooled_gate(outs: list[Outcomes], deadline: float, spec: GateSpec,
                rng: np.random.Generator, es_ucb: float | None = None) -> dict[str, float]:
    """Pooled-fold statistics and the pooled gate verdict.

    ``es_ucb`` may be passed in when it is already known for the same damage
    sample (allowance changes neither damage nor its bootstrap bound).
    """
    excess = np.concatenate([o.excess for o in outs])
    late = np.concatenate([o.late(deadline) for o in outs])
    cost = np.concatenate([o.cost for o in outs])
    fire = np.concatenate([o.fire for o in outs])
    n = len(excess)
    k_ok = int((~late).sum())
    k_breach = int((excess > 0).sum())
    es = es_alpha(excess, spec.alpha)
    if es_ucb is None:
        es_ucb = es_bootstrap_ucb(excess, spec.n_boot, rng, spec.alpha, spec.conf)
    svc_lcb = cp_lower(k_ok, n, spec.conf)
    br_ucb = cp_upper(k_breach, n, spec.conf)
    ok_q = es_ucb <= spec.gamma_h + TOL
    ok_s = svc_lcb >= spec.service - TOL
    ok_b = br_ucb <= spec.beta + TOL
    return dict(n=n, es=es, es_ucb=es_ucb, service=k_ok / n, service_lcb=svc_lcb,
                breach=k_breach / n, breach_ucb=br_ucb, cost=float(cost.mean()),
                activation=float(fire.mean()), pass_quality=ok_q, pass_service=ok_s,
                pass_breach=ok_b, passed=bool(ok_q and ok_s and ok_b))


def t_gate(outs: list[Outcomes], deadline: float, spec: GateSpec) -> dict[str, float]:
    """Five-fold t gate (v1 rule) extended with the breach criterion."""
    k = len(outs)
    tcrit = float(stats.t.ppf(spec.conf, k - 1))
    es = np.array([es_alpha(o.excess, spec.alpha) for o in outs])
    ot = np.array([1.0 - o.late(deadline).mean() for o in outs])
    br = np.array([(o.excess > 0).mean() for o in outs])
    es_ucb = es.mean() + tcrit * es.std(ddof=1) / np.sqrt(k)
    ot_lcb = ot.mean() - tcrit * ot.std(ddof=1) / np.sqrt(k)
    br_ucb = br.mean() + tcrit * br.std(ddof=1) / np.sqrt(k)
    passed = bool(es_ucb <= spec.gamma_h + TOL and es.max() <= spec.gamma_h + TOL
                  and ot_lcb >= spec.service - TOL and ot.min() >= spec.service - TOL
                  and br_ucb <= spec.beta + TOL)
    return dict(t_es_ucb=float(es_ucb), t_es_max=float(es.max()), t_service_lcb=float(ot_lcb),
                t_service_min=float(ot.min()), t_breach_ucb=float(br_ucb), t_passed=passed)
