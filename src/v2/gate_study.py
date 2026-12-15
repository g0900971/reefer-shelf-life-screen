"""Gate size and power at marginal populations (instance v2).

A population is a finite truth sample of (excess damage, late flag) with optional
sampling weights. Each redraw takes ``folds x n_fold`` scenarios with
replacement and applies the pooled gate (exact-binomial service lower bound,
bootstrap ES upper bound, exact-binomial breach upper bound) and the five-fold
t gate, component by component and jointly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .gates import TOL, cp_lower, cp_upper, es_bootstrap_ucb
from .policy import es_alpha


@dataclass(frozen=True)
class Population:
    name: str
    excess: np.ndarray
    late: np.ndarray
    weights: np.ndarray | None
    true_es: float
    true_breach: float
    true_service: float


def weighted_es(excess: np.ndarray, w: np.ndarray, alpha: float) -> float:
    order = np.argsort(-excess)
    e, p = excess[order], w[order] / w.sum()
    cum = np.cumsum(p)
    tail = 1.0 - alpha
    take = np.clip(np.minimum(cum, tail) - np.minimum(cum - p, tail), 0.0, None)
    return float((take * e).sum() / tail)


def make_population(name: str, z: np.ndarray, cap: float, late: np.ndarray, alpha: float,
                    shift: float = 0.0, weights: np.ndarray | None = None) -> Population:
    exc = np.maximum(z + shift - cap, 0.0)
    if weights is None:
        return Population(name, exc, late, None, es_alpha(exc, alpha), float((exc > 0).mean()), float(1 - late.mean()))
    p = weights / weights.sum()
    return Population(name, exc, late, weights, weighted_es(exc, weights, alpha), float((p * (exc > 0)).sum()),
                      float((p * ~late).sum()))


def shift_for_breach(z: np.ndarray, cap: float, target: float) -> float:
    """Shift c with P(z + c > cap) = target."""
    return float(cap - np.quantile(z, 1.0 - target))


def shift_for_es(z: np.ndarray, cap: float, target: float, alpha: float) -> float:
    def es_at(c: float) -> float:
        return es_alpha(np.maximum(z + c - cap, 0.0), alpha)
    lo, hi = -cap, cap
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if es_at(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def service_weights(late: np.ndarray, target: float) -> np.ndarray:
    return np.where(late, (1.0 - target) / late.sum(), target / (~late).sum())


def simulate(pop: Population, gamma: float, beta: float, service: float, alpha: float, n_sim: int, n_boot: int,
             seed: int, folds: int = 5, n_fold: int = 200, conf: float = 0.95) -> dict:
    rng = np.random.default_rng(seed)
    boot_rng = np.random.default_rng([seed, 1])
    n = folds * n_fold
    tcrit = float(stats.t.ppf(conf, folds - 1))
    k_fold = n_fold - int(np.floor(alpha * n_fold))
    svc_ok = np.array([cp_lower(k, n, conf) >= service - TOL for k in range(n + 1)])
    br_ok = np.array([cp_upper(k, n, conf) <= beta + TOL for k in range(n + 1)])
    p = None if pop.weights is None else pop.weights / pop.weights.sum()
    keys = ["pool_service", "pool_breach", "pool_es", "pool_joint", "t_service", "t_breach", "t_es", "t_joint"]
    cnt = dict.fromkeys(keys, 0)
    done, batch = 0, 250
    while done < n_sim:
        b = min(batch, n_sim - done)
        idx = (rng.integers(0, len(pop.excess), size=(b, n)) if p is None
               else rng.choice(len(pop.excess), size=(b, n), p=p))
        exc, late = pop.excess[idx], pop.late[idx]
        k_ok = (~late).sum(axis=1)
        k_br = (exc > 0).sum(axis=1)
        ps, pb = svc_ok[k_ok], br_ok[k_br]
        pe = np.array([es_bootstrap_ucb(exc[i], n_boot, boot_rng, alpha, conf) <= gamma + TOL for i in range(b)])
        f_es = np.sort(exc.reshape(b, folds, n_fold), axis=2)[:, :, -k_fold:].mean(axis=2)
        f_ot = 1.0 - late.reshape(b, folds, n_fold).mean(axis=2)
        f_br = (exc.reshape(b, folds, n_fold) > 0).mean(axis=2)
        sd = lambda a: a.std(axis=1, ddof=1) / np.sqrt(folds)  # noqa: E731
        ts = ((f_ot.mean(1) - tcrit * sd(f_ot)) >= service - TOL) & (f_ot.min(1) >= service - TOL)
        tb = (f_br.mean(1) + tcrit * sd(f_br)) <= beta + TOL
        te = ((f_es.mean(1) + tcrit * sd(f_es)) <= gamma + TOL) & (f_es.max(1) <= gamma + TOL)
        for key, v in (("pool_service", ps), ("pool_breach", pb), ("pool_es", pe), ("pool_joint", ps & pb & pe),
                       ("t_service", ts), ("t_breach", tb), ("t_es", te), ("t_joint", ts & tb & te)):
            cnt[key] += int(v.sum())
        done += b
    return {k: v / n_sim for k, v in cnt.items()}
