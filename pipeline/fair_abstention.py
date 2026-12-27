"""Fair abstention for yes/no findings: policies, metrics, statistics.

Conventions
    s : model score for "finding present"; higher means more likely present.
    y : 1 if the finding is present, else 0.
    g : patient group label.
A policy turns s into a decision: 0 = auto-negative, 1 = auto-positive, -1 = deferred.
Use ONE image per patient so that the exact bounds below apply.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom, norm, rankdata

NEG, POS, DEFER = 0, 1, -1


# ---------- metrics ----------
def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _rate(num, den):
    return num / den if den else np.nan


def group_metrics(d, y, g, reader_sensitivity=0.90):
    """One row per group. The two miss rates answer different questions; report both."""
    d, y, g = map(np.asarray, (d, y, g))
    rows = []
    for k in pd.unique(g):
        m = g == k
        pos, neg = m & (y == 1), m & (y == 0)
        silent = _rate((d[pos] == NEG).sum(), pos.sum())
        defer_pos = _rate((d[pos] == DEFER).sum(), pos.sum())
        rows.append({
            "group": k, "n": int(m.sum()), "n_pos": int(pos.sum()),
            "coverage": np.mean(d[m] != DEFER),
            # missed AND never seen by a doctor, out of ALL sick patients
            "silent_miss_rate": silent,
            # missed, out of the sick patients the model chose to answer for
            "selective_fnr": _rate((d[pos] == NEG).sum(), (d[pos] != DEFER).sum()),
            "auto_false_alarm": _rate((d[neg] == POS).sum(), neg.sum()),
            "deferral_sick": defer_pos,
            "deferral_healthy": _rate((d[neg] == DEFER).sum(), neg.sum()),
            # simulation: deferred sick patients are found at the reader's sensitivity
            "system_miss_rate": silent + defer_pos * (1 - reader_sensitivity),
        })
    return pd.DataFrame(rows).set_index("group")


def silent_miss_vs_reference(s, d, y, g, cut):
    """Compare each group's silent miss rate with a group-agnostic reference.

    Adding abstention can only lower the silent miss rate, so a fall proves nothing.
    `rescue_rate` is the share of a group's missed sick patients that abstention sends to a
    doctor. The reference gives every group the pooled rescue rate, and `excess` is what a
    group suffers beyond that. Adapted from the reference of Jones et al. (ICLR 2021).
    Valid when the band contains the cut-off, as group_blind_band does.
    """
    s, d, y, g = map(np.asarray, (s, d, y, g))
    full_miss = (s < cut) & (y == 1)
    kept = _rate(((d == NEG) & full_miss).sum(), full_miss.sum())
    rows = []
    for k in pd.unique(g):
        pos = (g == k) & (y == 1)
        before = _rate(full_miss[pos].sum(), pos.sum())
        after = _rate((d[pos] == NEG).sum(), pos.sum())
        rows.append({"group": k, "miss_no_abstention": before, "silent_miss": after,
                     "rescue_rate": 1 - after / before if before else np.nan,
                     "reference": before * kept, "excess": after - before * kept})
    return pd.DataFrame(rows).set_index("group")


# ---------- policies ----------
@dataclass
class Band:
    """score < lower: auto-negative. score > upper: auto-positive. Otherwise defer."""
    lower: float
    upper: float

    def decide(self, s):
        s = np.asarray(s, float)
        lo, hi = self.lower, self.upper
        if lo > hi:                      # both limits hold with no deferral: one cut between
            lo = hi = (lo + hi) / 2
            return np.where(s < lo, NEG, POS)
        return np.where(s < lo, NEG, np.where(s > hi, POS, DEFER))


def sensitivity_cut(s, y, sensitivity=0.80):
    """Shared cut-off that gives the target sensitivity on calibration data."""
    return float(np.quantile(np.asarray(s)[np.asarray(y) == 1], 1 - sensitivity))


def group_blind_band(s, cut, coverage=0.80):
    """Usual practice: defer the cases closest to the cut-off, ignoring groups."""
    w = np.quantile(np.abs(np.asarray(s) - cut), 1 - coverage)
    return Band(cut - w, cut + w)


def exact_tail_limit(x, alpha, delta):
    """Largest t with P(X < t) <= alpha, at confidence 1 - delta (binomial order statistic).

    Returns -inf when there are too few cases to promise anything.
    """
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0:
        return -np.inf
    k = int((binom.cdf(np.arange(n), n, alpha) <= delta).sum()) - 1
    return -np.inf if k < 0 else float(x[k])


def group_limits(s, y, g, alpha=0.10, beta=0.20, delta=0.05, n_tests=1):
    """Per-group limits: silent misses <= alpha and auto false alarms <= beta.

    delta is split over groups, both error types, and n_tests (e.g. number of findings).
    """
    s, y, g = map(np.asarray, (s, y, g))
    groups = pd.unique(g)
    d = delta / (2 * len(groups) * n_tests)
    out = {}
    for k in groups:
        m = g == k
        out[k] = Band(exact_tail_limit(s[m & (y == 1)], alpha, d),
                      -exact_tail_limit(-s[m & (y == 0)], beta, d))
    return out


def worst_group_band(limits):
    """One band that satisfies every group. Needs NO group label when it is used."""
    return Band(min(b.lower for b in limits.values()), max(b.upper for b in limits.values()))


def decide_by_group(limits, s, g):
    s, g = np.asarray(s, float), np.asarray(g)
    d = np.full(len(s), DEFER)
    for k, band in limits.items():
        d[g == k] = band.decide(s[g == k])
    return d


# ---------- statistics ----------
def bootstrap_diff(stat, n_boot=2000, seed=0, **arrays):
    """Percentile 95% CI for stat(**arrays), resampling patients within each group.

    `arrays` must include g. Decisions are fixed, so calibration error is not included.
    """
    rng = np.random.default_rng(seed)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    blocks = [np.flatnonzero(arrays["g"] == k) for k in pd.unique(arrays["g"])]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(z, len(z)) for z in blocks])
        vals[b] = stat(**{k: v[i] for k, v in arrays.items()})
    return float(stat(**arrays)), tuple(np.nanpercentile(vals, [2.5, 97.5]))


def group_gap(a, b, cut, column="rescue_rate"):
    """Statistic for bootstrap_diff: group a minus group b.

    column="rescue_rate" is primary endpoint 1; column="silent_miss" is primary endpoint 2.
    """
    def stat(s, d, y, g):
        e = silent_miss_vs_reference(s, d, y, g, cut)[column]
        return e[a] - e[b]
    return stat


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def positives_needed(p1, p2, power=0.80, alpha=0.05):
    """Sick patients per group to detect miss rates p1 vs p2 (two-sided z-test)."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))


def min_positives(alpha, delta):
    """Fewest sick patients for which exact_tail_limit can promise anything."""
    return int(np.ceil(np.log(delta) / np.log(1 - alpha)))


# ---------- synthetic data, for testing only ----------
def simulate(n, shift, prevalence=0.35, signal=1.8, seed=0):
    """Normal scores. `shift` moves a whole group's scores, leaving its AUROC unchanged."""
    rng = np.random.default_rng(seed)
    parts = []
    for k, dx in shift.items():
        y = (rng.random(n) < prevalence).astype(int)
        parts.append(pd.DataFrame({"s": rng.normal(dx + signal * y, 1), "y": y, "g": k}))
    return pd.concat(parts, ignore_index=True)


def compare_policies(cal, test, alpha=0.10, beta=0.20, delta=0.05, coverage=0.80,
                     sensitivity=0.80, n_tests=1):
    """Fit on `cal`, report on `test`. Both need columns s, y, g. Returns (table, details)."""
    cut = sensitivity_cut(cal.s, cal.y, sensitivity)
    limits = group_limits(cal.s, cal.y, cal.g, alpha, beta, delta, n_tests)
    decisions = {
        "no abstention": np.where(test.s < cut, NEG, POS),
        "group-blind": group_blind_band(cal.s, cut, coverage).decide(test.s),
        "worst-group band": worst_group_band(limits).decide(test.s),
        "group-specific bands": decide_by_group(limits, test.s, test.g),
    }
    table = pd.concat({k: group_metrics(d, test.y, test.g) for k, d in decisions.items()},
                      names=["policy"])
    return table, {"cut": cut, "limits": limits, "decisions": decisions}
