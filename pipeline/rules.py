"""The frozen rules of phases 4 and 6: cut-offs, referrals, combined outcomes and tests.

implementation-pipeline.md says the same in words (phases 4 and 6). Fixed before any result by sex or age.

    S  scores, patients x findings       Y  True where the finding is present
    fold  0 to 4, fixed in phase 1       w  weight of a patient (1 in the main tests)
"""
import numpy as np
from scipy.stats import beta

from fair_abstention import Band, exact_tail_limit

SENSITIVITY, REFERRED = 0.80, 0.20
RESAMPLES, FOLDS = 10_000, 5
SAFE, FALSE_ALARMS = 0.10, 0.20         # allowed in each group (phase 6)
ABSENT, PRESENT, REFER = 0, 1, -1


# ---------- the usual rule ----------
def cut_off(sick):
    """Highest sick patient's score that still leaves at least 80% of the sick at or above it.
    A score equal to the cut-off counts as caught, so tied patients are treated alike."""
    allowed = int(np.floor((1 - SENSITIVITY) * len(sick) + 1e-9))
    return np.partition(sick, allowed)[allowed]


def half_width(s, cut, w=None, share=REFERRED):
    """Smallest distance from the cut-off that holds at least `share` of all patients.
    Everyone at exactly that distance is referred, so ties can lift the share a little."""
    d = np.abs(s - cut)
    if w is None:
        k = max(int(np.ceil(share * len(d) - 1e-9)) - 1, 0)
        return np.partition(d, k)[k]
    order = np.argsort(d)
    total = np.cumsum(w[order])
    return d[order][np.searchsorted(total, share * total[-1] * (1 - 1e-12))]


def usual_rule(S, Y, fold, w=None):
    """Set on four folds, applied to the fifth. Returns (missed without referral, decision)."""
    missed, decision = np.zeros(S.shape, bool), np.full(S.shape, PRESENT, np.int8)
    for k in range(FOLDS):
        out = fold == k
        train = ~out
        for f in range(S.shape[1]):
            s, held = S[train, f], S[out, f]
            cut = cut_off(s[Y[train, f]])
            near = np.abs(held - cut) <= half_width(s, cut, None if w is None else w[train])
            missed[out, f] = held < cut
            decision[out, f] = np.where(near, REFER, np.where(held < cut, ABSENT, PRESENT))
    return missed, decision


# ---------- combined outcomes ----------
def finding_weights(Y, both):
    """Share of each finding among the sick records of the two groups together. Worked out once
    on the real patients and then kept fixed, also in the resamples."""
    n = Y[both].sum(axis=0)
    return n / n.sum()


def outcomes(missed, decision, Y, group, fw):
    """For one group: combined miss rate before referral, silent miss rate and rescue rate.
    Rescue is worked out from the combined misses. It is not an average of rescue rates."""
    sick = Y[group]
    n = sick.sum(axis=0)
    if (n == 0).any():
        return np.nan, np.nan, np.nan
    before = (fw * (missed[group] & sick).sum(axis=0) / n).sum()
    silent = (fw * ((decision[group] == ABSENT) & sick).sum(axis=0) / n).sum()
    return before, silent, 1 - silent / before if before > 0 else np.nan


def gaps(S, Y, fold, a, b, fw, w=None):
    """Group a minus group b: silent miss gap, rescue gap, gap before referral."""
    missed, decision = usual_rule(S, Y, fold, w)
    x, y = (outcomes(missed, decision, Y, g, fw) for g in (a, b))
    return np.array([x[1] - y[1], x[2] - y[2], x[0] - y[0]])


# ---------- uncertainty ----------
def resamples(cell, fold, n, seed):
    """Whole patients, drawn with replacement inside each sex x age x fold cell."""
    rng = np.random.default_rng(seed)
    key = np.unique(np.column_stack([cell, fold]), axis=0, return_inverse=True)[1].ravel()
    blocks = [np.flatnonzero(key == k) for k in range(key.max() + 1)]
    for _ in range(n):
        yield np.concatenate([rng.choice(b, len(b)) for b in blocks])


def two_sided_p(draws):
    """Twice the smaller share of resampled gaps on either side of zero, never exactly 0."""
    n = len(draws)
    return min(1.0, 2 * min((draws <= 0).sum() + 1, (draws >= 0).sum() + 1) / (n + 1))


def compare(S, Y, fold, cell, a, b, n=RESAMPLES, seed=20261225, w=None):
    """Gaps with intervals and p-values. Every resample sets its own cut-offs and referrals."""
    fw = finding_weights(Y, a | b)
    point, draws = gaps(S, Y, fold, a, b, fw, w), np.empty((n, 3))
    for i, r in enumerate(resamples(cell, fold, n, seed)):
        draws[i] = gaps(S[r], Y[r], fold[r], a[r], b[r], fw, None if w is None else w[r])
    out = {}
    for j, name in enumerate(("silent_miss", "rescue", "before_referral")):
        d = draws[np.isfinite(draws[:, j]), j]
        lost = 1 - len(d) / n
        if not np.isfinite(point[j]) or lost > 0.01:
            out[name] = {"gap": point[j], "undefined_share": lost, "p": np.nan}
            continue
        out[name] = {"gap": point[j], "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5),
                     "low_4_tests": np.percentile(d, 0.625),       # 98.75%: all four hold at once
                     "high_4_tests": np.percentile(d, 99.375),
                     "p": two_sided_p(d), "undefined_share": lost}
    return out


# ---------- phase 6 ----------
def safe_rule(S, Y, fold, groups):
    """The worst-group band and the usual rule with the same number of referrals.

    groups[f] lists the patient groups (masks) that finding f protects. The 5% risk is shared
    over every group, finding and error type. Returns (band decisions, equal-referral decisions).
    """
    risk = 0.05 / (2 * sum(len(g) for g in groups))
    band, equal = (np.full(S.shape, PRESENT, np.int8) for _ in range(2))
    for k in range(FOLDS):
        out = fold == k
        train = ~out
        for f, masks in enumerate(groups):
            s, y, held = S[train, f], Y[train, f], S[out, f]
            low = min(exact_tail_limit(s[y & g[train]], SAFE, risk) for g in masks)
            high = max(-exact_tail_limit(-s[~y & g[train]], FALSE_ALARMS, risk) for g in masks)
            rule = Band(low, high)
            band[out, f] = rule.decide(held)
            share = (rule.decide(s) == REFER).mean()
            cut = cut_off(s[y])
            near = np.abs(held - cut) <= half_width(s, cut, share=share) if share else False
            equal[out, f] = np.where(near, REFER, np.where(held < cut, ABSENT, PRESENT))
    return band, equal


def worst_off(decision, Y, groups, fw):
    """Highest combined silent miss rate among the groups."""
    return max(outcomes(decision == ABSENT, decision, Y, g, fw)[1] for g in groups)


def upper_bound(misses, sick, tests):
    """Exact one-sided upper limit for a miss rate. All `tests` limits hold together at 95%."""
    return 1.0 if misses >= sick else float(beta.ppf(1 - 0.05 / tests, misses + 1, sick - misses))


def lower_bound(misses, sick, tests):
    return 0.0 if misses == 0 else float(beta.ppf(0.05 / tests, misses, sick - misses + 1))


def safety(misses, sick, tests):
    """shown: at or below 10% with confidence. broken: above 10% with confidence."""
    if upper_bound(misses, sick, tests) <= SAFE:
        return "shown"
    return "broken" if lower_bound(misses, sick, tests) > SAFE else "not shown"


def workload(decision):
    """Share of patients referred for at least one finding, and referrals per patient."""
    r = decision == REFER
    return float(r.any(axis=1).mean()), float(r.sum(axis=1).mean())
