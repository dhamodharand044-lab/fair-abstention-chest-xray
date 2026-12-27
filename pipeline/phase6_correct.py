"""Phase 6: does the worst-group band keep every group safe, and at what cost? No GPU.

    python phase6_correct.py        about 15 minutes

The method and the pass rules are frozen in rules.py. The 95% confidence of the safety verdicts
is approximate, because the results of five overlapping training sets are pooled.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import binom

import fair_abstention as F
import rules as R
import settings as S
import variants as V


@lru_cache(maxsize=None)
def place(n, alpha, delta):
    return int((binom.cdf(np.arange(n), n, alpha) <= delta).sum()) - 1


def quick_limit(x, alpha, delta):
    """Same as fair_abstention.exact_tail_limit (tested), but it remembers the binomial part."""
    k = place(len(x), alpha, delta) if len(x) else -1
    return -np.inf if k < 0 else float(np.partition(x, k)[k])


R.exact_tail_limit = quick_limit
RULES = ("no abstention", "usual rule, 20% referred", "usual rule, same referrals as ours",
         "band per patient group (needs sex and age)", "worst-group band (ours)")


def protected(d, r=slice(None)):
    g = [m[r] for m in d.groups().values()]
    return [g, g, g, g[:2]]                              # pneumothorax protects the two sexes


def bands(s, y, fold, groups, safe=R.SAFE, personal=False):
    """The band of rules.safe_rule for other targets, or with every patient's own limits."""
    risk = 0.05 / (2 * sum(len(g) for g in groups))
    out = np.full(s.shape, R.PRESENT, np.int8)
    for k in range(R.FOLDS):
        held, tr = fold == k, fold != k
        for f, masks in enumerate(groups):
            x, sick = s[:, f], y[:, f]
            low = np.array([quick_limit(x[tr & sick & g], safe, risk) for g in masks])
            high = np.array([-quick_limit(-x[tr & ~sick & g], R.FALSE_ALARMS, risk) for g in masks])
            if not personal:
                out[held, f] = F.Band(low.min(), high.max()).decide(x[held])
                continue
            inside = np.array(masks)                     # the strictest of the patient's own groups
            lo = np.where(inside, low[:, None], np.inf).min(axis=0)
            hi = np.where(inside, high[:, None], -np.inf).max(axis=0)
            lo, hi = np.where(lo > hi, (lo + hi) / 2, lo), np.where(lo > hi, (lo + hi) / 2, hi)
            out[held, f] = np.where(x < lo, R.ABSENT, np.where(x > hi, R.PRESENT, R.REFER))[held]
    return out


def verdicts(d, decision, groups, names, rule, safe=R.SAFE):
    tests, rows = sum(len(g) for g in groups), []
    for f, masks in enumerate(groups):
        for name, g in zip(names, masks):
            sick, well = g & d.y[:, f], g & ~d.y[:, f]
            miss = int((decision[sick, f] == R.ABSENT).sum())
            alarm = int((decision[well, f] == R.PRESENT).sum())
            up, down = R.upper_bound(miss, sick.sum(), tests), R.lower_bound(miss, sick.sum(), tests)
            rows.append({"rule": rule, "finding": V.FINDINGS[f], "group": name,
                         "sick": int(sick.sum()), "silent_misses": miss,
                         "silent_miss_rate": miss / sick.sum(), "upper_limit": up,
                         "verdict": "shown" if up <= safe else "broken" if down > safe
                         else "not shown",
                         "false_alarm_rate": alarm / well.sum(),
                         "false_alarm_upper_limit": R.upper_bound(alarm, well.sum(), tests),
                         "referred": (decision[g, f] == R.REFER).mean()})
    return rows


def draws(seed):
    """Worst-off group's silent miss rate under our band and under equal referrals."""
    d = V.load()
    fw, out = R.finding_weights(d.y[:, :3], d.sex >= 0), []
    for r in R.resamples(d.cell, d.fold, R.RESAMPLES // 4, S.SEED + seed):
        g = protected(d, r)
        band, equal = R.safe_rule(d.s[r], d.y[r], d.fold[r], g)
        out.append([*(R.worst_off(x[:, :3], d.y[r][:, :3], g[0], fw) for x in (band, equal)),
                    (band == R.REFER).mean(), R.workload(band)[0]])
    return out


def main():
    d = V.load()
    groups, names = protected(d), list(d.groups())
    missed, usual = R.usual_rule(d.s, d.y, d.fold)
    band, equal = R.safe_rule(d.s, d.y, d.fold, groups)
    assert (band == bands(d.s, d.y, d.fold, groups)).all()
    five = dict(zip(RULES, (np.where(missed, R.ABSENT, R.PRESENT), usual, equal,
                            bands(d.s, d.y, d.fold, groups, personal=True), band)))
    fw = R.finding_weights(d.y[:, :3], d.sex >= 0)
    rows, summary = [], []

    def add(rule, q, groups, names, safe=R.SAFE):
        v = verdicts(d, q, groups, names, rule, safe)
        rows.extend(v)
        rate = {k: R.outcomes(q[:, :3] == R.ABSENT, q[:, :3], d.y[:, :3], g, fw)[1]
                for k, g in d.groups().items()}
        summary.append({"rule": rule, **rate, "worst_off": max(rate.values()),
                        "pairs": len(v), "pairs_shown": sum(r["verdict"] == "shown" for r in v),
                        "pairs_broken": sum(r["verdict"] == "broken" for r in v),
                        "referred_per_finding": (q == R.REFER).mean(),
                        "referred_for_at_least_one": R.workload(q)[0],
                        "referrals_per_patient": R.workload(q)[1],
                        "false_alarms": np.mean([(q[~d.y[:, f], f] == R.PRESENT).mean()
                                                 for f in range(4)])})

    for rule, q in five.items():
        add(rule, q, groups, names)
    sexes, ages = [g[:2] for g in groups], [g[2:] for g in groups[:3]]
    add("exploratory: sex only", bands(d.s, d.y, d.fold, sexes), sexes, names[:2])
    # age alone never covers pneumothorax, so that finding keeps the band of the two sexes
    q = bands(d.s, d.y, d.fold, sexes)
    q[:, :3] = bands(d.s[:, :3], d.y[:, :3], d.fold, ages)
    add("exploratory: age only", q, ages, names[2:])
    add("exploratory: target 15%", bands(d.s, d.y, d.fold, groups, safe=.15), groups, names, .15)

    with ProcessPoolExecutor(4) as pool:
        x = np.array([r for part in pool.map(draws, range(10, 14)) for r in part])
    summary = pd.DataFrame(summary)
    ours, same = (summary[summary.rule == k].iloc[0] for k in (RULES[4], RULES[2]))
    low, high = V.interval(x[:, 0] - x[:, 1])
    verdict = {
        "rule_1_safety": {"pass": bool(ours.pairs_shown == 17), "pairs_shown": int(ours.pairs_shown),
                          "pairs_broken": int(ours.pairs_broken), "confidence": "about 95%"},
        "rule_2_cost": {"pass": bool(ours.referred_per_finding <= 0.30),
                        "referred_per_finding": ours.referred_per_finding,
                        "interval": V.interval(x[:, 2]),
                        "referred_for_at_least_one": ours.referred_for_at_least_one,
                        "interval_at_least_one": V.interval(x[:, 3])},
        "rule_3_better_than_equal_referrals": {
            "pass": bool(high < 0), "worst_off_ours": ours.worst_off,
            "worst_off_equal_referrals": same.worst_off,
            "difference": ours.worst_off - same.worst_off, "interval": [low, high]}}

    risk, final = 0.05 / 34, {}                          # one rule from all NIH patients, for phase 7
    for f, masks in enumerate(groups):
        s, y = d.s[:, f], d.y[:, f]
        cut = R.cut_off(s[y])
        final[V.FINDINGS[f]] = {
            "usual_cut_off": cut, "usual_half_width": R.half_width(s, cut),
            "band_low": min(quick_limit(s[y & g], R.SAFE, risk) for g in masks),
            "band_high": max(-quick_limit(-s[~y & g], R.FALSE_ALARMS, risk) for g in masks)}
    text = json.dumps(verdict, indent=1, default=float)
    (S.WORK / "phase6_verdict.json").write_text(text)
    (S.WORK / "phase6_final_rule.json").write_text(json.dumps(final, indent=1, default=float))
    pd.DataFrame(rows).to_csv(S.WORK / "phase6_pairs.csv", index=False)
    summary.to_csv(S.WORK / "phase6_rules.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(summary.round(4).to_string(), pd.DataFrame(rows).query("rule == @RULES[4]").round(4)
          .to_string(), text, json.dumps(final, default=float), sep="\n\n")
    print("\nRESULT: phase 6 done")


if __name__ == "__main__":
    main()
