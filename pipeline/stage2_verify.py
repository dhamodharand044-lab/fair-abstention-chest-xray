"""Second calculation of the main numbers of phases 4 and 6, written separately. No GPU.

    python stage2_verify.py         about 10 minutes, after phases 4 to 6

It reads the raw files itself and uses nothing from rules.py, variants.py or the phase scripts.
Rates must agree to 9 decimals. The intervals come from other random draws, so they may differ
a little; the largest difference is reported.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from math import ceil, exp, inf, lgamma, log

import numpy as np
import pandas as pd
from scipy.stats import binom

import settings as S

F = list(S.NIH_FINDINGS)
DRAWS = 2000


def read():
    a = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str})
    b = pd.read_csv(S.WORK / "scores_medgemma_nih.csv", dtype={"image_id": str})
    t = a.merge(b, on="image_id", how="left", validate="one_to_one")
    for f in F:
        t["s " + f] = sum(t[f"{f}|{i}"] for i in range(5)) / 5
    assert t["s " + F[0]].notna().all()
    return t


def judged(t, findings, share=20):
    """One row per sick record: finding, group columns, missed without referral, silent miss."""
    out = []
    for f in findings:
        s, y, fold = t["s " + f].to_numpy(), t[f].to_numpy() == 1, t.fold.to_numpy()
        for k in range(5):
            train, test = fold != k, (fold == k) & y
            sick = np.sort(s[train & y])
            # as high as possible with at least 80% of the sick at or above it
            i = len(sick) - ceil(len(sick) * 80 / 100)
            cut = sick[i]
            far = np.sort(np.abs(s[train] - cut))
            width = far[ceil(len(far) * share / 100) - 1]
            x = s[test]
            out.append(pd.DataFrame({
                "finding": f, "sex": t.sex.to_numpy()[test], "age_group": t.age_group.to_numpy()[test],
                "missed": x < cut, "silent": (x < cut) & (cut - x > width)}))
    return pd.concat(out)


def gaps(t, findings, column, a, b):
    r = judged(t, findings)
    r = r[r[column].isin([a, b])]
    weight = r.finding.value_counts() / len(r)
    m = r.groupby([column, "finding"])[["missed", "silent"]].mean()
    c = {g: m.loc[g].mul(weight, axis=0).sum() for g in (a, b)}
    rescue = {g: 1 - c[g].silent / c[g].missed for g in c}
    return c[a].silent, c[b].silent, rescue[a], rescue[b], weight


CASES = {"Women minus men": (F, "sex", "Female", "Male"),
         "65+ minus 18-39": (F[:3], "age_group", "65+", "18-39")}


def boot(job):
    name, seed = job
    t, (findings, column, a, b) = read(), CASES[name]
    weight = gaps(t, *CASES[name])[4]
    t = t[["sex", "age_group", "fold", *F, *("s " + f for f in F)]]
    rng, cells = np.random.default_rng(seed), [g for _, g in t.groupby(["sex", "age_group", "fold"])]
    out = []
    for _ in range(DRAWS // 2):
        new = pd.concat([g.iloc[rng.integers(len(g), size=len(g))] for g in cells])
        r = judged(new, findings)
        m = r[r[column].isin([a, b])].groupby([column, "finding"])[["missed", "silent"]].mean()
        c = {g: m.loc[g].mul(weight, axis=0).sum() for g in (a, b)}
        out.append((c[a].silent - c[b].silent,
                    c[b].silent / c[b].missed - c[a].silent / c[a].missed))
    return out


def upper(k, n, risk):
    """Miss rate at which seeing k or fewer has a chance of `risk`, by halving."""
    logs = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in range(k + 1)]
    low, high = k / n, 1.0
    for _ in range(60):
        p = (low + high) / 2
        chance = sum(exp(c + i * log(p) + (n - i) * log(1 - p)) for i, c in enumerate(logs))
        low, high = (p, high) if chance > risk else (low, p)
    return high


def our_band(t):
    """Silent misses of the worst-group band per group and finding, and referred patients."""
    groups = [("sex", "Female"), ("sex", "Male"), *(("age_group", a) for a in S.AGE_NAMES)]
    refer, rows, seen = np.zeros((len(t), 4), bool), [], {}

    def limit(values, rate):                            # highest safe limit, from the low end
        n, values = len(values), np.sort(values)
        if (n, rate) not in seen:
            k = 0
            while binom.cdf(k, n, rate) <= 0.05 / 34:
                k += 1
            seen[n, rate] = k - 1
        return values[seen[n, rate]] if seen[n, rate] >= 0 else -inf

    for f, finding in enumerate(F):
        s, y = t["s " + finding].to_numpy(), t[finding].to_numpy() == 1
        absent = np.zeros(len(t), bool)
        mine = [(c, g, (t[c] == g).to_numpy()) for c, g in groups[:5 if f < 3 else 2]]
        for k in range(5):
            train, test = t.fold.to_numpy() != k, t.fold.to_numpy() == k
            low = min(limit(s[train & y & m], .10) for *_, m in mine)
            high = max(-limit(-s[train & ~y & m], .20) for *_, m in mine)
            if low > high:
                low = high = (low + high) / 2
                absent |= test & (s < low)
                continue
            absent |= test & (s < low)
            refer[:, f] |= test & (s >= low) & (s <= high)
        for _, g, m in mine:
            n, bad = int((y & m).sum()), int((absent & y & m).sum())
            rows.append((finding, g, n, bad, upper(bad, n, 0.05 / 17)))
    return rows, refer


def main():
    t, notes = read(), {}
    p4 = pd.read_csv(S.WORK / "phase4_tests.csv").query("analysis == 'main'")
    worst = 0.0
    for name, case in CASES.items():
        x = gaps(t, *case)
        for m, i in (("silent_miss", 0), ("rescue", 2)):
            r = p4[(p4.pair == name) & (p4.outcome == m)].iloc[0]
            worst = max(worst, abs(r.group_a - x[i]), abs(r.group_b - x[i + 1]),
                        abs(r.gap - (x[i] - x[i + 1])))
    notes["phase4_largest_difference_in_rates"] = worst
    with ProcessPoolExecutor(4) as pool:
        jobs = [(n, seed) for n in CASES for seed in (71, 72)]
        parts = list(pool.map(boot, jobs))
    for j, name in enumerate(CASES):
        d = np.array(parts[2 * j] + parts[2 * j + 1])
        for i, m in enumerate(("silent_miss", "rescue")):
            r = p4[(p4.pair == name) & (p4.outcome == m)].iloc[0]
            low, high = np.percentile(d[:, i], [2.5, 97.5])
            side = min((d[:, i] <= 0).sum(), (d[:, i] >= 0).sum())
            notes[f"{name}, {m}"] = {"interval_main": [r.low, r.high], "interval_here": [low, high],
                                     "p_main": r.p, "p_here": min(1, 2 * (side + 1) / (len(d) + 1))}
    rows, refer = our_band(t)
    p6 = pd.read_csv(S.WORK / "phase6_pairs.csv")
    p6 = p6[p6.rule == "worst-group band (ours)"].reset_index(drop=True)
    same = [(r.finding, r.sick, r.silent_misses) == (f, n, k) and abs(r.upper_limit - u) < 1e-6
            for r, (f, _, n, k, u) in zip(p6.itertuples(), rows)]
    r6 = pd.read_csv(S.WORK / "phase6_rules.csv").set_index("rule").loc["worst-group band (ours)"]
    notes["phase6_pairs_that_agree"] = f"{sum(same)} of {len(p6)}"
    notes["phase6_referral_difference"] = max(
        abs(r6.referred_per_finding - refer.mean()),
        abs(r6.referred_for_at_least_one - refer.any(axis=1).mean()))
    ok = worst < 1e-9 and all(same) and len(p6) == 17 and notes["phase6_referral_difference"] < 1e-9
    notes["agrees"] = bool(ok)
    text = json.dumps(notes, indent=1, default=float)
    (S.WORK / "stage2_verify.json").write_text(text)
    print(text, "\nRESULT:", "both calculations agree" if ok else "THEY DIFFER, stop and look")


if __name__ == "__main__":
    main()
