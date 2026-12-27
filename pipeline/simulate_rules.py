"""Try the frozen rules on made-up studies with our patient numbers. No real scores are used.

    python simulate_rules.py null 400      no gap: how often is one claimed by mistake?
    python simulate_rules.py gap 160       women score 0.3 lower and ages 65+ 0.4 lower
    python simulate_rules.py safe 60       the safety rule of phase 6

Patient numbers come from phase 1 and AUROC values from phase 3 (all patients together).
Four processes; `null 400` takes about 20 minutes.
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

import rules as R

AUROC = np.array([.921, .903, .812, .767])       # heart, effusion, atelectasis, pneumothorax
SHIFT = np.sqrt(2) * norm.ppf(AUROC)
SEX, AGE = [13532, 15792], [9072, 16296, 3956]
SICK_SEX = np.array([[412, 850, 770, 251], [298, 855, 1151, 182]])
SICK_AGE = np.array([[173, 351, 325, 116], [381, 1020, 1179, 247], [156, 334, 417, 70]])


def study(seed, women=0.0, old=0.0, young=0.0):
    """Normal scores with correlation 0.3 between findings."""
    rng, n = np.random.default_rng(seed), sum(SEX)
    sex, age = np.repeat([0, 1], SEX), rng.permutation(np.repeat([0, 1, 2], AGE))
    p = (SICK_SEX / np.array(SEX)[:, None])[sex] * (SICK_AGE / np.array(AGE)[:, None])[age] \
        / (SICK_SEX.sum(axis=0) / n)
    Y = rng.random((n, 4)) < p
    S = np.sqrt(.3) * rng.normal(size=(n, 1)) + np.sqrt(.7) * rng.normal(size=(n, 4)) + Y * SHIFT
    S[sex == 0] += women
    S[age == 2] += old
    S[age == 0] += young
    cell, fold = sex * 3 + age, np.empty(n, int)
    for c in range(6):
        i = rng.permutation(np.flatnonzero(cell == c))
        fold[i] = (np.arange(len(i)) + rng.integers(5)) % 5
    return S, Y, fold, cell, sex, age


def pairs(S, Y, sex, age):
    return (S, Y, sex == 0, sex == 1), (S[:, :3], Y[:, :3], age == 2, age == 0)


def four_tests(job):
    seed, n, shifts = job
    S, Y, fold, cell, sex, age = study(seed, **shifts)
    out = [R.compare(s, y, fold, cell, a, b, n, seed) for s, y, a, b in pairs(S, Y, sex, age)]
    return [[r[m][k] for k in ("gap", "low", "high", "p")]
            for r in out for m in ("silent_miss", "rescue")]


def true_gaps(job):
    S, Y, fold, _, sex, age = study(job[0], **job[1])
    return [g for s, y, a, b in pairs(S, Y, sex, age)
            for g in R.gaps(s, y, fold, a, b, R.finding_weights(y, a | b))[:2]]


def safe(job):
    S, Y, fold, _, sex, age = study(job[0], **job[1])
    five = [sex == 0, sex == 1, age == 0, age == 1, age == 2]
    groups = [five, five, five, five[:2]]
    band, _ = R.safe_rule(S, Y, fold, groups)
    says = [R.safety((band[g & Y[:, f], f] == R.ABSENT).sum(), (g & Y[:, f]).sum(), 17)
            for f, gs in enumerate(groups) for g in gs]
    usual = R.workload(R.usual_rule(S, Y, fold)[1])
    return says.count("shown") == 17, "broken" in says, R.workload(band)[1] / 4, \
        R.workload(band)[0], usual[1] / 4, usual[0]


def main():
    what, n = sys.argv[1], int(sys.argv[2])
    with Pool(4) as pool:
        if what == "safe":
            for shifts in ({}, {"young": -.4}, {"women": -.3}):
                r = np.mean(pool.map(safe, [(5000 + i, shifts) for i in range(n)]), axis=0)
                print(shifts or "no gap", dict(zip(
                    ("all_17_shown", "any_broken", "referred_per_finding", "patients_referred",
                     "usual_per_finding", "usual_patients"), r.round(3).tolist())))
            return
        shifts = {} if what == "null" else {"women": -.3, "old": -.4}
        truth = np.zeros(4) if what == "null" else \
            np.mean(pool.map(true_gaps, [(9000 + i, shifts) for i in range(min(2000, 12 * n))]), axis=0)
        r = np.array(pool.map(four_tests, [(1000 + i, 399, shifts) for i in range(n)]))
    for j, name in enumerate(("sex, silent miss", "sex, rescue", "age, silent miss", "age, rescue")):
        g, low, high, p = r[:, j].T
        print(f"{name}: true gap {truth[j]:+.3f}, p < 0.05 in {(p < .05).mean():.3f}, "
              f"interval holds the true gap in {((low <= truth[j]) & (truth[j] <= high)).mean():.3f}, "
              f"half width {((high - low) / 2).mean():.3f}")
    print(f"any of the four after Holm: {(r[:, :, 3].min(axis=1) < .0125).mean():.3f}")


if __name__ == "__main__":
    main()
