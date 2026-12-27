"""Shared pieces of phases 4 to 6: loading the scores, and changed versions of the usual rule.

The frozen rule and tests are in rules.py. With no change asked for, `decide` gives exactly
what rules.usual_rule gives; a test checks this.
"""
import numpy as np
import pandas as pd

import rules as R
import settings as S

FINDINGS = list(S.NIH_FINDINGS)                          # pneumothorax is the last one
AGE_FINDINGS = [f for f in FINDINGS if f != "Pneumothorax"]


class Study:
    """Patients in rows. s: mean score, one: first wording, rating, spread: over the wordings."""

    def __init__(self, t):
        words = np.stack([t[[f"{f}|{i}" for i in range(len(S.PROMPTS))]].to_numpy(float)
                          for f in FINDINGS], axis=1)
        self.t, self.s = t.reset_index(drop=True), words.mean(axis=2)
        self.one, self.spread = words[:, :, 0], words.std(axis=2)
        self.rating = t[[f"{f}|rating" for f in FINDINGS]].to_numpy(float)
        self.y = t[FINDINGS].to_numpy() == 1
        self.fold = t.fold.to_numpy()
        self.sex = (t.sex == "Male").to_numpy().astype(int)                    # 0 women, 1 men
        self.age = t.age_group.map(S.AGE_NAMES.index).to_numpy()               # 0, 1, 2
        self.cell = self.sex * 3 + self.age
        others = t.n_labels.to_numpy()[:, None] - self.y
        self.kind = 3 * (t["view"] == "AP").to_numpy()[:, None] + np.clip(others, 0, 2)
        self.w = t.weight.to_numpy(float) if "weight" in t else None

    def pair(self, name):
        """(groups to align, group a, group b, columns): the gap is a minus b."""
        if name == "sex":
            return self.sex, self.sex == 0, self.sex == 1, slice(0, 4)
        return self.age, self.age == 2, self.age == 0, slice(0, 3)

    def groups(self):
        return {"Women": self.sex == 0, "Men": self.sex == 1,
                **{a: self.age == i for i, a in enumerate(S.AGE_NAMES)}}


def load(model=S.MAIN_MODEL):
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str, "patient_id": str})
    raw = pd.read_csv(S.WORK / f"scores_{model}_nih.csv", dtype={"image_id": str})
    m = t.merge(raw, on="image_id", validate="one_to_one")
    if model == S.MAIN_MODEL:
        assert len(m) == len(t), "a study patient has no score"
    else:                                                # all sick patients, some of the others
        sick, whole = m[FINDINGS].max(axis=1) == 1, t[FINDINGS].max(axis=1) == 1
        assert sick.sum() == whole.sum()
        m["weight"] = np.where(sick, 1.0, (~whole).sum() / (~sick).sum())
    return Study(m)


def nearest(d, share, w=None):
    """The distance that holds at least `share` of the patients."""
    return R.half_width(d, 0.0, w, share)


def decide(s, y, fold, w=None, share=R.REFERRED, groups=None, how=None, doubt=None):
    """The usual rule with one change.

    how="shift"  every group's scores are moved so that its sick patients have the same mean
    how="own"    every group has its own cut-off; one referral width for everybody
    doubt        refer the patients with the largest `doubt` instead of those near the cut-off
    Everything is worked out on the four training folds.
    """
    missed, decision = np.zeros(s.shape, bool), np.full(s.shape, R.PRESENT, np.int8)
    for k in range(R.FOLDS):
        out = fold == k
        tr = ~out
        for f in range(s.shape[1]):
            x, sick = s[:, f], tr & y[:, f]
            if how == "shift":
                x = x - np.array([x[sick & (groups == g)].mean()
                                  for g in range(groups.max() + 1)])[groups]
            if how == "own":
                cut = np.array([R.cut_off(x[sick & (groups == g)])
                                for g in range(groups.max() + 1)])[groups]
            else:
                cut = np.full(len(x), R.cut_off(x[sick]))
            d = np.abs(x - cut) if doubt is None else doubt[:, f].max() - doubt[:, f]
            low = x < cut
            near = d <= nearest(d[tr], share, None if w is None else w[tr]) if share else d < 0
            missed[out, f] = low[out]
            decision[out, f] = np.where(near, R.REFER, np.where(low, R.ABSENT, R.PRESENT))[out]
    return missed, decision


def same_mix(missed, decision, y, kind, a, b, fw):
    """Outcomes of both groups after giving their sick patients the same mix of X-ray kinds
    (bedside or standing, and 0, 1 or 2+ other findings): the mix of both groups together.
    Kinds that one group does not have are left out for both."""
    rates = np.zeros((2, 2))
    for f, weight in enumerate(fw):
        sick = [g & y[:, f] for g in (a, b)]
        n = np.array([np.bincount(kind[g, f], minlength=6) for g in sick], float)
        mix = n.sum(axis=0) * (n > 0).all(axis=0)
        for i, g in enumerate(sick):
            for j, bad in enumerate((missed[:, f], decision[:, f] == R.ABSENT)):
                r = np.bincount(kind[g, f], bad[g], 6) / np.maximum(n[i], 1)
                rates[i, j] += weight * (r * mix).sum() / mix.sum()
    return [(m0, m1, 1 - m1 / m0 if m0 > 0 else np.nan) for m0, m1 in rates]


def both(missed, decision, y, a, b, fw):
    return [R.outcomes(missed, decision, y, g, fw) for g in (a, b)]


def as_gaps(two):
    """Silent miss gap, rescue gap and gap before referral, from the outcomes of two groups."""
    (a0, a1, a2), (b0, b1, b2) = two
    return [a1 - b1, a2 - b2, a0 - b0]


def interval(draws):
    d = draws[np.isfinite(draws)]
    return (np.nan, np.nan) if len(d) < 0.99 * len(draws) else tuple(np.percentile(d, [2.5, 97.5]))
