"""Phase 7, added after parts A and B were seen: is it the groups, or the two limits? No GPU.

    python phase7_posthoc.py        about 3 minutes; one process, so it can run beside the 16-bit run

Our band beat the usual rule with equal referrals on RSNA and TAIX-Ray, but not on NIH. A band has
two limits and the usual rule has one width, so that comparison mixes two things. Here our band is
set against a "pooled band": the same two limits (10% silent misses, 20% false alarms) made from
all patients together, ignoring groups. Not planned beforehand, so exploratory.
"""
import json

import numpy as np
import pandas as pd

import phase7_labels as L
import phase7_transfer as X
import rules as R
import settings as S
import variants as V
from fair_abstention import Band
from phase6_correct import quick_limit

DRAWS = 1000


def limits(s, sick, well, masks, pairs):
    risk = 0.05 / (2 * pairs)
    return Band(min(quick_limit(s[sick & g], R.SAFE, risk) for g in masks),
                max(-quick_limit(-s[well & g], R.FALSE_ALARMS, risk) for g in masks))


def rules(s, sick, well, fold, masks):
    """Our band, the pooled band and equal referrals, on five folds. masks: one list per finding."""
    out = {k: np.empty(s.shape, np.int8) for k in ("ours", "pooled", "equal")}
    pairs, one = sum(map(len, masks)), [np.ones(len(s), bool)]
    for k in range(R.FOLDS):
        held, tr = fold == k, fold != k
        for f in range(s.shape[1]):
            x, y, h, z = s[tr, f], sick[tr, f], well[tr, f], s[held, f]
            ours = limits(x, y, h, [g[tr] for g in masks[f]], pairs)
            out["ours"][held, f] = ours.decide(z)
            out["pooled"][held, f] = limits(x, y, h, [g[tr] for g in one], s.shape[1]).decide(z)
            cut = R.cut_off(x[y])
            out["equal"][held, f] = X.usual(z, cut, R.half_width(
                x, cut, share=(ours.decide(x) == R.REFER).mean()))
    return out


def numbers(q, sick, well, groups, cols):
    """Worst-off silent miss rate, referred per finding and mean false alarm rate."""
    y = sick[:, cols]
    return [R.worst_off(q[:, cols], y, groups, y.sum(axis=0) / y.sum()), (q == R.REFER).mean(),
            np.mean([(q[well[:, f], f] == R.PRESENT).mean() for f in range(q.shape[1])])]


def shown(q, sick, masks):
    tests = sum(map(len, masks))
    return sum(R.safety(int((q[g & sick[:, f], f] == R.ABSENT).sum()), int((g & sick[:, f]).sum()),
                        tests) == "shown" for f, m in enumerate(masks) for g in m), tests


def study(name, s, sick, well, fold, cell, groups, masks, cols, fixed=None):
    decide = fixed or rules
    q = decide(s, sick, well, fold, masks)
    real = {k: numbers(v, sick, well, groups, cols) for k, v in q.items()}
    draws = []
    for r in R.resamples(cell, fold, DRAWS, S.SEED + 80):
        a = decide(s[r], sick[r], well[r], fold[r], [[g[r] for g in m] for m in masks])
        draws.append([numbers(v, sick[r], well[r], [g[r] for g in groups], cols)
                      for v in a.values()])
    d, rows = np.array(draws), []
    for i, (k, v) in enumerate(q.items()):
        n, tests = shown(v, sick, masks)
        row = {"study": name, "rule": k, "pairs_shown": n, "pairs": tests}
        for j, m in enumerate(("worst_off", "referred", "false_alarms")):
            low, high = V.interval(d[:, 0, j] - d[:, i, j])
            row |= {m: real[k][j], f"ours_minus_this_{m}": real["ours"][j] - real[k][j],
                    f"{m}_low": low, f"{m}_high": high}
        rows.append(row)
    return rows


def main():
    rows, d = [], V.load()
    five = list(d.groups().values())
    rows += study("NIH", d.s, d.y, ~d.y, d.fold, d.cell, five, [five, five, five, five[:2]], [0, 1, 2])
    _, s, y, fold, cell, g = L.load()
    y, g = y["radiologists"], list(g.values())
    rows += study("RSNA", s, y, ~y, fold, cell, g, [g], [0])
    e, two = X.load(), [0, 1]
    data = (e.s[:, two], e.sick[:, two], e.well[:, two], e.fold, e.cell, e.masks, [e.masks] * 2, two)
    rows += study("TAIX-Ray, full local", *data)

    # the same three rules made from all NIH patients and used unchanged in the second hospital
    frozen = json.loads((S.WORK / "phase7_frozen_rule.json").read_text())["rule"]
    everyone = [np.ones(len(d.s), bool)]
    pooled = [limits(d.s[:, f], d.y[:, f], ~d.y[:, f], everyone, 4) for f in two]

    def unchanged(s, *_):
        q = {k: np.empty(s.shape, np.int8) for k in ("ours", "pooled", "equal")}
        for f in two:
            v, x = frozen[X.FINDINGS[f]], s[:, f]
            q["ours"][:, f] = Band(v["band_low"], v["band_high"]).decide(x)
            q["pooled"][:, f] = pooled[f].decide(x)
            q["equal"][:, f] = X.usual(x, v["usual_cut_off"], R.half_width(
                x, v["usual_cut_off"], share=(q["ours"][:, f] == R.REFER).mean()))
        return q
    rows += study("TAIX-Ray, unchanged", *data, fixed=unchanged)
    t = pd.DataFrame(rows)
    t.to_csv(S.WORK / "phase7_posthoc.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t.round(4).to_string(), "\nRESULT: post hoc comparison done")


if __name__ == "__main__":
    main()
