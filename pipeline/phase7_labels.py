"""Phase 7, part B: do the results depend on NIH's software-read labels? No GPU, about 10 minutes.

    python phase7_labels.py

B1 The tests of phase 4 and the method of phase 6 on RSNA lung opacity, read by radiologists.
B2 The same patients and scores with NIH's nearest labels (infiltration, consolidation or
   pneumonia), and how often the two labels disagree in each group. They are related findings,
   not the same one, so this looks for uneven disagreement and does not grade NIH.
B3 Made-up label errors in one NIH group: how many would create or hide a gap?
All of it supports the main tests of phase 4; none of it replaces them.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import phase6_correct  # noqa: F401   (gives rules.py the quick version of the exact limit)
import rules as R
import settings as S
import variants as V
from fair_abstention import auroc, holm
from phase7_freeze import groups_of, rsna

PAIRS = {"Women minus men": ("Women", "Men"), "65+ minus 18-39": ("65+", "18-39")}
LABELS = {"radiologists": "Lung opacity", "NIH software": "nih_opacity"}
EXTRA, TIMES = 2000, 30
SHARES = [0, .02, .05, .10, .15, .20, .30, .40]


def load():
    t = rsna()
    g = groups_of(t)
    cell = g["Men"] * 3 + t.age_group.map(S.AGE_NAMES.index).to_numpy()
    y = {k: (t[c] == 1).to_numpy()[:, None] for k, c in LABELS.items()}
    return t, t.s.to_numpy()[:, None], y, t.fold.to_numpy(), cell, g


def main_test(job):
    label, pair = job
    _, s, y, fold, cell, g = load()
    a, b = (g[k] for k in PAIRS[pair])
    r = R.compare(s, y[label], fold, cell, a, b, R.RESAMPLES)
    missed, q = R.usual_rule(s, y[label], fold)
    x, z = V.both(missed, q, y[label], a, b, np.ones(1))
    return [{"label": label, "pair": pair, "outcome": m, "group_a": x[j], "group_b": z[j],
             "sick_a": int(y[label][a].sum()), "sick_b": int(y[label][b].sum()), **r[m]}
            for j, m in ((1, "silent_miss"), (2, "rescue"), (0, "before_referral"))]


def paired(_):
    """How much each gap changes when the label source changes, on the same resamples."""
    _, s, y, fold, cell, g = load()
    def both(r):
        return [[V.as_gaps(V.both(*R.usual_rule(s[r], y[k][r], fold[r]), y[k][r], g[a][r], g[b][r],
                                  np.ones(1))) for a, b in PAIRS.values()] for k in LABELS]
    real = np.array(both(np.arange(len(s))))
    d = np.array([both(r) for r in R.resamples(cell, fold, EXTRA, S.SEED + 40)])
    out = []
    for i, p in enumerate(PAIRS):
        for j, m in enumerate(("silent_miss", "rescue")):
            low, high = V.interval(d[:, 0, i, j] - d[:, 1, i, j])
            out.append({"pair": p, "outcome": m, "change": real[0, i, j] - real[1, i, j],
                        "low": low, "high": high})
    return out


def band_draws(seed):
    _, s, y, fold, cell, g = load()
    y, out = y["radiologists"], []
    for r in R.resamples(cell, fold, R.RESAMPLES // 4, S.SEED + seed):
        masks = [m[r] for m in g.values()]
        band, equal = R.safe_rule(s[r], y[r], fold[r], [masks])
        w = [R.worst_off(q, y[r], masks, np.ones(1)) for q in (band, equal)]
        out.append([w[0] - w[1], (band == R.REFER).mean()])
    return out


def disagreement(t, g, cell, fold):
    """Among X-rays the radiologists called opaque: share NIH did not label. Among the others:
    share NIH did label."""
    doctor, soft = (t[c].to_numpy() == 1 for c in LABELS.values())
    def rates(r):
        return np.array([[1 - soft[r][m[r] & doctor[r]].mean(), soft[r][m[r] & ~doctor[r]].mean()]
                         for m in g.values()])
    real, d = rates(np.arange(len(t))), np.array([
        rates(r) for r in R.resamples(cell, fold, EXTRA, S.SEED + 41)])
    rows, names = [], list(g)
    for j, m in enumerate(("opacity not labelled by NIH", "NIH label without opacity")):
        for i, k in enumerate(names):
            low, high = V.interval(d[:, i, j])
            rows.append({"measure": m, "group": k, "value": real[i, j], "low": low, "high": high})
        for p, (a, b) in PAIRS.items():
            a, b = names.index(a), names.index(b)
            low, high = V.interval(d[:, a, j] - d[:, b, j])
            rows.append({"measure": m, "group": p, "value": real[a, j] - real[b, j], "low": low,
                         "high": high})
    return rows


def spoil(job):
    """Mean gaps after adding label errors to one group. Two kinds:
    false labels    healthy patients labelled sick, until they are `share` of the group's sick
    lost hard cases this share of the group's sick patients below the cut-off lose their label
    """
    pair, which, kind, share = job
    d = V.load()
    _, a, b, cols = d.pair(pair)
    s, y0, target = d.s[:, cols], d.y[:, cols], a if which == "first" else b
    missed = R.usual_rule(s, y0, d.fold)[0]
    out = []
    for k in range(TIMES if share else 1):
        rng, y = np.random.default_rng(S.SEED + k), y0.copy()
        for f in range(y.shape[1]):
            if kind == "false labels":
                pool = np.flatnonzero(target & ~y0[:, f])
                n = round(share / (1 - share) * (target & y0[:, f]).sum())
            else:
                pool = np.flatnonzero(target & y0[:, f] & missed[:, f])
                n = round(share * len(pool))
            y[rng.choice(pool, n, replace=False), f] = kind == "false labels"
        fw = R.finding_weights(y, a | b)
        out.append(V.as_gaps(V.both(*R.usual_rule(s, y, d.fold), y, a, b, fw))[:2])
    m = np.mean(out, axis=0)
    names = {"sex": ("women", "men"), "age": ("65+", "18-39")}[pair]
    return {"pair": pair, "errors_in": names[which != "first"], "kind": kind, "share": share,
            "silent_miss_gap": m[0], "rescue_gap": m[1]}


def turning_points(rows):
    """Smallest share of errors at which the silent miss gap is clear, and where it changes sign.
    `clear` uses the standard error of the phase 4 test, so it is a guide and not a test."""
    p4 = pd.read_csv(S.WORK / "phase4_tests.csv").query(
        "analysis == 'main' and outcome == 'silent_miss'").set_index("pair")
    out = []
    for (pair, where, kind), x in pd.DataFrame(rows).groupby(["pair", "errors_in", "kind"]):
        r = p4.loc["Women minus men" if pair == "sex" else "65+ minus 18-39"]
        clear = 1.96 * (r.high - r.low) / 3.92
        x = x.sort_values("share")
        big = x[x.silent_miss_gap.abs() > clear].share
        flip = x[np.sign(x.silent_miss_gap) != np.sign(r.gap)].share
        out.append({"pair": pair, "errors_in": where, "kind": kind, "gap_now": r.gap,
                    "clear_if_over": clear, "clear_from_share": big.min() if len(big) else None,
                    "changes_sign_from_share": flip.min() if len(flip) else None})
    return out


def main():
    t, s, y, fold, cell, g = load()
    doctor = y["radiologists"]
    jobs = [(k, p) for k in LABELS for p in PAIRS]
    noise = [(p, w, k, x) for p in ("sex", "age") for w in ("first", "second")
             for k in ("false labels", "lost hard cases") for x in SHARES]
    with ProcessPoolExecutor(4) as pool:
        change = pool.submit(paired, None)
        tests = pd.DataFrame([r for part in pool.map(main_test, jobs) for r in part])
        x = np.array([r for part in pool.map(band_draws, range(50, 54)) for r in part])
        spoiled = list(pool.map(spoil, noise))
        change = change.result()
    tests["p_holm"] = np.nan
    for k in LABELS:
        i = tests.index[(tests.label == k) & (tests.outcome != "before_referral")]
        tests.loc[i, "p_holm"] = holm(tests.loc[i, "p"].fillna(1))

    missed, usual = R.usual_rule(s, doctor, fold)
    band, equal = R.safe_rule(s, doctor, fold, [list(g.values())])
    pairs, summary = [], []
    for name, q in (("no abstention", np.where(missed, R.ABSENT, R.PRESENT)), ("usual", usual),
                    ("equal", equal), ("band", band)):
        for k, m in g.items():
            sick, well = m & doctor[:, 0], m & ~doctor[:, 0]
            n, miss = int(sick.sum()), int((q[sick] == R.ABSENT).sum())
            pairs.append({"rule": name, "group": k, "sick": n, "silent_misses": miss,
                          "silent_miss_rate": miss / n, "upper_limit": R.upper_bound(miss, n, 5),
                          "verdict": R.safety(miss, n, 5),
                          "false_alarm_rate": (q[well] == R.PRESENT).mean(),
                          "referred": (q[m] == R.REFER).mean(),
                          "auroc": auroc(s[m, 0], doctor[m, 0])})
        five = pairs[-5:]
        summary.append({"rule": name, "worst_off": max(r["silent_miss_rate"] for r in five),
                        "pairs_shown": sum(r["verdict"] == "shown" for r in five),
                        "pairs_broken": sum(r["verdict"] == "broken" for r in five),
                        "referred": (q == R.REFER).mean()})
    low, high = V.interval(x[:, 0])
    verdict = {"rule_1_safety": {"pass": summary[3]["pairs_shown"] == 5,
                                 "pairs_shown": summary[3]["pairs_shown"]},
               "rule_2_cost": {"pass": bool(summary[3]["referred"] <= .30),
                               "referred": summary[3]["referred"], "interval": V.interval(x[:, 1])},
               "rule_3_better_than_equal_referrals": {
                   "pass": bool(high < 0), "difference": summary[3]["worst_off"]
                   - summary[2]["worst_off"], "interval": [low, high]},
               "auroc_radiologists": auroc(s[:, 0], doctor[:, 0]),
               "auroc_nih_labels": auroc(s[:, 0], y["NIH software"][:, 0]),
               "sick_radiologists": int(doctor.sum()), "sick_nih_labels": int(
                   y["NIH software"].sum())}
    out = {"tests": tests, "label_change": change, "pairs": pairs, "summary": summary,
           "disagreement": disagreement(t, g, cell, fold), "added_errors": spoiled,
           "turning_points": turning_points(spoiled)}
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for name, rows in out.items():
        x = pd.DataFrame(rows)
        x.to_csv(S.WORK / f"phase7b_{name}.csv", index=False)
        print(name, x.round(4).to_string(), "", sep="\n")
    text = json.dumps(verdict, indent=1, default=float)
    (S.WORK / "phase7b_verdict.json").write_text(text)
    print(text, "\nRESULT: phase 7 part B done")


if __name__ == "__main__":
    main()
