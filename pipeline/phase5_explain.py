"""Phase 5: what do the gaps of phase 4 depend on? No GPU, about 20 minutes.

    python phase5_explain.py        needs work/phase4_tests.csv

Every version below is compared with the usual rule on the same resamples of patients, so the
interval of a difference is exact about what they share. Fixed before phase 4 was seen; all of
it is exploratory. "Share explained" is given only for gaps with a corrected p-value below 0.05.

    A shift     move each group's scores until its sick patients have the same mean
    B own       a cut-off per group, one referral width
    C same mix  same mix of bedside views and number of other findings among the sick
    D one       first wording only          rating   the 1 to 5 answer
      spread    refer where the five wordings disagree most
    E qwen      Qwen3-VL on its weighted sample, and MedGemma on the same patients
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import rules as R
import settings as S
import variants as V
from phase4_audit import NAMES

RESAMPLES = 2000
OUTCOMES = ("silent_miss", "rescue", "before_referral")


def medgemma(d, pair, r, fw):
    groups, a, b, cols = d.pair(pair)
    s, y, fold, groups, a, b = d.s[r][:, cols], d.y[r][:, cols], d.fold[r], groups[r], a[r], b[r]
    two = lambda x: V.as_gaps(V.both(*x, y, a, b, fw))
    usual = R.usual_rule(s, y, fold)
    return {"usual": two(usual),
            "A shift": two(V.decide(s, y, fold, groups=groups, how="shift")),
            "B own": two(V.decide(s, y, fold, groups=groups, how="own")),
            "C same mix": V.as_gaps(V.same_mix(*usual, y, d.kind[r][:, cols], a, b, fw)),
            "D one": two(R.usual_rule(d.one[r][:, cols], y, fold)),
            "D rating": two(R.usual_rule(d.rating[r][:, cols], y, fold)),
            "D spread": two(V.decide(s, y, fold, doubt=d.spread[r][:, cols]))}


def two_models(d, pair, r, fw):
    q, m = d
    _, a, b, cols = q.pair(pair)
    y, fold, w = q.y[r][:, cols], q.fold[r], q.w[r]
    return {k: V.as_gaps(V.both(*R.usual_rule(x.s[r][:, cols], y, fold, w), y, a[r], b[r], fw))
            for k, x in (("MedGemma, same patients", m), ("E qwen", q))}


def explain(job):
    which, pair = job
    if which == "medgemma":
        d = first = V.load()
        f = medgemma
    else:
        first, m = V.load("qwen"), V.load()
        row = pd.Series(np.arange(len(m.t)), m.t.image_id)
        m = V.Study(m.t.iloc[row[first.t.image_id]])
        d, f = (first, m), two_models
    _, a, b, cols = first.pair(pair)
    fw = R.finding_weights(first.y[:, cols], a | b)
    real = f(d, pair, np.arange(len(a)), fw)
    draws = {k: np.empty((RESAMPLES, 3)) for k in real}
    for i, r in enumerate(R.resamples(first.cell, first.fold, RESAMPLES, S.SEED + 2)):
        for k, v in f(d, pair, r, fw).items():
            draws[k][i] = v
    base, rows = next(iter(real)), []
    for k in real:
        for j, m in enumerate(OUTCOMES):
            x, u = draws[k][:, j], draws[base][:, j]
            low, high = V.interval(x)
            dlow, dhigh = V.interval(x - u)
            slow, shigh = V.interval(1 - x / np.where(u == 0, np.nan, u))
            rows.append({"pair": NAMES[pair], "version": k, "outcome": m, "gap": real[k][j],
                         "low": low, "high": high, "change": real[k][j] - real[base][j],
                         "change_low": dlow, "change_high": dhigh,
                         "share_explained": 1 - real[k][j] / real[base][j],
                         "share_low": slow, "share_high": shigh})
    return rows


def main():
    jobs = [(m, p) for m in ("medgemma", "qwen") for p in NAMES]
    with ProcessPoolExecutor(4) as pool:
        t = pd.DataFrame([r for rows in pool.map(explain, jobs) for r in rows])
    p4 = pd.read_csv(S.WORK / "phase4_tests.csv").query("analysis == 'main'")
    clear = {(r.pair, r.outcome) for r in p4.itertuples() if r.p_holm < 0.05}
    keep = [(r.pair, r.outcome) in clear and r.version[0] in "ABC" for r in t.itertuples()]
    t.loc[~np.array(keep), ["share_explained", "share_low", "share_high"]] = np.nan
    t.to_csv(S.WORK / "phase5_gaps.csv", index=False)

    d, rows = V.load(), []                               # how the sick patients' X-rays differ
    for name, g in d.groups().items():
        for f, finding in enumerate(V.FINDINGS):
            sick = g & d.y[:, f]
            k = d.kind[sick, f]
            rows.append({"group": name, "finding": finding, "sick": int(sick.sum()),
                         "bedside_view": (k >= 3).mean(), "no_other_finding": (k % 3 == 0).mean(),
                         "two_or_more_others": (k % 3 == 2).mean()})
    pd.DataFrame(rows).to_csv(S.WORK / "phase5_xray_mix.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t.round(4).to_string(), pd.DataFrame(rows).round(3).to_string(),
          f"clear gaps after correction: {sorted(clear) or 'none'}", sep="\n\n")
    print("\nRESULT: phase 5 done")


if __name__ == "__main__":
    main()
