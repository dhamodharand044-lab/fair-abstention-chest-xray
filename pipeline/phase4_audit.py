"""Phase 4: who is still missed after abstention? No GPU, about 20 minutes with four processes.

    python phase4_audit.py          run slake_match.py and slake_confirm.py first

The four main tests follow rules.py, which was frozen before this ran. Everything else here is
marked as a repeat or as exploratory. Only summary numbers are printed and saved.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import rules as R
import settings as S
import variants as V
from fair_abstention import auroc, holm
from phase2_pilot import pilot_sample

EXTRA = 2000                            # resamples for everything exploratory
SHARES = [0, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50]
NAMES = {"sex": "Women minus men", "age": "65+ minus 18-39"}


def without(kind, t):
    """Which patients a planned repeat keeps."""
    if kind == "no SLAKE patients":
        note = json.loads((S.WORK / "slake_confirm.json").read_text())
        if not note["confirmed"]:
            return None
        gone = pd.read_csv(S.WORK / "slake_patients.csv", dtype={"patient_id": str}).patient_id
        return ~t.patient_id.isin(gone).to_numpy()
    if kind == "no quick-test patients":
        return ~t.image_id.isin(pilot_sample().image_id.astype(str)).to_numpy()
    return np.ones(len(t), bool)


def compare(job):
    """One comparison of two groups with the frozen method."""
    kind, pair, only, n = job
    d = V.load()
    keep = without(kind, d.t)
    if keep is None:
        return []
    _, a, b, cols = d.pair(pair)
    if kind == "no pneumothorax":
        cols = slice(0, 3)
    if only is not None:
        cols = [only]
    s, y = d.s[keep][:, cols], d.y[keep][:, cols]
    a, b = a[keep], b[keep]
    r = R.compare(s, y, d.fold[keep], d.cell[keep], a, b, n)
    missed, decision = R.usual_rule(s, y, d.fold[keep])
    fw = R.finding_weights(y, a | b)
    x, z = V.both(missed, decision, y, a, b, fw)
    out = []
    for j, m in ((1, "silent_miss"), (2, "rescue"), (0, "before_referral")):
        out.append({"analysis": kind if only is None else V.FINDINGS[only], "pair": NAMES[pair],
                    "outcome": m, "patients": int(keep.sum()), "group_a": x[j], "group_b": z[j],
                    "sick_a": int(y[a].sum()), "sick_b": int(y[b].sum()), "resamples": n, **r[m]})
    return out


def by_group(d, missed, decision):
    """Counts and rates for every group and finding, with the numbers behind them."""
    rows = []
    cells = {f"{s}, {a}": (d.sex == i) & (d.age == j) for i, s in enumerate(("Women", "Men"))
             for j, a in enumerate(S.AGE_NAMES)}
    for name, g in {"All": np.ones(len(d.sex), bool), **d.groups(), **cells}.items():
        for f, finding in enumerate(V.FINDINGS):
            sick, well = g & d.y[:, f], g & ~d.y[:, f]
            q = decision[:, f]
            silent, answered = (q[sick] == R.ABSENT).sum(), (q[sick] != R.REFER).sum()
            rows.append({
                "group": name, "finding": finding, "patients": g.sum(), "sick": sick.sum(),
                "auroc": auroc(d.s[g, f], d.y[g, f]), "mean_score_sick": d.s[sick, f].mean(),
                "mean_score_healthy": d.s[well, f].mean(),
                "missed_before": missed[sick, f].sum(), "silent_misses": silent,
                "miss_rate_before": missed[sick, f].mean(), "silent_miss_rate": silent / sick.sum(),
                "rescue_rate": 1 - silent / missed[sick, f].sum() if missed[sick, f].any() else np.nan,
                "miss_rate_when_answered": silent / answered if answered else np.nan,
                "referred": (q[g] == R.REFER).mean(), "referred_sick": (q[sick] == R.REFER).mean(),
                "referred_healthy": (q[well] == R.REFER).mean(),
                "false_alarms": (q[well] == R.PRESENT).mean()})
    return pd.DataFrame(rows)


def group_ranges(_):
    """Combined rates of each group with their own 95% intervals. Exploratory."""
    d, out = V.load(), []
    for pair in NAMES:
        _, a, b, cols = d.pair(pair)
        s, y = d.s[:, cols], d.y[:, cols]
        fw = R.finding_weights(y, a | b)
        real = np.array(V.both(*R.usual_rule(s, y, d.fold), y, a, b, fw))
        draws = np.array([V.both(*R.usual_rule(s[r], y[r], d.fold[r]), y[r], a[r], b[r], fw)
                          for r in R.resamples(d.cell, d.fold, EXTRA, S.SEED + 1)])
        for i, g in enumerate(("Women", "Men") if pair == "sex" else ("65+", "18-39")):
            for j, m in enumerate(("before_referral", "silent_miss", "rescue")):
                low, high = V.interval(draws[:, i, j])
                out.append({"pair": NAMES[pair], "group": g, "outcome": m, "rate": real[i, j],
                            "low": low, "high": high})
    return out


def curves(d):
    """Silent misses and rescue against the share referred. Exploratory."""
    rows = []
    for share in SHARES:
        for pair in NAMES:
            _, a, b, cols = d.pair(pair)
            s, y = d.s[:, cols], d.y[:, cols]
            m, q = V.decide(s, y, d.fold, share=share)
            for g, (m0, m1, r) in zip(("a", "b"), V.both(m, q, y, a, b,
                                                         R.finding_weights(y, a | b))):
                rows.append({"pair": NAMES[pair], "group": g, "referred_target": share,
                             "referred": (q == R.REFER).mean(), "miss_rate_before": m0,
                             "silent_miss_rate": m1, "rescue_rate": r})
    return pd.DataFrame(rows)


def main():
    note = json.loads((S.WORK / "slake_confirm.json").read_text())
    jobs = [("main", "sex", None, R.RESAMPLES), ("main", "age", None, R.RESAMPLES),
            ("no pneumothorax", "sex", None, R.RESAMPLES)]
    jobs += [(k, p, None, R.RESAMPLES) for k in ("no SLAKE patients", "no quick-test patients")
             for p in NAMES]
    jobs += [("one finding", p, f, EXTRA) for p in NAMES for f in range(4 if p == "sex" else 3)]
    with ProcessPoolExecutor(4) as pool:
        ranges = pool.submit(group_ranges, None)
        rows = []
        for job, r in zip(jobs, pool.map(compare, jobs)):
            print("done:", *job, flush=True)
            rows += r
        ranges = ranges.result()
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for kind in ("main", "no SLAKE patients", "no quick-test patients"):
        i = t.index[(t.analysis == kind) & (t.outcome != "before_referral")]
        if len(i):                                       # a test without a p-value counts as 1
            t.loc[i, "p_holm"] = holm(t.loc[i, "p"].fillna(1))
    # the repeat without pneumothorax changes tests 1 and 2 only; tests 3 and 4 never had it
    i = t.index[(t.analysis == "no pneumothorax") & (t.outcome != "before_referral")]
    j = t.index[(t.analysis == "main") & (t.pair == NAMES["age"]) & (t.outcome != "before_referral")]
    t.loc[i, "p_holm"] = holm(t.loc[[*i, *j], "p"].fillna(1))[:2]
    t.to_csv(S.WORK / "phase4_tests.csv", index=False)

    d = V.load()
    missed, decision = R.usual_rule(d.s, d.y, d.fold)
    table = by_group(d, missed, decision)
    table.to_csv(S.WORK / "phase4_groups.csv", index=False)
    pd.DataFrame(ranges).to_csv(S.WORK / "phase4_ranges.csv", index=False)
    curves(d).to_csv(S.WORK / "phase4_curves.csv", index=False)
    work = pd.DataFrame([{"group": k, "patients": int(g.sum()),
                          "referred_for_at_least_one": R.workload(decision[g])[0],
                          "referrals_per_patient": R.workload(decision[g])[1]}
                         for k, g in {"All": d.sex >= 0, **d.groups()}.items()])
    work.to_csv(S.WORK / "phase4_workload.csv", index=False)

    bins = {}                                            # score spread of the sick, for a figure
    for f, finding in enumerate(V.FINDINGS):
        edges = np.linspace(*np.quantile(d.s[:, f], [.001, .999]), 25)
        bins[finding] = {"edges": edges.tolist(), **{
            k: {"sick": np.histogram(d.s[g & d.y[:, f], f], edges)[0].tolist(),
                "healthy": np.histogram(d.s[g & ~d.y[:, f], f], edges)[0].tolist()}
            for k, g in d.groups().items()}}
    (S.WORK / "phase4_scores_by_group.json").write_text(json.dumps(bins))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("SLAKE:", json.dumps(note), t.round(4).to_string(), pd.DataFrame(ranges).round(4)
          .to_string(), work.round(4).to_string(), sep="\n\n")
    print("\nRESULT: phase 4 done")


if __name__ == "__main__":
    main()
