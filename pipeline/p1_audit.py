"""Checks for the revision of the paper. No GPU, no model run, no download.

    python p1_audit.py            every step, about 30 to 60 minutes; run again to carry on
    python p1_audit.py counts     only the steps named

It reads the saved scores and tables in work\\ and writes only summary tables to work\\p1\\.
Nothing that exists already is changed. Steps marked NEW were not planned before the results were
seen, so the paper must call them exploratory; the others repeat earlier calculations.

    integrity   one X-ray per adult, groups, folds, labels, thresholds in every fold, ties
    raw         label columns of the downloads: grades, readers, how RSNA's 29,684 became 11,661
    counts      positives, misses, referrals and false alarms for every rule, group and finding
    tests       the four main tests again, 10,000 resamples, same seed
    groups  NEW all five groups with intervals, over the same three findings
    policy  NEW rules at matched referrals or matched false alarms, random referral, and every
                rule made again inside each of 2,000 resamples of patients
    grade1  NEW questionable grades of TAIX-Ray counted as present
    labels  NEW RSNA: one fixed rule for both reference definitions
    errors  NEW labels lost at random, lost hard cases, false labels on high scores
    precision   4-bit against 16-bit on the same patients
    small   NEW small local samples: observed rate, and exact upper limit, at or below 10%
    prompts     exact prompt text, chat template, answer tokens, versions
"""
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

import numpy as np
import pandas as pd

import phase7_labels as L
import phase7_posthoc as P
import phase7_transfer as X
import rules as R
import settings as S
import variants as V
from fair_abstention import Band

DRAWS, PARTS, TIMES = 2000, 4, 30
OUT = "p1"
SETS = ("NIH", "RSNA", "TAIX-Ray local", "TAIX-Ray unchanged")
RANDOM = {"random referral, 20%": .20, "random referral, as band": None}


def save(name, rows):
    folder = S.WORK / OUT
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)


def note(name, d):
    folder = S.WORK / OUT
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")


# ---------- the rules ----------
class Data:
    """One dataset: scores, reference positive and negative, folds, groups, protected pairs."""

    def __init__(self, name):
        self.name = name
        if name == "NIH":
            d = V.load()
            self.s, self.y, self.h, self.fold, self.cell = d.s, d.y, ~d.y, d.fold, d.cell
            self.groups, self.findings = d.groups(), V.FINDINGS
            five = list(self.groups.values())
            self.masks, self.cols = [five, five, five, five[:2]], [0, 1, 2]
        elif name == "RSNA":
            _, self.s, y, self.fold, self.cell, self.groups = L.load()
            self.y, self.findings = y["radiologists"], ["Lung opacity"]
            self.h, self.masks, self.cols = ~self.y, [list(self.groups.values())], [0]
        else:
            e, two = X.load(), [0, 1]
            self.s, self.y, self.h = e.s[:, two], e.sick[:, two], e.well[:, two]
            self.fold, self.cell, self.groups = e.fold, e.cell, e.groups
            self.findings, self.masks, self.cols = X.FINDINGS[:2], [e.masks] * 2, two
        self.pairs = sum(map(len, self.masks))
        self.fw = R.finding_weights(self.y[:, self.cols], np.ones(len(self.y), bool))
        self.frozen = None
        if name.endswith("unchanged"):
            n = V.load()
            one = [np.ones(len(n.s), bool)]
            rule = json.loads((S.WORK / "phase7_frozen_rule.json").read_text())["rule"]
            self.frozen = [(rule[f]["usual_cut_off"], rule[f]["usual_half_width"],
                            Band(rule[f]["band_low"], rule[f]["band_high"]),
                            P.limits(n.s[:, i], n.y[:, i], ~n.y[:, i], one, 4))
                           for i, f in enumerate(self.findings)]


def alarm_width(healthy, cut, allowed):
    """Smallest width at which at most this share of the healthy lies above the referred range."""
    k = min(int(np.floor(allowed * len(healthy) + 1e-9)), len(healthy) - 1)
    return max(np.partition(healthy, len(healthy) - 1 - k)[len(healthy) - 1 - k] - cut, 0.0)


def apply(x, y, h, z, masks, pairs, findings, fixed):
    """Every rule made on x (with labels y, h) and used on z. `fixed` is the frozen NIH rule: then
    only the two comparison widths come from x, which is this hospital's own data."""
    one = [np.ones(len(x), bool)]
    if fixed is None:
        cut, band = R.cut_off(x[y]), P.limits(x, y, h, masks, pairs)
        width, pooled = R.half_width(x, cut), P.limits(x, y, h, one, findings)
    else:
        cut, width, band, pooled = fixed
    share = {k: (b.decide(x) == R.REFER).mean() for k, b in (("band", band), ("pooled", pooled))}
    q = {"no abstention": X.usual(z, cut, -1.0), "usual, 20%": X.usual(z, cut, width),
         "usual, 30%": X.usual(z, cut, R.half_width(x, cut, share=.30)),
         "pooled band": pooled.decide(z), "worst-group band": band.decide(z)}
    for k, b in (("pooled", pooled), ("band", band)):
        q[f"usual, referrals as {k}"] = X.usual(z, cut, R.half_width(x, cut, share=share[k]))
        q[f"usual, false alarms as {k}"] = X.usual(z, cut, alarm_width(
            x[h], cut, (b.decide(x[h]) == R.PRESENT).mean()))
    n = int((q["worst-group band"] == R.REFER).sum())       # looks at the tested scores
    q["usual, exactly as many as band"] = X.usual(z, cut, np.sort(np.abs(z - cut))[n - 1]) if n \
        else q["no abstention"]
    return q, share["band"]


def rules(d, r=None, rng=None):
    """Decisions of every rule on the patients r, all of them made again inside r."""
    r = np.arange(len(d.s)) if r is None else r
    s, y, h, fold = d.s[r], d.y[r], d.h[r], d.fold[r]
    out, nf = {}, s.shape[1]
    for f in range(nf):
        masks = [m[r] for m in d.masks[f]]
        for k in range(R.FOLDS if d.frozen is None else 1):
            held = fold == k if d.frozen is None else np.ones(len(r), bool)
            tr = ~held if d.frozen is None else held
            q, share = apply(s[tr, f], y[tr, f], h[tr, f], s[held, f], [m[tr] for m in masks],
                             d.pairs, nf, None if d.frozen is None else d.frozen[f])
            if rng is not None:
                for name, b in RANDOM.items():
                    pick = rng.random(held.sum()) < (share if b is None else b)
                    q[name] = np.where(pick, R.REFER, q["no abstention"])
            for name, v in q.items():
                out.setdefault(name, np.empty(s.shape, np.int8))[held, f] = v
    return out


def numbers(d, q, r=None):
    """worst group average, worst single pair, referred, for at least one, false alarms, pairs."""
    r = np.arange(len(d.s)) if r is None else r
    y, h, g = d.y[r], d.h[r], [m[r] for m in d.groups.values()]
    pair = [(q[m[r] & y[:, f], f] == R.ABSENT).mean() for f, x in enumerate(d.masks) for m in x]
    each = [R.outcomes(q[:, d.cols] == R.ABSENT, q[:, d.cols], y[:, d.cols], m, d.fw)[1] for m in g]
    return [max(each), max(pair), (q == R.REFER).mean(), R.workload(q)[0],
            np.mean([(q[h[:, f], f] == R.PRESENT).mean() for f in range(q.shape[1])]),
            np.mean([(q[y[:, f], f] == R.ABSENT).mean() for f in range(q.shape[1])]), *pair]


NAMES = ["worst group average", "worst single pair", "referred per finding",
         "referred for at least one", "false alarms", "silent misses, mean of findings"]


# ---------- steps ----------
def integrity(_):
    rows, inputs = [], {}
    for n in ("nih", "rsna", "taix"):
        t = pd.read_csv(S.WORK / f"{n}_study.csv", dtype={"image_id": str, "patient_id": str})
        again = pd.cut(t.age, S.AGE_BINS, labels=S.AGE_NAMES, right=False).astype(str)
        cells = t.groupby(["sex", "age_group", "fold"]).size().unstack()
        rows.append({"data": n, "patients": len(t), "unique_patients": t.patient_id.nunique(),
                     "unique_images": t.image_id.nunique(), "sexes": "/".join(sorted(t.sex.unique())),
                     "missing_sex_or_age": int(t.sex.isna().sum() + t.age.isna().sum()),
                     "youngest": t.age.min(), "oldest": t.age.max(),
                     "age_group_wrong": int((again != t.age_group).sum()),
                     "folds": "/".join(map(str, sorted(t.fold.unique()))),
                     "largest_fold_difference_in_a_cell": int((cells.max(axis=1)
                                                               - cells.min(axis=1)).max())})
    save("integrity", rows)
    for p in sorted(S.WORK.glob("*_study.csv")) + sorted(S.WORK.glob("*scores_*.csv")):
        inputs[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    note("inputs_sha256", inputs)
    rows = []
    for name in SETS[:3]:
        d = Data(name)
        for f, finding in enumerate(d.findings):
            for k in range(R.FOLDS):
                tr = d.fold != k
                x, y, h, z = d.s[tr, f], d.y[tr, f], d.h[tr, f], d.s[~tr, f]
                m = [g[tr] for g in d.masks[f]]
                cut = R.cut_off(x[y])
                w = R.half_width(x, cut)
                b = P.limits(x, y, h, m, d.pairs)
                p = P.limits(x, y, h, [np.ones(len(x), bool)], len(d.findings))
                rows.append({"data": name, "finding": finding, "held_out_fold": k, "cut_off": cut,
                             "half_width": w, "band_low": b.lower, "band_high": b.upper,
                             "band_crossed": b.lower > b.upper, "pooled_low": p.lower,
                             "pooled_high": p.upper, "pooled_crossed": p.lower > p.upper,
                             "trained_share_usual": (np.abs(x - cut) <= w).mean(),
                             "tested_share_usual": (np.abs(z - cut) <= w).mean(),
                             "trained_share_band": (b.decide(x) == R.REFER).mean(),
                             "tested_share_band": (b.decide(z) == R.REFER).mean(),
                             "different_scores_among_all": len(np.unique(d.s[:, f])),
                             "tested_on_a_limit": int(np.isin(z, [cut, b.lower, b.upper]).sum()
                                                      + (np.abs(z - cut) == w).sum()),
                             "fewest_positives_in_a_group": min(int((y & g).sum()) for g in m)})
    save("thresholds", rows)


def raw(_):
    from data import rsna_labels, scan
    out = {}
    folder = S.DATA / "taix" / "data"
    import pyarrow.parquet as pq
    first = sorted(folder.glob("test-*.parquet"))[0]
    out["taix_columns"] = pq.ParquetFile(first).schema_arrow.names
    who = [c for c in out["taix_columns"] if "physician" in c.lower() or "reader" in c.lower()
           or "radiolog" in c.lower()]
    grades = [c for v in S.TAIX_FINDINGS.values() for c in v]
    d = scan(folder, "test-*.parquet", ["UID", "PatientID", "Age", "Sex", *grades, *who])
    study = pd.read_csv(S.WORK / "taix_study.csv", dtype={"image_id": str})
    m = study.merge(d, left_on="image_id", right_on="UID", validate="one_to_one")
    out["taix_study_matched"] = len(m)
    out["taix_age_in_days"] = [float(m.Age.min()), float(m.Age.max())]
    out["taix_age_largest_error_years"] = float((m.Age / 365.25 - m.age).abs().max())
    out["taix_values"] = {c: d[c].value_counts(dropna=False).sort_index().to_dict() for c in grades}
    out["taix_one_side_missing"] = {
        f: int((m[c].isna().any(axis=1) & ~m[c].isna().all(axis=1)).sum())
        for f, c in S.TAIX_FINDINGS.items() if len(c) == 2}
    for c in who:
        out[f"taix_different_{c}"] = {
            "all test X-rays": int(d[c].nunique()), "study X-rays": int(m[c].nunique()),
            "study X-rays without one": int(m[c].isna().sum()),
            "largest share of one reader in the study": float(m[c].value_counts(normalize=True).max())}
    rows = []
    for f, cols in S.TAIX_FINDINGS.items():
        worst = m[cols].max(axis=1)
        assert (worst.fillna(-1) == m[f"{f} grade"].fillna(-1)).all()
        for k, g in {"All": np.ones(len(m), bool), **X.groups_of(m)}.items():
            n = worst[g].value_counts()
            rows.append({"finding": f, "group": k, "patients": int(g.sum()),
                         **{f"grade {i}": int(n.get(i, 0)) for i in range(5)},
                         "no grade": int(worst[g].isna().sum())})
    save("taix_grades", rows)

    marks = rsna_labels()
    nih = scan(S.DATA / "nih" / "data", "*.parquet", ["image_id", "patient_id", "patient_age",
                                                      "patient_sex"])
    a = marks.merge(nih, on="image_id")
    adult = a[(a.patient_age >= S.MIN_AGE) & (a.patient_age <= 110) & a.patient_sex.isin(["M", "F"])]
    r = pd.read_csv(S.WORK / "rsna_study.csv", dtype={"image_id": str}).merge(
        marks, on="image_id", suffixes=("", "_again"), validate="one_to_one")
    out["rsna_flow"] = {"X-rays with a final reading": len(marks), "found in NIH": len(a),
                        "patients": int(a.patient_id.nunique()), "X-rays of adults": len(adult),
                        "adults": int(adult.patient_id.nunique()), "studied": len(r)}
    out["rsna_X-rays_per_adult"] = adult.groupby("patient_id").size().describe().to_dict()
    out["rsna_final_readings"] = {"all": marks.rsna.value_counts().to_dict(),
                                  "studied": r.rsna.value_counts().to_dict()}
    out["rsna_subset_group"] = {"all": marks.rsna_readers.value_counts().to_dict(),
                                "studied": r.rsna_readers.value_counts().to_dict()}
    save("rsna_readers", pd.crosstab(r.rsna_readers, r.rsna).reset_index())
    rows = []
    for k, g in {"All": np.ones(len(r), bool), **X.groups_of(r)}.items():
        doctor, soft = r[g]["Lung opacity"] == 1, r[g].nih_opacity == 1
        rows.append({"group": k, "both": int((doctor & soft).sum()),
                     "radiologists_only": int((doctor & ~soft).sum()),
                     "software_only": int((~doctor & soft).sum()),
                     "neither": int((~doctor & ~soft).sum())})
    save("rsna_two_by_two", rows)
    note("raw", out)


def counts(_):
    rows, people = [], []
    for name in SETS:
        d = Data(name)
        q, few = rules(d), {"all findings": range(d.s.shape[1])}
        if name == "NIH":
            few["two findings"] = [0, 1]
        cut = q["no abstention"] == R.ABSENT
        for rule, v in q.items():
            for k, g in {"All": np.ones(len(d.s), bool), **d.groups}.items():
                for f, finding in enumerate(d.findings):
                    row = {"data": name, "rule": rule, "group": k, "finding": finding,
                           "patients": int(g.sum())}
                    for kind, m in (("positive", d.y[:, f]), ("negative", d.h[:, f]),
                                    ("neither", ~d.y[:, f] & ~d.h[:, f])):
                        n = np.array([(v[g & m, f] == c).sum() for c in (R.ABSENT, R.REFER,
                                                                         R.PRESENT)])
                        row |= {kind: int(n.sum()), f"{kind}_absent": n[0],
                                f"{kind}_referred": n[1], f"{kind}_present": n[2]}
                    rows.append(row | {"positive_below_cut_off": int((cut[:, f] & g & d.y[:, f]).sum())})
                for which, c in few.items():
                    c = list(c)
                    miss = (v[:, c] == R.ABSENT) & d.y[:, c]
                    alarm = (v[:, c] == R.PRESENT) & d.h[:, c]
                    ref = v[:, c] == R.REFER
                    n = lambda m: int(m[g].any(axis=1).sum())
                    people.append({"data": name, "rule": rule, "group": k, "findings": which,
                                   "patients": int(g.sum()), "with_a_positive_finding": n(d.y[:, c]),
                                   "with_a_silent_miss": n(miss), "with_a_false_alarm": n(alarm),
                                   "referred_for_at_least_one": n(ref),
                                   "silent_miss_events": int(miss[g].sum()),
                                   "false_alarm_events": int(alarm[g].sum()),
                                   "referral_events": int(ref[g].sum()),
                                   "missed_and_not_referred_for_anything": int(
                                       (miss.any(axis=1) & ~ref.any(axis=1))[g].sum())})
    save("counts", rows)
    save("people", people)


def tests(pair):
    d = V.load()
    _, a, b, cols = d.pair(pair)
    r = R.compare(d.s[:, cols], d.y[:, cols], d.fold, d.cell, a, b, R.RESAMPLES)
    return [{"pair": pair, "outcome": k, **v} for k, v in r.items()]


def groups(part):
    """Five groups, usual rule, the three findings that every group has, one set of weights."""
    d, out = V.load(), []
    y, g = d.y[:, :3], d.groups()
    fw = R.finding_weights(y, d.sex >= 0)
    def one(r):
        q = R.usual_rule(d.s[r][:, :3], y[r], d.fold[r])
        return [R.outcomes(*q, y[r], m[r], fw) for m in g.values()]
    if part < 0:
        return one(np.arange(len(y)))
    for r in R.resamples(d.cell, d.fold, DRAWS // PARTS, S.SEED + 90 + part):
        out.append(one(r))
    return out


def policy(job):
    name, part = job
    d, out = Data(name), []
    rng = np.random.default_rng(S.SEED + 200 + part)
    if part < 0:                                    # the real patients; random referral 200 times
        x = [rules(d, None, rng) for _ in range(200 if name != "NIH" else 50)]
        return {k: np.mean([numbers(d, v[k]) for v in x], axis=0).tolist() if k in RANDOM
                else numbers(d, x[0][k]) for k in x[0]}
    for r in R.resamples(d.cell, d.fold, DRAWS // PARTS, S.SEED + 100 + part):
        q = rules(d, r, rng)
        out.append([numbers(d, v, r) for v in q.values()])
    return np.array(out)


def policy_tables(real, draws):
    rows, pairs = [], []
    for name in SETS:
        d, x = Data(name), np.concatenate([draws[name, i] for i in range(PARTS)])
        keys = list(real[name])
        ours = keys.index("worst-group band")
        for i, k in enumerate(keys):
            row = {"data": name, "rule": k}
            for j, m in enumerate(NAMES):
                low, high = V.interval(x[:, i, j])
                dl, dh = V.interval(x[:, ours, j] - x[:, i, j])
                row |= {m: real[name][k][j], m + " low": low, m + " high": high,
                        m + ", band minus this": real[name][keys[ours]][j] - real[name][k][j],
                        m + ", difference low": dl, m + ", difference high": dh}
            rows.append(row)
        what = [(f, g) for f, m in zip(d.findings, d.masks) for g in list(d.groups)[:len(m)]]
        for i, k in enumerate(keys):
            if k not in ("worst-group band", "usual, 20%", "usual, referrals as band", "pooled band"):
                continue
            v = x[:, i, len(NAMES):]
            for j, (f, g) in enumerate(what):
                pairs.append({"data": name, "rule": k, "finding": f, "group": g,
                              "silent": real[name][k][len(NAMES) + j],
                              "refit_percentile_95": np.percentile(v[:, j], 95),
                              "refit_percentile_family": np.percentile(v[:, j],
                                                                       100 * (1 - .05 / d.pairs)),
                              "resamples_at_or_below_10": (v[:, j] <= R.SAFE).mean()})
            pairs.append({"data": name, "rule": k, "finding": "every pair", "group": "every pair",
                          "resamples_at_or_below_10": (v <= R.SAFE).all(axis=1).mean()})
    save("policy", rows)
    save("policy_pairs", pairs)


def grade1(_):
    rule = json.loads((S.WORK / "phase7_frozen_rule.json").read_text())["rule"]
    pairs, summary = [], []
    for label, present, absent in (("grade 1 left out (main)", 2, 0), ("grade 1 present", 1, 0),
                                   ("grade 1 absent", 2, 1)):
        d = X.load(present, absent)
        cols = X.FAMILIES["main"]
        q = X.unchanged(d, rule)
        a, b = X.judge(d, q, cols, label)
        for r in b:                                          # the second target, over all patients
            v = q[r["rule"]]
            r["false_alarms"] = np.mean([(v[d.well[:, f], f] == R.PRESENT).mean() for f in cols])
        pairs, summary = pairs + a, summary + b
    save("grade1_pairs", pairs)
    save("grade1_summary", summary)


def fixed_rule(source):
    """RSNA: the rule is made with one definition and judged with both."""
    _, s, y, fold, cell, g = L.load()
    def both(r):
        m, q = R.usual_rule(s[r], y[source][r], fold[r])
        out = []
        for k in L.LABELS:                       # who lies below the cut-off does not depend on k
            for a, b in L.PAIRS.values():
                two = V.both(m, q, y[k][r], g[a][r], g[b][r], np.ones(1))
                out.append([*V.as_gaps(two)[:2], two[0][1], two[1][1], two[0][2], two[1][2]])
        return np.array(out).reshape(len(L.LABELS), 2, 6)
    real, d = both(np.arange(len(s))), np.array([
        both(r) for r in R.resamples(cell, fold, DRAWS, S.SEED + 45)])
    rows, names = [], list(L.LABELS)
    for i, p in enumerate(L.PAIRS):
        for j, m in enumerate(("silent_miss", "rescue")):
            for k, label in enumerate(names):
                low, high = V.interval(d[:, k, i, j])
                rows.append({"rule_made_with": source, "judged_with": label, "pair": p, "outcome": m,
                             "group_a": real[k, i, 2 + 2 * j], "group_b": real[k, i, 3 + 2 * j],
                             "gap": real[k, i, j], "low": low, "high": high})
            low, high = V.interval(d[:, 0, i, j] - d[:, 1, i, j])
            rows.append({"rule_made_with": source, "judged_with": "radiologists minus software",
                         "pair": p, "outcome": m, "gap": real[0, i, j] - real[1, i, j], "low": low,
                         "high": high})
    return rows


def spoil(job):
    pair, which, kind, share = job
    d = V.load()
    _, a, b, cols = d.pair(pair)
    s, y0, target = d.s[:, cols], d.y[:, cols], a if which == "first" else b
    missed, out, changed = R.usual_rule(s, y0, d.fold)[0], [], []
    for k in range(TIMES if share else 1):
        rng, y = np.random.default_rng(S.SEED + k), y0.copy()
        for f in range(y.shape[1]):
            sick, well = target & y0[:, f], np.flatnonzero(target & ~y0[:, f])
            if kind == "false labels, high scores":          # healthy patients in the top fifth
                pool = well[s[well, f] >= np.quantile(s[well, f], .8)]
                n = round(share / (1 - share) * sick.sum())
            else:
                pool = np.flatnonzero(sick & missed[:, f] if kind == "lost, hard cases" else sick)
                n = round(share * len(pool))
            y[rng.choice(pool, n, replace=False), f] = kind.startswith("false")
        fw = R.finding_weights(y, a | b)
        out.append(V.as_gaps(V.both(*R.usual_rule(s, y, d.fold), y, a, b, fw))[:2])
        changed.append((y != y0).sum())
    m = np.mean(out, axis=0)
    return {"pair": pair, "errors_in": {"sex": ("women", "men"), "age": ("65+", "18-39")}[pair][
        which != "first"], "kind": kind, "share": share, "labels_changed": np.mean(changed),
        "positive_labels_of_group": int(y0[target].sum()),
        "healthy_readings_of_group": int((~y0[target]).sum()), "silent_miss_gap": m[0],
        "rescue_gap": m[1]}


def precision(_):
    import phase7_precision as Q
    t = Q.sample()
    s = {"4-bit": Q.mean_score(S.WORK / "scores_medgemma_nih.csv", t.image_id),
         "16-bit": Q.mean_score(S.WORK / Q.SCORES, t.image_id)}
    y, w, fold = (t[Q.FINDING] == 1).to_numpy(), t.weight.to_numpy(), t.fold.to_numpy()
    women = (t.sex == "Female").to_numpy()
    cell = np.unique(np.column_stack([women, t.age_group.map(S.AGE_NAMES.index), y]), axis=0,
                     return_inverse=True)[1].ravel()
    def one(r):
        out = []
        for x in s.values():
            m, q = R.usual_rule(x[r][:, None], y[r][:, None], fold[r], w[r])
            two = V.both(m, q, y[r][:, None], women[r], ~women[r], np.ones(1))
            silent, rescue, before = V.as_gaps(two)
            out.append([before, silent, rescue, np.average(q[:, 0] == R.REFER, weights=w[r]),
                        (q[y[r], 0] == R.REFER).mean()])
        return np.array(out)
    real = one(np.arange(len(t)))
    d = np.array([one(r) for r in R.resamples(cell, fold, DRAWS, S.SEED + 60)])
    rows = []
    for j, m in enumerate(("gap before referral", "gap in silent misses", "gap in rescue",
                           "referred, weighted", "positives referred")):
        for k, (a, b) in {"4-bit": (real[0, j], d[:, 0, j]), "16-bit": (real[1, j], d[:, 1, j]),
                          "16-bit minus 4-bit": (real[1, j] - real[0, j],
                                                 d[:, 1, j] - d[:, 0, j])}.items():
            low, high = V.interval(b)
            rows.append({"measure": m, "version": k, "value": a, "low": low, "high": high})
    save("precision", rows)
    full, rows = V.load(), []
    f = V.FINDINGS.index(Q.FINDING)
    for name, x, yy, fo, ww in (("all NIH patients", full.s[:, f], full.y[:, f], full.fold, None),
                                ("433 and 1,000, 4-bit", s["4-bit"], y, fold, w),
                                ("433 and 1,000, 16-bit", s["16-bit"], y, fold, w)):
        for k in range(R.FOLDS):
            tr = fo != k
            cut = R.cut_off(x[tr & yy])
            rows.append({"patients": name, "held_out_fold": k, "cut_off": cut, "half_width":
                         R.half_width(x[tr], cut, None if ww is None else ww[tr])})
    save("precision_thresholds", rows)


def small(job):
    """The draws of phase 7, part A3, with the counts behind the rates."""
    size, k = job
    d, out = X.load(), []
    for seed in range(1000 * size + k, 1000 * size + X.REPEATS, PARTS):
        rng = np.random.default_rng(seed)
        for f in X.FAMILIES["main"]:
            s, sick, well = d.s[:, f], d.sick[:, f], d.well[:, f]
            kind = 3 * np.where(sick, 0, np.where(well, 1, 2)) + d.age
            have, used = np.bincount(kind, minlength=9), np.zeros(len(s), bool)
            for c in range(6):
                used[rng.choice(np.flatnonzero(kind == c), min(size, have[c] - X.LEAVE),
                                replace=False)] = True
            left, risk = ~used, .05 / 20
            w = (have[kind] / np.bincount(kind[left], minlength=9)[kind])
            band = Band(min(X.quick_limit(s[used & sick & g], R.SAFE, risk) for g in d.masks),
                        max(-X.quick_limit(-s[used & well & g], R.FALSE_ALARMS, risk)
                            for g in d.masks))
            q, row = band.decide(s), {"size": size, "finding": X.FINDINGS[f]}
            for g, m in d.groups.items():
                v = left & sick & m
                n, miss = int(v.sum()), int((q[v] == R.ABSENT).sum())
                row |= {f"{g} observed": np.average(q[v] == R.ABSENT, weights=w[v]),
                        f"{g} tested": n, f"{g} limit": R.upper_bound(miss, n, 10)}
            out.append(row)
    return out


def small_table(rows):
    t, out = pd.DataFrame(rows), []
    for (size, f), x in t.groupby(["size", "finding"]):
        o = x[[c for c in x if c.endswith("observed")]] <= R.SAFE
        u = x[[c for c in x if c.endswith("limit")]] <= R.SAFE
        out.append({"size": size, "finding": f, "repeats": len(x),
                    "observed_at_or_below_10_in_every_group": o.all(axis=1).mean(),
                    "limit_at_or_below_10_in_every_group": u.all(axis=1).mean(),
                    **{c.replace("limit", "limit at or below 10"): u[c].mean() for c in u},
                    **{c: int(x[c].min()) for c in x if c.endswith("tested")},
                    "best_possible_limit_18-39": R.upper_bound(0, int(x["18-39 tested"].min()), 10)})
    save("small", out)


def prompts(_):
    out = {"python": platform.python_version(), "system": platform.platform(), "libraries": {}}
    for k in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy", "pandas", "scipy",
              "pillow", "pyarrow"):
        try:
            out["libraries"][k] = version(k)
        except Exception as e:
            out["libraries"][k] = repr(e)
    os.environ["HF_HUB_OFFLINE"] = "1"                  # only the copies already on this computer
    import infer
    out |= {"questions": S.QUESTIONS, "wordings": S.PROMPTS, "rating": S.RATING,
            "wording_code": infer.WORDING}
    for key in S.MAIN_RUN_MODELS:
        try:
            from transformers import AutoConfig, AutoProcessor
            name = S.MODELS[key]
            p = AutoProcessor.from_pretrained(name, local_files_only=True)
            tok, text = p.tokenizer, S.PROMPTS[0].format(f="pleural effusion")
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            say = {w: tok.encode(w, add_special_tokens=False) for w in
                   ("yes", "Yes", " yes", " Yes", "no", "No", " no", " No", "1", "2", "3", "4", "5")}
            out[key] = {"name": name, "prompt_as_sent": p.apply_chat_template(
                msg, add_generation_prompt=True, tokenize=False), "answer_tokens": say,
                "decoded": {str(i): tok.decode([i]) for v in say.values() for i in v},
                "yes_ids": infer.first_ids(tok, ["yes", "Yes", " yes", " Yes"]),
                "no_ids": infer.first_ids(tok, ["no", "No", " no", " No"]),
                "picture_settings": json.loads(p.image_processor.to_json_string()),
                "commit": getattr(AutoConfig.from_pretrained(name, local_files_only=True),
                                  "_commit_hash", None)}
        except Exception as e:                      # the rest of the checks do not depend on this
            out[key] = {"problem": repr(e)}
    note("prompts", out)


def main(names):
    folder, start = S.WORK / OUT, time.time()
    folder.mkdir(exist_ok=True)
    done = lambda k: (folder / f"{k}.done").exists() and not names
    want = lambda k: (k in names if names else not done(k))
    def tick(k):
        (folder / f"{k}.done").write_text("")
        print(f"done: {k}, {(time.time() - start) / 60:.1f} minutes", flush=True)
    with ProcessPoolExecutor(PARTS) as pool:
        one = {f.__name__: pool.submit(f, None) for f in
               (integrity, raw, counts, grade1, precision, prompts) if want(f.__name__)}
        many = {}
        if want("tests"):
            many["tests"] = [pool.submit(tests, p) for p in ("sex", "age")]
        if want("groups"):
            many["groups"] = [pool.submit(groups, i) for i in range(-1, PARTS)]
        if want("labels"):
            many["labels"] = [pool.submit(fixed_rule, k) for k in L.LABELS]
        if want("errors"):
            many["errors"] = [pool.submit(spoil, (p, w, k, x)) for p in ("sex", "age")
                              for w in ("first", "second") for k in
                              ("lost at random", "lost, hard cases", "false labels, high scores")
                              for x in (0, .02, .05, .10, .20, .40)]
        if want("small"):
            many["small"] = [pool.submit(small, (n, i)) for n in X.SIZES for i in range(PARTS)]
        if want("policy"):
            many["policy"] = {(n, i): pool.submit(policy, (n, i)) for n in SETS
                              for i in range(-1, PARTS)}
        failed = []
        for k, f in one.items():
            if f.exception():
                failed.append(f"{k}: {f.exception()!r}")
                continue
            tick(k)
        for k, fs in many.items():
            bad = [f.exception() for f in (fs.values() if k == "policy" else fs) if f.exception()]
            if bad:
                failed.append(f"{k}: {bad[0]!r}")
                continue
            if k == "policy":
                r = {j: f.result() for j, f in fs.items()}
                policy_tables({n: r[n, -1] for n in SETS}, r)
            else:
                r = [f.result() for f in fs]
                if k == "groups":
                    x, rows = np.array([v for part in r[1:] for v in part]), []
                    for i, g in enumerate(V.load().groups()):
                        for j, m in enumerate(("before_referral", "silent_miss", "rescue")):
                            low, high = V.interval(x[:, i, j])
                            rows.append({"group": g, "outcome": m, "rate": r[0][i][j], "low": low,
                                         "high": high})
                    save("groups", rows)
                elif k == "small":
                    small_table([v for part in r for v in part])
                elif k == "errors":
                    save("errors", r)
                else:
                    save(k, [v for part in r for v in part])
            tick(k)
    print("files:", ", ".join(sorted(p.name for p in folder.glob("*.*") if p.suffix != ".done")))
    print("RESULT:", "FAILED, " + "; ".join(failed) if failed else "revision checks done")


if __name__ == "__main__":
    main(sys.argv[1:])
