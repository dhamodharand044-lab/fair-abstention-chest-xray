"""Phase 7, part A: the NIH rules in a second hospital (TAIX-Ray). No GPU, about 10 minutes.

    python phase7_transfer.py       after phase7_freeze.py

A1 unchanged   the frozen NIH rules, nothing fitted here
A2 full local  the method of phases 4 and 6 repeated on TAIX-Ray, five folds
A3 small local the rules made again from small local samples, judged on everybody else
A4 grades      A1 with other meanings of "present" and "absent"

Miss rates use patients with the finding (grade 2 or more), false alarms those with grade 0.
Referrals are counted over all patients, because a hospital does not know the grade beforehand.
Main findings: enlarged heart and pleural effusion. Atelectasis and lung opacity are secondary.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import rules as R
import settings as S
from fair_abstention import Band, auroc, holm
from phase6_correct import quick_limit
from phase7_freeze import groups_of
from variants import both, as_gaps, interval

FINDINGS = list(S.TAIX_FINDINGS)
FAMILIES = {"main": [0, 1], "secondary": [2, 3]}        # each family's limits hold at 95% together
PAIRS = {"Women minus men": ("Women", "Men"), "65+ minus 18-39": ("65+", "18-39")}
SIZES, REPEATS, LEAVE = (100, 200, 300), 200, 50
PRESENT_IF = {"grade 2 or more (main)": (2, 0), "grade 3 or more, grades 1-2 left out": (3, 0),
              "grade 2 or more, grade 1 counts as absent": (2, 1)}


class Site:
    def __init__(self, t, present=2, absent=0):
        self.t = t
        self.s = np.column_stack([t[[f"{f}|{i}" for i in range(
            len(S.PROMPTS))]].mean(axis=1) for f in FINDINGS])
        grade = t[[f"{f} grade" for f in FINDINGS]].to_numpy()
        self.sick, self.well = grade >= present, grade <= absent
        self.groups = groups_of(t)
        self.masks = list(self.groups.values())
        self.age = t.age_group.map(S.AGE_NAMES.index).to_numpy()
        self.cell = (t.sex == "Male").to_numpy() * 3 + self.age
        self.fold = t.fold.to_numpy()


def load(present=2, absent=0):
    t = pd.read_csv(S.WORK / "taix_study.csv", dtype={"image_id": str, "patient_id": str})
    raw = pd.read_csv(S.WORK / f"scores_{S.MAIN_MODEL}_taix.csv", dtype={"image_id": str})
    m = t.merge(raw, on="image_id", validate="one_to_one")
    assert len(m) == len(t), "a study patient has no score"
    return Site(m, present, absent)


def usual(s, cut, width):
    return np.where(np.abs(s - cut) <= width, R.REFER, np.where(s < cut, R.ABSENT, R.PRESENT))


def unchanged(d, rule):
    """Decisions of the frozen rules. The third one keeps the NIH cut-off and refers as many
    patients as our band does here; that needs this hospital's scores, but no labels."""
    out = {k: np.empty(d.s.shape, np.int8) for k in ("no abstention", "usual", "equal", "band")}
    for f, name in enumerate(FINDINGS):
        s, r = d.s[:, f], rule[name]
        cut = r["usual_cut_off"]
        band = Band(r["band_low"], r["band_high"]).decide(s)
        share = (band == R.REFER).mean()
        out["no abstention"][:, f] = np.where(s < cut, R.ABSENT, R.PRESENT)
        out["usual"][:, f] = usual(s, cut, r["usual_half_width"])
        out["band"][:, f] = band
        out["equal"][:, f] = usual(s, cut, R.half_width(s, cut, share=share)) if share \
            else out["no abstention"][:, f]
    return out


def local(s, sick, well, fold, masks, pairs):
    """Rules made on four folds of this hospital, judged on the fifth."""
    out = {k: np.empty(s.shape, np.int8) for k in ("no abstention", "usual", "equal", "band")}
    risk = 0.05 / (2 * pairs)
    for k in range(R.FOLDS):
        held, tr = fold == k, fold != k
        for f in range(s.shape[1]):
            x, y, h, z = s[tr, f], sick[tr, f], well[tr, f], s[held, f]
            cut = R.cut_off(x[y])
            band = Band(min(quick_limit(x[y & g[tr]], R.SAFE, risk) for g in masks),
                        max(-quick_limit(-x[h & g[tr]], R.FALSE_ALARMS, risk) for g in masks))
            share = (band.decide(x) == R.REFER).mean()
            plain = np.where(z < cut, R.ABSENT, R.PRESENT)
            out["no abstention"][held, f] = plain
            out["usual"][held, f] = usual(z, cut, R.half_width(x, cut))
            out["band"][held, f] = band.decide(z)
            out["equal"][held, f] = usual(z, cut, R.half_width(x, cut, share=share)) if share \
                else plain
    return out


def judge(d, decisions, cols, label):
    """Pairs of group and finding, and one summary line per rule, for one family of findings."""
    tests, fw = 5 * len(cols), d.sick[:, cols].sum(axis=0) / d.sick[:, cols].sum()
    pairs, summary = [], []
    old = (d.t.age >= 80).to_numpy()
    for rule, q in decisions.items():
        rows = []
        for f in cols:
            for name, g in {**d.groups, "80+ (extra)": old}.items():
                sick, well = g & d.sick[:, f], g & d.well[:, f]
                miss, alarm = int((q[sick, f] == R.ABSENT).sum()), int((q[well, f] == R.PRESENT).sum())
                n = int(sick.sum())
                rows.append({"set": label, "rule": rule, "finding": FINDINGS[f], "group": name,
                             "sick": n, "silent_misses": miss, "silent_miss_rate": miss / n,
                             "upper_limit": R.upper_bound(miss, n, tests),
                             "lower_limit": R.lower_bound(miss, n, tests),
                             "verdict": R.safety(miss, n, tests), "healthy": int(well.sum()),
                             "false_alarm_rate": alarm / well.sum(),
                             "false_alarm_upper_limit": R.upper_bound(alarm, int(well.sum()), tests),
                             "referred": (q[g, f] == R.REFER).mean()})
        five = [r for r in rows if r["group"] in d.groups]
        rate = {k: R.outcomes(q[:, cols] == R.ABSENT, q[:, cols], d.sick[:, cols], g, fw)[1]
                for k, g in d.groups.items()}
        summary.append({"set": label, "rule": rule, **rate, "worst_off": max(rate.values()),
                        "pairs": tests, "pairs_shown": sum(r["verdict"] == "shown" for r in five),
                        "pairs_broken": sum(r["verdict"] == "broken" for r in five),
                        "false_alarm_pairs_within_20": sum(r["false_alarm_upper_limit"]
                                                           <= R.FALSE_ALARMS for r in five),
                        "referred_per_finding": (q[:, cols] == R.REFER).mean(),
                        "referred_for_at_least_one": R.workload(q[:, cols])[0]})
        pairs += rows
    return pairs, summary


def refit(d, rule, r, cols):
    """Decisions on the patients in r: frozen rules, or rules made again inside r."""
    if rule is None:
        return local(d.s[r][:, cols], d.sick[r][:, cols], d.well[r][:, cols], d.fold[r],
                     [m[r] for m in d.masks], 5 * len(cols))
    s = d.s[r]
    q = {}
    for k in ("no abstention", "usual", "equal", "band"):
        q[k] = np.empty((len(r), len(cols)), np.int8)
    for j, f in enumerate(cols):
        x, v = s[:, f], rule[FINDINGS[f]]
        cut = v["usual_cut_off"]
        band = Band(v["band_low"], v["band_high"]).decide(x)
        share = (band == R.REFER).mean()
        q["no abstention"][:, j] = np.where(x < cut, R.ABSENT, R.PRESENT)
        q["usual"][:, j], q["band"][:, j] = usual(x, cut, v["usual_half_width"]), band
        q["equal"][:, j] = usual(x, cut, R.half_width(x, cut, share=share)) if share \
            else q["no abstention"][:, j]
    return q


def draws(job):
    """Group gaps under the usual rule, and our band against equal referrals (main findings)."""
    rule, n, seed = job
    d, cols, out = load(), FAMILIES["main"], []
    y = d.sick[:, cols]
    fw_pair = {p: R.finding_weights(y, d.groups[a] | d.groups[b]) for p, (a, b) in PAIRS.items()}
    fw = y.sum(axis=0) / y.sum()
    for r in R.resamples(d.cell, d.fold, n, S.SEED + seed):
        q, yr = refit(d, rule, r, cols), y[r]
        row = []
        for p, (a, b) in PAIRS.items():
            row += as_gaps(both(q["no abstention"] == R.ABSENT, q["usual"], yr,
                                d.groups[a][r], d.groups[b][r], fw_pair[p]))
        masks = [m[r] for m in d.masks]
        w = [R.worst_off(q[k], yr, masks, fw) for k in ("band", "equal")]
        out.append([*row, w[0] - w[1], (q["band"] == R.REFER).mean()])
    return out


def with_intervals(d, rule, decisions, label, pool, seed):
    """The four tests of phase 4 in this hospital, and rules 1 to 3 of phase 6."""
    cols = FAMILIES["main"]
    parts = pool.map(draws, [(rule, R.RESAMPLES // 4, seed + i) for i in range(4)])
    x = np.array([r for part in parts for r in part])
    y, q, tests = d.sick[:, cols], {k: v[:, cols] for k, v in decisions.items()}, []
    for i, (p, (a, b)) in enumerate(PAIRS.items()):
        fw = R.finding_weights(y, d.groups[a] | d.groups[b])
        two = both(q["no abstention"] == R.ABSENT, q["usual"], y, d.groups[a], d.groups[b], fw)
        for j, (m, k) in enumerate((("silent_miss", 1), ("rescue", 2), ("before_referral", 0))):
            v = x[:, 3 * i + j]
            low, high = interval(v)
            tests.append({"set": label, "pair": p, "outcome": m, "group_a": two[0][k],
                          "group_b": two[1][k], "gap": as_gaps(two)[j], "low": low, "high": high,
                          "p": R.two_sided_p(v[np.isfinite(v)]) if np.isfinite(low) else np.nan})
    k = [i for i, t in enumerate(tests) if t["outcome"] != "before_referral"]
    for i, p in zip(k, holm([1 if np.isnan(tests[i]["p"]) else tests[i]["p"] for i in k])):
        tests[i]["p_holm"] = p
    fw = y.sum(axis=0) / y.sum()
    w = {k: R.worst_off(q[k], y, d.masks, fw) for k in ("band", "equal")}
    low, high = interval(x[:, 6])
    cost = (q["band"] == R.REFER).mean()
    shown = [R.safety(int((q["band"][g & y[:, f], f] == R.ABSENT).sum()), int((g & y[:, f]).sum()),
                      10) for f in range(2) for g in d.masks]
    return tests, {"rule_1_safety": {"pass": shown.count("shown") == 10,
                                     "pairs_shown": shown.count("shown"),
                                     "pairs_broken": shown.count("broken")},
                   "rule_2_cost": {"pass": bool(cost <= .30), "referred_per_finding": cost,
                                   "interval": interval(x[:, 7])},
                   "rule_3_better_than_equal_referrals": {
                       "pass": bool(high < 0), "worst_off_ours": w["band"],
                       "worst_off_equal_referrals": w["equal"],
                       "difference": w["band"] - w["equal"], "interval": [low, high]}}


def small(d, size, seed):
    """One small local sample: `size` sick and `size` healthy patients per age group (fewer where
    that would leave under 50 for testing). Every rate is taken on the patients not drawn."""
    rng, out = np.random.default_rng(seed), []
    for f in FAMILIES["main"]:
        s, sick, well = d.s[:, f], d.sick[:, f], d.well[:, f]
        kind = 3 * np.where(sick, 0, np.where(well, 1, 2)) + d.age
        have, used = np.bincount(kind, minlength=9), np.zeros(len(s), bool)
        for k in range(6):
            n = min(size, have[k] - LEAVE)
            used[rng.choice(np.flatnonzero(kind == k), n, replace=False)] = True
        left = ~used
        # back to this hospital's own mix of ages and of sick and healthy patients
        w_in = have[kind] / np.maximum(np.bincount(kind[used], minlength=9), 1)[kind]
        w_out = have[kind] / np.bincount(kind[left], minlength=9)[kind]
        risk = 0.05 / 20
        band = Band(min(quick_limit(s[used & sick & g], R.SAFE, risk) for g in d.masks),
                    max(-quick_limit(-s[used & well & g], R.FALSE_ALARMS, risk) for g in d.masks))
        x, wx = s[used & sick], w_in[used & sick]
        o = np.argsort(x)
        before = np.r_[0, np.cumsum(wx[o])[:-1]] / wx.sum()     # weighted share below each score
        cut = x[o][np.flatnonzero(before <= 1 - R.SENSITIVITY + 1e-9)[-1]]
        width = R.half_width(s[used], cut, w_in[used])
        for name, q in (("band", band.decide(s)), ("usual", usual(s, cut, width))):
            row = {"size": size, "finding": FINDINGS[f], "rule": name,
                   "sick_used": int((used & sick).sum()), "healthy_used": int((used & well).sum()),
                   "referred": np.average(q[left] == R.REFER, weights=w_out[left])}
            for g, m in d.groups.items():
                k = left & sick & m
                row[g] = np.average(q[k] == R.ABSENT, weights=w_out[k])
                row[g + " sick used"] = int((used & sick & m).sum())
            out.append(row)
    return out


def main():
    rule = json.loads((S.WORK / "phase7_frozen_rule.json").read_text())["rule"]
    d = load()
    pairs, summary, tests, verdict = [], [], [], {}
    with ProcessPoolExecutor(4) as pool:
        for label, r, seed in (("A1 unchanged", rule, 20), ("A2 full local", None, 30)):
            q = {k: np.empty(d.s.shape, np.int8) for k in ("no abstention", "usual", "equal", "band")}
            for family, cols in FAMILIES.items():
                part = unchanged(d, rule) if r else local(d.s[:, cols], d.sick[:, cols],
                                                          d.well[:, cols], d.fold, d.masks, 10)
                for k in q:
                    q[k][:, cols] = part[k][:, cols] if r else part[k]
                a, b = judge(d, q, cols, f"{label}, {family}")
                pairs, summary = pairs + a, summary + b
            a, verdict[label] = with_intervals(d, r, q, label, pool, seed)
            tests += a
            print("done:", label, flush=True)
    for label, (present, absent) in PRESENT_IF.items():
        e = load(present, absent)
        for family, cols in FAMILIES.items():
            a, b = judge(e, unchanged(e, rule), cols, f"A4 {label}, {family}")
            pairs, summary = pairs + a, summary + b
    few = pd.DataFrame([x for size in SIZES for k in range(REPEATS)
                        for x in small(d, size, 1000 * size + k)])
    groups = list(d.groups)
    few["all_groups_within_10"] = (few[groups] <= R.SAFE).all(axis=1)
    keys = ["size", "finding", "rule"]
    a3 = few.groupby(keys).mean(numeric_only=True).join(
        few.groupby(keys)[["referred", *groups]].quantile([.025, .975]).unstack()
        .pipe(lambda x: x.set_axis([f"{a} {b}" for a, b in x.columns], axis=1))).reset_index()
    a3.to_csv(S.WORK / "phase7_small_samples.csv", index=False)

    nih = pd.read_csv(S.WORK / f"scores_{S.MAIN_MODEL}_nih.csv", dtype={"image_id": str}).merge(
        pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str}), on="image_id")
    shift = []
    for f, name in enumerate(FINDINGS[:3]):
        x = nih[[f"{name}|{i}" for i in range(len(S.PROMPTS))]].mean(axis=1)
        for place, s, y, h in (("NIH", x.to_numpy(), (nih[name] == 1).to_numpy(),
                                (nih[name] == 0).to_numpy()),
                               ("TAIX-Ray", d.s[:, f], d.sick[:, f], d.well[:, f])):
            cut = rule[name]["usual_cut_off"]
            shift.append({"finding": name, "hospital": place, "sick": int(y.sum()),
                          "median_sick": np.median(s[y]), "median_healthy": np.median(s[h]),
                          "caught_at_nih_cut_off": (s[y] >= cut).mean(),
                          "false_alarms_at_nih_cut_off": (s[h] >= cut).mean(),
                          "auroc": auroc(s[y | h], y[y | h])})
    by = [{"finding": n, "group": k, "auroc": auroc(d.s[m, f], d.sick[m, f])}
          for f, n in enumerate(FINDINGS) for k, g in d.groups.items()
          for m in [g & (d.sick[:, f] | d.well[:, f])]]
    out = {"pairs": pairs, "summary": summary, "tests": tests, "shift": shift, "auroc": by}
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for name, rows in out.items():
        x = pd.DataFrame(rows)
        x.to_csv(S.WORK / f"phase7_{name}.csv", index=False)
        if name != "pairs":
            print(x.round(4).to_string(), "\n")
    print(a3.round(4).to_string(), "\n")
    text = json.dumps(verdict, indent=1, default=float)
    (S.WORK / "phase7_verdict.json").write_text(text)
    print(text, "\nRESULT: phase 7 part A done")


if __name__ == "__main__":
    main()
