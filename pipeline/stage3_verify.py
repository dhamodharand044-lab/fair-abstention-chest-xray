"""Second calculation of the main numbers of phase 7, written separately. No GPU, a minute.

    python stage3_verify.py         after parts A and B; the 16-bit check is included once it exists

It reads the raw files itself and uses no code of the rules or of the phase scripts. Counts must
be the same and rates must agree to 9 decimals.
"""
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

import settings as S

GROUPS = [("Women", "sex", "Female"), ("Men", "sex", "Male"),
          *((a, "age_group", a) for a in S.AGE_NAMES)]


def read(study, scores, findings):
    t = pd.read_csv(S.WORK / study, dtype={"image_id": str}).merge(
        pd.read_csv(S.WORK / scores, dtype={"image_id": str}), on="image_id", how="left")
    for f in findings:
        t["s " + f] = sum(t[f"{f}|{i}"] for i in range(5)) / 5
        assert t["s " + f].notna().all()
    return t


def label(s, low, high):
    """-1 absent, 0 referred, 1 present"""
    if low > high:
        low = high = (low + high) / 2
        return np.where(s < low, -1, 1)
    return np.where(s < low, -1, np.where(s > high, 1, 0))


def order_limit(v, rate, risk):
    v, k = np.sort(v), 0
    while k < len(v) and binom.cdf(k, len(v), rate) <= risk:
        k += 1
    return v[k - 1] if k else -np.inf


def cut80(v):
    v = np.sort(v)
    return v[len(v) - ceil(len(v) * 80 / 100)]


def upper(k, n, tests):
    return binomtest(k, n).proportion_ci(1 - 2 * .05 / tests, "exact").high if k < n else 1.0


def transfer(notes):
    names = ["Cardiomegaly", "Pleural effusion", "Atelectasis", "Lung opacity"]
    t = read("taix_study.csv", "scores_medgemma_taix.csv", names)
    rule = json.loads((S.WORK / "phase7_frozen_rule.json").read_text())["rule"]
    p = pd.read_csv(S.WORK / "phase7_pairs.csv").set_index(["set", "rule", "finding", "group"])
    good = total = 0
    for i, f in enumerate(names):
        s, sick = t["s " + f].to_numpy(), (t[f + " grade"] >= 2).to_numpy()
        well, r = (t[f + " grade"] == 0).to_numpy(), rule[f]
        family = "main" if i < 2 else "secondary"
        one = {("A1 unchanged", "usual"): np.where(
                   abs(s - r["usual_cut_off"]) <= r["usual_half_width"], 0,
                   np.where(s < r["usual_cut_off"], -1, 1)),
               ("A1 unchanged", "band"): label(s, r["band_low"], r["band_high"])}
        a, b = np.zeros(len(t), int), np.zeros(len(t), int)
        for k in range(5):
            tr, te = (t.fold != k).to_numpy(), (t.fold == k).to_numpy()
            cut = cut80(s[tr & sick])
            far = np.sort(abs(s[tr] - cut))
            wide = far[ceil(len(far) * 20 / 100) - 1]
            a[te] = np.where(abs(s[te] - cut) <= wide, 0, np.where(s[te] < cut, -1, 1))
            m = [(t[c] == v).to_numpy() & tr for _, c, v in GROUPS]
            b[te] = label(s[te], min(order_limit(s[sick & x], .10, .0025) for x in m),
                          max(-order_limit(-s[well & x], .20, .0025) for x in m))
        one |= {("A2 full local", "usual"): a, ("A2 full local", "band"): b}
        for (where, name), q in one.items():
            for g, c, v in GROUPS:
                m, r2 = (t[c] == v).to_numpy(), p.loc[(f"{where}, {family}", name, f, g)]
                k, n = int((sick & m & (q == -1)).sum()), int((sick & m).sum())
                total += 1
                good += (r2.silent_misses, r2.sick) == (k, n) \
                    and abs(r2.upper_limit - upper(k, n, 10)) < 1e-6 \
                    and abs(r2.referred - (q[m] == 0).mean()) < 1e-9 \
                    and abs(r2.false_alarm_rate - (q[m & well] == 1).mean()) < 1e-9
    notes["part_A_group_finding_rule_rows_that_agree"] = f"{good} of {total}"
    return good == total


def labels(notes):
    t = read("rsna_study.csv", "scores_medgemma_nih.csv", ["Lung opacity"]) \
        .rename(columns={"s Lung opacity": "s"})
    p = pd.read_csv(S.WORK / "phase7b_tests.csv").set_index(["label", "pair", "outcome"])
    worst = 0
    for name, c in (("radiologists", "Lung opacity"), ("NIH software", "nih_opacity")):
        t["miss"], t["quiet"] = False, False
        for k in range(5):
            tr = t[t.fold != k]
            cut = cut80(tr.s[tr[c] == 1].to_numpy())
            far = np.sort((tr.s - cut).abs())
            wide, te = far[ceil(len(far) * 20 / 100) - 1], t.fold == k
            t.loc[te, "miss"] = t.s[te] < cut
            t.loc[te, "quiet"] = (t.s[te] < cut) & ((t.s[te] - cut).abs() > wide)
        sick = t[t[c] == 1]
        for pair, col, a, b in (("Women minus men", "sex", "Female", "Male"),
                                ("65+ minus 18-39", "age_group", "65+", "18-39")):
            m = sick.groupby(col)[["miss", "quiet"]].mean()
            worst = max(worst, abs(p.gap[(name, pair, "silent_miss")] - m.quiet[a] + m.quiet[b]),
                        abs(p.gap[(name, pair, "rescue")] - m.quiet[b] / m.miss[b]
                            + m.quiet[a] / m.miss[a]))
    notes["part_B_largest_difference_in_gaps"] = worst
    return worst < 1e-9


def precision(notes):
    path = S.WORK / "phase7_scores_medgemma_16bit.csv"
    if not (S.WORK / "phase7_precision.csv").exists():
        notes["16_bit"] = "not run yet"
        return True
    t = read("nih_study.csv", path.name, []).dropna(subset=["Pneumothorax|0"])
    t["s"] = sum(t[f"Pneumothorax|{i}"] for i in range(5)) / 5
    sick = t[t.Pneumothorax == 1].copy()
    for k in range(5):
        sick.loc[sick.fold == k, "miss"] = sick.s[sick.fold == k] < cut80(
            sick.s[sick.fold != k].to_numpy())
    m = sick.groupby("sex").miss.mean()
    p = pd.read_csv(S.WORK / "phase7_precision.csv").set_index(["measure", "version"]).value
    notes["16_bit"] = {"women_missed": m.Female, "men_missed": m.Male, "sick": len(sick)}
    return abs(p["miss gap before referral", "16-bit"] - m.astype(float).Female
               + m.astype(float).Male) < 1e-9


def main():
    notes = {}
    ok = all([transfer(notes), labels(notes), precision(notes)])
    notes["agrees"] = bool(ok)
    text = json.dumps(notes, indent=1, default=float)
    (S.WORK / "stage3_verify.json").write_text(text)
    print(text, "\nRESULT:", "both calculations agree" if ok else "THEY DIFFER, stop and look")


if __name__ == "__main__":
    main()
