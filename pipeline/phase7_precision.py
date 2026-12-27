"""Phase 7, extra: is the pneumothorax difference between women and men a 4-bit effect?

    python phase7_precision.py --try 5      speed test, saves nothing for the study
    python phase7_precision.py              scores 1,433 X-rays with 16-bit weights, then compares
    python phase7_precision.py --report     only the comparison

All 433 NIH study patients with pneumothorax, and 1,000 drawn at random from those without. The
others are weighted back to their true number, because the 20% referred depends on them. 4-bit and
16-bit scores are compared on the same patients and the same resamples. Exploratory.

Reading fixed before the run: the difference "persists" if the 16-bit gap in misses before
referral (women minus men) has a 95% interval above zero. Compression "changed" it if the
interval of the 16-bit gap minus the 4-bit gap excludes zero.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import infer
import rules as R
import settings as S
import variants as V
from data import SOURCES, read_images
from fair_abstention import auroc
from phase3_run import stay_awake

FINDING, HEALTHY, RESAMPLES = "Pneumothorax", 1000, 2000
SCORES = "phase7_scores_medgemma_16bit.csv"


def sample():
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str, "patient_id": str})
    sick, well = t[t[FINDING] == 1], t[t[FINDING] == 0]
    pick = well.sample(min(HEALTHY, len(well)), random_state=S.SEED)
    return pd.concat([sick.assign(weight=1.0), pick.assign(weight=len(well) / len(pick))]) \
        .sort_values(["file", "row_group", "row"]).reset_index(drop=True)


def score(few=None):
    t, path = sample(), S.WORK / (SCORES if few is None else "phase7_try.csv")
    if few:
        path.unlink(missing_ok=True)
        t = t.sample(few, random_state=S.SEED)
    scorer = infer.load("medgemma", four_bit=False)
    stay_awake()
    n, sec = infer.run(scorer, lambda done: read_images(t[~t.image_id.isin(done)],
                                                        *SOURCES["nih"]), path, every=50)
    print(f"{n} new X-rays at {sec:.2f} s each, {len(t)} in total")
    if few:
        path.unlink()
        print(f"the whole run would take about {len(sample()) * sec / 3600:.1f} hours")


def mean_score(path, ids):
    d = pd.read_csv(path, dtype={"image_id": str}).drop_duplicates("image_id").set_index("image_id")
    return d.loc[ids, [f"{FINDING}|{i}" for i in range(len(S.PROMPTS))]].mean(axis=1).to_numpy()


def report():
    t = sample()
    s = {"4-bit": mean_score(S.WORK / "scores_medgemma_nih.csv", t.image_id),
         "16-bit": mean_score(S.WORK / SCORES, t.image_id)}
    assert all(np.isfinite(x).all() for x in s.values())
    y, w, fold = (t[FINDING] == 1).to_numpy(), t.weight.to_numpy(), t.fold.to_numpy()
    women = (t.sex == "Female").to_numpy()
    cell = np.unique(np.column_stack([women, t.age_group.map(S.AGE_NAMES.index), y]), axis=0,
                     return_inverse=True)[1].ravel()

    def numbers(r):
        """bits x (gaps in misses before referral, silent misses, rescue, AUROC)"""
        out = []
        for x in s.values():
            m, q = R.usual_rule(x[r][:, None], y[r][:, None], fold[r], w[r])
            two = V.both(m, q, y[r][:, None], women[r], ~women[r], np.ones(1))
            silent, rescue, before = V.as_gaps(two)
            areas = [auroc(x[r][g], y[r][g]) for g in (women[r], ~women[r])]
            out.append([before, silent, rescue, areas[0] - areas[1], two[0][0], two[1][0],
                        two[0][1], two[1][1], *areas])
        return np.array(out)

    names = ["miss gap before referral", "silent miss gap", "rescue gap", "AUROC gap",
             "missed before, women", "missed before, men", "silent, women", "silent, men",
             "AUROC, women", "AUROC, men"]
    real = numbers(np.arange(len(t)))
    d = np.array([numbers(r) for r in R.resamples(cell, fold, RESAMPLES, S.SEED + 60)])
    rows = []
    for j, name in enumerate(names):
        for i, bits in enumerate(s):
            low, high = V.interval(d[:, i, j])
            rows.append({"measure": name, "version": bits, "value": real[i, j], "low": low,
                         "high": high})
        low, high = V.interval(d[:, 1, j] - d[:, 0, j])
        rows.append({"measure": name, "version": "16-bit minus 4-bit",
                     "value": real[1, j] - real[0, j], "low": low, "high": high})
    table = pd.DataFrame(rows)
    table.to_csv(S.WORK / "phase7_precision.csv", index=False)
    get = lambda v: table[(table.measure == names[0]) & (table.version == v)].iloc[0]
    agree = {f"{a}, {b}": float(spearmanr(s["4-bit"][m & n], s["16-bit"][m & n])[0])
             for a, m in (("women", women), ("men", ~women)) for b, n in (("sick", y), ("healthy", ~y))}
    x = get("16-bit minus 4-bit")
    note = {"sick": int(y.sum()), "healthy": int((~y).sum()),
            "rank_agreement": {"all": float(spearmanr(*s.values())[0]), **agree},
            "difference_persists_at_16_bit": bool(get("16-bit").low > 0),
            "compression_changed_the_difference": bool(x.low > 0 or x.high < 0)}
    text = json.dumps(note, indent=1)
    (S.WORK / "phase7_precision.json").write_text(text)
    print(table.round(4).to_string(), text, "RESULT: 16-bit check done", sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--try", type=int, dest="few")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not a.report:
        score(a.few)
    if not a.few:
        report()
