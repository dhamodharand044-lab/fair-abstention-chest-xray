"""Phase 2: is the model usable, and is the fast laptop method faithful?

    python phase2_pilot.py --model medgemma

It never looks at sex or age, so the main results stay unseen until the plan is frozen.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import infer
import settings as S
from data import SOURCES, read_images
from fair_abstention import auroc
from phase3_run import images_for, sources_for, weighted_auroc

FINDINGS = list(S.NIH_FINDINGS)


def pilot_sample(n=2000):
    """Half with at least one of the four findings, half with none.

    `weight` restores the true share of each half among all study patients.
    """
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"patient_id": str})
    sick = t[FINDINGS].max(axis=1) == 1
    return pd.concat([t[m].sample(n // 2, random_state=S.SEED)
                      .assign(any_finding=k, weight=m.sum() / (n // 2))
                      for k, m in ((1, sick), (0, ~sick))]) \
        .sample(frac=1, random_state=S.SEED)


def technical_checks(scorer, sample, k=10):
    """Fast path against the ordinary way, and the same X-ray twice."""
    out = {}
    pictures = [im for _, im in read_images(sample.head(k), *SOURCES["nih"])]
    if hasattr(scorer, "tokens_match"):
        out["tokens_match"] = all(scorer.tokens_match(im) for im in pictures[:2])
    n = len(infer.SCORE_COLS)
    a = np.array([scorer.score(im)[:n] for im in pictures])
    b = np.array([scorer.score(im)[:n] for im in pictures[:3]])
    start = time.time()
    plain = np.array([scorer.score(im, fast=False)[:n] for im in pictures])
    out["ordinary_seconds"] = round((time.time() - start) / len(pictures), 2)
    out["repeat_max_diff"] = float(np.abs(a[:3] - b).max())
    out["fast_vs_ordinary_max_diff"] = float(np.abs(a - plain).max())
    out["fast_vs_ordinary_rank_agreement"] = float(spearmanr(a.ravel(), plain.ravel())[0])
    # what the study uses is the mean over the wordings, so judge the error there
    fa, pa = (x.reshape(len(x), -1, len(S.PROMPTS)).mean(axis=2) for x in (a, plain))
    out["error_of_mean_score"] = float(np.sqrt(((fa - pa) ** 2).mean()))
    out["spread_between_xrays"] = float(pa.std(axis=0, ddof=1).mean())
    return out


def results(scores, sample):
    """AUROC in the test mix (half sick) and in the natural mix of the study patients.

    In the test mix, the X-rays without a finding are crowded with other findings, which the
    main run's patients are not. The natural mix is what phases 3 to 6 work with.
    """
    d = scores.merge(sample, on="image_id", validate="one_to_one")
    halves = [np.flatnonzero(d.any_finding == k) for k in (0, 1)]
    rows = []
    for f in FINDINGS:
        s, y, w = d[f"{f}|mean"], d[f].astype(int), d.weight
        rng, test, natural = np.random.default_rng(S.SEED), [], []
        for _ in range(500):
            i = np.concatenate([rng.choice(h, len(h)) for h in halves])
            test.append(auroc(s.values[i], y.values[i]))
            natural.append(weighted_auroc(*(x.iloc[i].reset_index(drop=True) for x in (s, y, w))))
        row = {"finding": f, "sick": int(y.sum())}
        for name, value, boot in (("test_mix", auroc(s, y), test),
                                  ("natural_mix", weighted_auroc(s, y, w), natural)):
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            row |= {name: value, name + "_low": lo, name + "_high": hi}
        rows.append(row | {"one_prompt": weighted_auroc(d[f"{f}|first"], y, w),
                           "rating": weighted_auroc(d[f"{f}|rating"], y, w),
                           "prompt_spread": d[f"{f}|spread"].mean()})
    return pd.DataFrame(rows).round(4)


def verdict(table, checks, mass):
    """`mass`: median share on valid answers, for each yes/no wording and then the rating."""
    rules = {
        # the first wording of the rule did not say which mix; both are always reported
        "3 of 4 findings at AUROC 0.70 or more, test mix": (table.test_mix >= 0.70).sum() >= 3,
        "3 of 4 findings at AUROC 0.70 or more, natural mix":
            (table.natural_mix >= 0.70).sum() >= 3,
        "yes/no answers hold at least 80% of the probability": min(mass[:-1]) >= 0.80,
        "rating digits hold at least 80% (if not, only the rating is dropped)": mass[-1] >= 0.80,
        "fast method ranks answers as the ordinary one does (0.99 or more)":
            checks["fast_vs_ordinary_rank_agreement"] >= 0.99,
        "fast method error is at most 10% of the spread between X-rays":
            checks["error_of_mean_score"] <= 0.10 * checks["spread_between_xrays"],
        "same X-ray twice gives the same score (within 0.05)": checks["repeat_max_diff"] <= 0.05,
        "prompt tokens identical": checks.get("tokens_match", True)}
    return {k: bool(v) for k, v in rules.items()}


def compare_precision(model, sample):
    """What does 4-bit loading change? Same X-rays, 4-bit against 16-bit."""
    four, full = (infer.load_scores(S.WORK / f"phase2_scores_{model}{x}.csv")
                  .set_index("image_id") for x in ("", "_16bit"))
    both = four.index.intersection(full.index)
    truth = sample.set_index("image_id").loc[both]
    rows = [{"finding": f, "xrays": len(both),
             "rank_agreement": spearmanr(four.loc[both, f"{f}|mean"],
                                         full.loc[both, f"{f}|mean"])[0],
             "auroc_4bit": auroc(four.loc[both, f"{f}|mean"], truth[f]),
             "auroc_16bit": auroc(full.loc[both, f"{f}|mean"], truth[f])} for f in FINDINGS]
    out = pd.DataFrame(rows).round(3)
    out.to_csv(S.WORK / f"phase2_precision_{model}.csv", index=False)
    print(out.to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(S.MODELS))
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--full-precision", action="store_true",
                   help="after the 4-bit run: 100 of the same X-rays with 16-bit weights")
    p.add_argument("--report-only", action="store_true",
                   help="work the results out again from saved scores; no model is run")
    a = p.parse_args()
    tag = a.model + ("_16bit" if a.full_precision else "")
    sample = pilot_sample(a.n)
    if a.full_precision:                # the first X-rays that the 4-bit run has scored
        have = infer.load_scores(S.WORK / f"phase2_scores_{a.model}.csv").image_id
        sample = sample[sample.image_id.isin(have)].head(100)
    if a.report_only:
        table = results(infer.load_scores(S.WORK / f"phase2_scores_{a.model}.csv"), sample)
        table.to_csv(S.WORK / f"phase2_both_mixes_{a.model}.csv", index=False)
        old = json.loads((S.WORK / f"phase2_report_{a.model}.json").read_text())
        print(table.to_string(), json.dumps(verdict(table, old, list(
            old["median_answer_mass"].values())), indent=1), sep="\n")
        return
    scorer = infer.load(a.model, four_bit=not a.full_precision)
    checks = {} if a.full_precision else technical_checks(scorer, sample)
    path = S.WORK / f"phase2_scores_{tag}.csv"
    _, seconds = infer.run(scorer, lambda done: read_images(
        sample[~sample.image_id.isin(done)], *SOURCES["nih"]), path)
    if a.full_precision:
        return compare_precision(a.model, sample)
    scores = infer.load_scores(path)
    table = results(scores, sample)
    mass = scores[infer.MASS_COLS].median().round(4)
    todo = sum(len(images_for(x, a.model)) for x in sources_for(a.model))
    report = {"model": tag, "seconds_per_xray": round(seconds, 3),
              "wording": infer.WORDING + getattr(scorer, "stamp", ""),
              "median_answer_mass": mass.to_dict(),
              "main_run_xrays": todo, "main_run_hours": round(todo * seconds / 3600, 1),
              **checks, "gate": verdict(table, checks, mass.tolist())}
    try:
        import torch
        if torch.cuda.is_available():
            report["peak_video_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except ImportError:
        pass
    table.to_csv(S.WORK / f"phase2_auroc_{tag}.csv", index=False)
    (S.WORK / f"phase2_report_{tag}.json").write_text(json.dumps(report, indent=1))
    print(table.to_string(), json.dumps(report, indent=1), sep="\n")


if __name__ == "__main__":
    main()
