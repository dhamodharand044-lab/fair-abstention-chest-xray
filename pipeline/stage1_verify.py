"""Second look at the phase 3 scores, for the stage 1 report. About two minutes, no GPU.

    python stage1_verify.py

It works the accuracy out again in a different way from phase3_run.py, adds 95% ranges, compares
the X-rays that were scored both in the quick test and in the main run, and looks up the exact
model versions. It never reads sex or age, and prints and saves only summary numbers.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import infer
import settings as S
from phase2_pilot import pilot_sample

RESAMPLES = 500
VALUES = [*infer.SCORE_COLS, *infer.RATE_COLS]


def pair_share(sick, well, w_sick, w_well):
    """Share of (sick, healthy) pairs in which the sick patient scores higher, by counting."""
    order = np.argsort(well)
    well, total = well[order], np.concatenate([[0], np.cumsum(w_well[order])])
    below = total[np.searchsorted(well, sick, "left")]
    up_to = total[np.searchsorted(well, sick, "right")]
    return float((w_sick * (below + up_to) / 2).sum() / (w_sick.sum() * total[-1]))


def with_range(d, finding, rng):
    sick, well = (d[d[finding] == k] for k in (1, 0))
    a = [x.to_numpy(float) for x in (sick.score, well.score, sick.weight, well.weight)]
    boot = []
    for _ in range(RESAMPLES):
        i, j = (rng.integers(len(x), size=len(x)) for x in (sick, well))
        boot.append(pair_share(a[0][i], a[1][j], a[2][i], a[3][j]))
    out = {"sick": len(sick), "healthy": len(well), "auroc": pair_share(*a),
           "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)}
    if d.weight.nunique() == 1:         # the textbook formula, as a third way
        r = rankdata(np.concatenate(a[:2]))[:len(sick)].sum()
        out["rank_formula"] = (r - len(sick) * (len(sick) + 1) / 2) / (len(sick) * len(well))
    return out


def model_versions():
    from huggingface_hub.constants import HF_HUB_CACHE
    out = {}
    for m in ("medgemma", "gemma", "qwen"):
        ref = f"{HF_HUB_CACHE}/models--{S.MODELS[m].replace('/', '--')}/refs/main"
        try:
            with open(ref) as fh:
                out[S.MODELS[m]] = fh.read().strip()
        except OSError:
            out[S.MODELS[m]] = "not found"
    return out


def main():
    rng, rows, same = np.random.default_rng(S.SEED), [], {}
    pilot = pilot_sample()[["image_id", *S.NIH_FINDINGS]].astype({"image_id": str})
    for m, data, source, findings in (
            ("medgemma", "nih", "nih", S.NIH_FINDINGS),
            ("medgemma", "rsna", "nih", ["Lung opacity"]),
            ("medgemma", "taix", "taix", S.TAIX_FINDINGS), ("qwen", "nih", "nih", S.NIH_FINDINGS)):
        raw = pd.read_csv(S.WORK / f"scores_{m}_{source}.csv", dtype={"image_id": str})
        t = pd.read_csv(S.WORK / f"{data}_study.csv", dtype={"image_id": str},
                        usecols=["image_id", *findings]).merge(raw, on="image_id",
                                                               validate="one_to_one")
        if data == "nih":
            t["any"] = t[list(findings)].max(axis=1)
            everyone = pd.read_csv(S.WORK / "nih_study.csv", usecols=list(findings)).max(axis=1)
            size = everyone.value_counts()
            old = pd.read_csv(S.WORK / f"phase2_scores_{m}.csv", dtype={"image_id": str})
            both = old.merge(raw, on="image_id", suffixes=("_quick", "_main"))
            a, b = (both[[c + x for c in VALUES]].to_numpy() for x in ("_quick", "_main"))
            same[m] = {"xrays_in_both": len(both), "largest_difference": float(np.abs(a - b).max()),
                       "rank_agreement": float(spearmanr(a.ravel(), b.ravel())[0]),
                       "same_wording": bool((both.wording_quick == both.wording_main).all())}
        for f in findings:
            d = t[t[f].notna()].assign(
                score=lambda x: x[[f"{f}|{i}" for i in range(len(S.PROMPTS))]].mean(axis=1))
            parts = {"all": d}
            if data == "nih":
                parts["without the 2,000 quick-test patients"] = d[~d.image_id.isin(pilot.image_id)]
            for name, p in parts.items():
                p = p.assign(weight=p["any"].map(size / p["any"].value_counts())
                             if data == "nih" else 1.0)
                rows.append({"model": m, "data": data, "finding": f, "patients": name,
                             **with_range(p, f, rng)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(S.WORK / "stage1_verify.csv", index=False)
    note = {"same_xrays_scored_twice": same, "model_versions": model_versions()}
    (S.WORK / "stage1_verify.json").write_text(json.dumps(note, indent=1))
    print(out.to_string(), json.dumps(note, indent=1), sep="\n")


if __name__ == "__main__":
    main()
