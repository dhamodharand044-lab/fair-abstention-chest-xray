"""How Qwen3-VL's 4,000 patients without a target finding were picked. Under a minute, no GPU.

    python sample_check.py

Repeats the draw from its seed, compares it with the X-rays that were really scored, and counts
how many quick-test patients are in it. MedGemma scored everybody, so its scores show whether
the 4,000 look like all of them. Never reads sex or age, and prints only summary numbers.
"""
import json

import numpy as np
import pandas as pd

import settings as S
from phase2_pilot import weighted_auroc

FINDINGS = list(S.NIH_FINDINGS)
QUICK = 1000                    # quick-test patients without a finding


def main():
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str},
                    usecols=["image_id", "view", "n_labels", *FINDINGS])
    sick = t[FINDINGS].max(axis=1) == 1
    well = t[~sick]
    pick = well.sample(S.COMPARE_HEALTHY, random_state=S.SEED).image_id.tolist()
    quick = well.sample(QUICK, random_state=S.SEED).image_id.tolist()
    scored = pd.read_csv(S.WORK / "scores_qwen_nih.csv", dtype={"image_id": str},
                         usecols=["image_id"]).image_id
    pilot = set(pd.read_csv(S.WORK / "phase2_scores_qwen.csv", dtype={"image_id": str},
                            usecols=["image_id"]).image_id)
    out = {
        "patients_with_a_finding": int(sick.sum()), "patients_without": len(well),
        "scored": len(scored), "scored_twice": int(scored.duplicated().sum()),
        "all_with_a_finding_scored": bool(set(t[sick].image_id) <= set(scored)),
        "same_4000_as_the_seeded_draw": set(scored) - set(t[sick].image_id) == set(pick),
        "same_1000_as_the_quick_test": pilot - set(t[sick].image_id) == set(quick),
        "quick_test_patients_inside_the_4000": len(set(quick) & set(pick)),
        "quick_test_is_the_first_1000_of_the_same_draw": quick == pick[:QUICK],
        "weight": len(well) / len(pick)}

    # the same draw rule with 2,000 other seeds: every patient should be picked equally often
    times = np.zeros(len(well))
    for seed in range(2000):
        times[np.random.RandomState(seed).choice(len(well), len(pick), replace=False)] += 1
    p = len(pick) / len(well)
    out["other_seeds"] = {"expected_share": p, "average_share": times.mean() / 2000,
                          "spread_against_chance": times.std() / np.sqrt(2000 * p * (1 - p))}

    # do the 4,000 look like everybody? distance in standard errors, for a draw without replacement
    s = pd.read_csv(S.WORK / "scores_medgemma_nih.csv", dtype={"image_id": str})
    s = t[["image_id"]].merge(s, on="image_id", validate="one_to_one")
    values = {f: s[[f"{f}|{i}" for i in range(len(S.PROMPTS))]].mean(axis=1) for f in FINDINGS}
    look = {**{f"MedGemma score, {f}": v for f, v in values.items()},
            "bedside view": (t["view"] == "AP").astype(float),
            "number of NIH labels": t.n_labels.astype(float)}
    inside, rows = t.image_id.isin(pick), []
    for name, v in look.items():
        everyone, chosen = v[~sick], v[inside]
        se = everyone.std() * np.sqrt((1 - p) / len(pick))
        rows.append({"what": name, "all_25294": everyone.mean(), "the_4000": chosen.mean(),
                     "standard_errors_apart": (chosen.mean() - everyone.mean()) / se})
    out["looks_like_everybody"] = rows
    out["medgemma_auroc"] = {
        f: {"all_patients": weighted_auroc(v, t[f], pd.Series(1.0, t.index)),
            "sample_with_weights": weighted_auroc(
                v[sick | inside], t[f][sick | inside],
                pd.Series(np.where(sick, 1.0, 1 / p), t.index)[sick | inside])}
        for f, v in values.items()}
    text = json.dumps(out, indent=1, default=float)
    (S.WORK / "sample_check.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
