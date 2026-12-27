"""Phase 3: score every study X-ray. Stop it any time; the same command carries on.

    python phase3_run.py --model medgemma --try 5     (a short test; saves nothing for the study)
    python phase3_run.py --model medgemma
    python phase3_run.py --check
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import infer
import settings as S
from data import SOURCES, read_images

KEEP = ["image_id", "file", "row_group", "row"]


def sources_for(model):
    return ["nih"] if model in S.COMPARE_MODELS else ["nih", "taix"]


def compare_sample():
    """NIH sample for the comparison models: every sick patient, and some of the others.

    Miss and rescue rates come from sick patients only, so nothing is lost there. `weight`
    restores the true share of healthy patients wherever that matters.
    """
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str})
    sick = t[list(S.NIH_FINDINGS)].max(axis=1) == 1
    well = t[~sick]
    pick = well.sample(min(S.COMPARE_HEALTHY, len(well)), random_state=S.SEED)
    return pd.concat([t[sick].assign(weight=1.0), pick.assign(weight=len(well) / len(pick))]) \
        .sort_values(["file", "row_group", "row"])


def images_for(source, model=S.MAIN_MODEL):
    """NIH and RSNA are the same collection, so an X-ray in both is scored once."""
    if model in S.COMPARE_MODELS:
        return compare_sample()[KEEP] if source == "nih" else pd.DataFrame(columns=KEEP)
    names = ["nih", "rsna"] if source == "nih" else ["taix"]
    return pd.concat([pd.read_csv(S.WORK / f"{n}_study.csv", usecols=KEEP, dtype={"image_id": str})
                      for n in names]) \
        .drop_duplicates("image_id")


def score_file(model, source):
    return S.WORK / f"scores_{model}_{source}.csv"


def weighted_auroc(s, y, w):
    """Chance that a sick patient outscores a healthy one, ties counted as half."""
    if not (y == 1).any() or not (y == 0).any():
        return np.nan
    d = pd.DataFrame({"s": s, "sick": w * (y == 1), "well": w * (y == 0)}).groupby("s").sum()
    below = d.well.cumsum() - d.well / 2
    return float((d.sick * below).sum() / (d.sick.sum() * d.well.sum()))


def pilot_auroc(model, finding):
    """The quick test's value on the real patient mix, or nothing if it was not measured."""
    path = S.WORK / f"phase2_auroc_{model}.csv"
    if not path.exists():
        return np.nan
    t = pd.read_csv(path).set_index("finding")
    return t.natural_mix.get(finding, np.nan)


def check():
    """Stage 1 gate: complete, clean and no worse than the pilot."""
    rows = []
    for m in S.MAIN_RUN_MODELS:
        for name, source, findings in (("nih", "nih", list(S.NIH_FINDINGS)),
                                       ("rsna", "nih", ["Lung opacity"]),
                                       ("taix", "taix", list(S.TAIX_FINDINGS))):
            if m in S.COMPARE_MODELS and name != "nih":
                continue
            if not score_file(m, source).exists():
                rows.append({"model": m, "data": name, "problem": "not run"})
                continue
            s = infer.load_scores(score_file(m, source))
            t = compare_sample() if m in S.COMPARE_MODELS else \
                pd.read_csv(S.WORK / f"{name}_study.csv", dtype={"image_id": str}) \
                .assign(weight=1.0)
            d = t.merge(s, on="image_id", how="left")
            for f in findings:
                k = d[f].notna()
                x = d.loc[k, f"{f}|mean"]
                missing = int((~np.isfinite(x)).sum())
                value = np.nan if missing else weighted_auroc(x, d.loc[k, f], d.weight[k])
                pilot = pilot_auroc(m, f) if name == "nih" else np.nan
                mass = d.answer_mass.median()
                problem = "missing scores" if missing else "answers are not yes or no" \
                    if mass < 0.80 else "over 0.05 from the quick test" \
                    if abs(value - pilot) > 0.05 else ""
                rows.append({"model": m, "data": name, "finding": f, "patients": int(k.sum()),
                             "missing": missing, "answer_mass": round(mass, 3),
                             "rating_mass": round(d["mass|rating"].median(), 3),
                             "auroc": round(value, 3), "quick_test": round(pilot, 3),
                             "problem": problem})
    out = pd.DataFrame(rows)
    out.to_csv(S.WORK / "phase3_check.csv", index=False)
    print(out.to_string())
    print("RESULT:", "all checks passed" if (out.problem == "").all() else "not finished, or look "
          "at the problem column")


def stay_awake():
    """Ask Windows not to sleep while this program runs. No setting on the laptop is changed."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def note_down(model, scorer):
    """Keep the exact settings, code and versions behind these scores."""
    here = Path(__file__).resolve().parent
    note = {"model": S.MODELS[model], "wording": infer.WORDING + scorer.stamp,
            "model_version": getattr(scorer.model.config, "_commit_hash", None),
            "libraries": {k: version(k) for k in ("torch", "transformers", "bitsandbytes")},
            "code": {f: hashlib.sha256((here / f).read_bytes()).hexdigest()[:12]
                     for f in ("settings.py", "infer.py", "data.py", "phase3_run.py")},
            "settings": (here / "settings.py").read_text(encoding="utf-8")}
    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    (S.WORK / f"phase3_started_{model}_{now}.json").write_text(json.dumps(note, indent=1),
                                                             encoding="utf-8")


def short_test(model, scorer, n):
    """A few X-rays from each source, to a file of its own. No label, sex or age is read."""
    path = S.WORK / f"phase3_try_{model}.csv"
    for source in sources_for(model):
        t = images_for(source, model)
        saved = infer.finished(score_file(model, source), scorer.stamp)
        path.unlink(missing_ok=True)
        few = t.sample(min(n, len(t)), random_state=S.SEED)
        _, sec = infer.run(scorer, lambda done: read_images(few, *SOURCES[source]), path)
        d = pd.read_csv(path, dtype={"image_id": str})
        ok = len(d) == len(few) and set(d.image_id) == set(few.image_id) \
            and np.isfinite(d[infer.SCORE_COLS + infer.RATE_COLS]).all(axis=None) \
            and d[infer.SCORE_COLS].std().min() > 0
        print(f"{source}: {len(t)} X-rays in the main run, {len(saved)} already saved; "
              f"{t.image_id.duplicated().sum()} repeated ids; {len(d)} tried at {sec:.2f} s each; "
              f"lowest answer share {d[infer.MASS_COLS].min(axis=None):.3f}; "
              f"{'ok' if ok else 'PROBLEM'}")
    path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=S.MAIN_RUN_MODELS)
    p.add_argument("--try", type=int, dest="few", metavar="N",
                   help="only test N X-rays from each source")
    p.add_argument("--source", choices=["nih", "taix"], help="default: both")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        return check()
    if not a.model:
        p.error("--model is needed, unless you use --check")
    scorer = infer.load(a.model)
    if a.few:
        return short_test(a.model, scorer, a.few)
    stay_awake()
    note_down(a.model, scorer)
    for source in [a.source] if a.source else sources_for(a.model):
        t = images_for(source, a.model)
        n, sec = infer.run(scorer, lambda done: read_images(
            t[~t.image_id.isin(done)], *SOURCES[source]), score_file(a.model, source))
        print(f"{source}: {n} new X-rays at {sec:.2f} s each, {len(t)} in total")


if __name__ == "__main__":
    main()
