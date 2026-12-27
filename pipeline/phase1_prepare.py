"""Phase 1: build the patient tables, count sick patients per group, save sample X-rays.

    python phase1_prepare.py
"""
import pandas as pd

import settings as S
from data import (SOURCES, assign_splits, eligible, nih_table, one_per_patient, read_images,
                  rsna_labels, taix_table)
from fair_abstention import min_positives, positives_needed

GOOD = positives_needed(0.10, 0.20)        # sick patients per group to see 10% against 20%


def counts(t, findings, dataset):
    rows = []
    for axis in ("sex", "age_group"):
        for f in findings:
            for g, x in t.groupby(axis):
                y = x[f].dropna()
                rows.append({"dataset": dataset, "finding": f, "axis": axis, "group": g,
                             "patients": len(y), "sick": int(y.sum()),
                             "sick_share": round(y.mean(), 4)})
    c = pd.DataFrame(rows)
    floor = min_positives(0.10, 0.05 / (2 * 3 * len(findings))) * S.N_FOLDS / (S.N_FOLDS - 1)
    c["use"] = ["main" if n >= GOOD else "wide interval" if n >= floor else "too few"
                for n in c.sick]
    return c


def sample_sheet(t, name, k=12):
    """Contact sheet, so that a person can see the X-rays were decoded properly."""
    from PIL import Image
    pick = t.sample(min(k, len(t)), random_state=S.SEED)
    sheet = Image.new("RGB", (4 * 260, 3 * 260))
    for i, (_, im) in enumerate(read_images(pick, *SOURCES[name])):
        im.thumbnail((256, 256))
        sheet.paste(im, ((i % 4) * 260, (i // 4) * 260))
    sheet.save(S.WORK / f"phase1_sample_{name}.png")


def main():
    S.WORK.mkdir(exist_ok=True)
    nih, taix, rsna = nih_table(), taix_table(), rsna_labels()
    flow = [("NIH", "X-rays", len(nih)), ("NIH", "patients", nih.patient_id.nunique()),
            ("TAIX-Ray", "X-rays", len(taix)), ("TAIX-Ray", "patients", taix.patient_id.nunique()),
            ("RSNA", "X-rays with a final reading", len(rsna))]

    read = nih.merge(rsna, on="image_id", validate="one_to_one")
    flow.append(("RSNA", "matched to an NIH X-ray", len(read)))
    read["Lung opacity"] = (read.rsna == "Lung Opacity").astype(float)

    sets = {"nih": (nih, list(S.NIH_FINDINGS)), "rsna": (read, ["Lung opacity"]),
            "taix": (taix, list(S.TAIX_FINDINGS))}
    tables = []
    for name, (t, findings) in sets.items():
        adults = eligible(t)
        study = assign_splits(one_per_patient(adults))
        assert study.patient_id.is_unique and study.fold.between(0, S.N_FOLDS - 1).all()
        flow += [(name, "adult X-rays", len(adults)), (name, "study patients", len(study))]
        study.to_csv(S.WORK / f"{name}_study.csv", index=False)
        tables.append(counts(study, findings, name))
        sample_sheet(study, name)

    c = pd.concat(tables, ignore_index=True)
    c.to_csv(S.WORK / "phase1_counts.csv", index=False)
    flow = pd.DataFrame(flow, columns=["dataset", "step", "n"])
    flow.to_csv(S.WORK / "phase1_flow.csv", index=False)
    views = pd.concat([pd.read_csv(S.WORK / f"{n}_study.csv", usecols=["view", "age", "sex"])
                       .assign(dataset=n) for n in sets])
    summary = views.groupby("dataset").agg(median_age=("age", "median"), min_age=("age", "min"),
                                           max_age=("age", "max"),
                                           female=("sex", lambda x: (x == "Female").mean()),
                                           ap_view=("view", lambda x: (x == "AP").mean())).round(3)
    summary.to_csv(S.WORK / "phase1_summary.csv")
    for x in (flow, summary, c):
        print(x.to_string(), "\n")


if __name__ == "__main__":
    main()
