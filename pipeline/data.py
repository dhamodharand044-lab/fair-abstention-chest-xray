"""Read the three datasets and build one-X-ray-per-patient tables.

Only the small columns are read to build the tables. X-rays are streamed later by
`read_images`, one parquet row group at a time, so memory stays low.
"""
import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import settings as S


def scan(folder, pattern, columns):
    """Read `columns` from every shard and note where each row's X-ray is stored."""
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {folder / pattern}")
    parts = []
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=columns).to_pandas()
            parts.append(t.assign(file=f.name, row_group=rg, row=np.arange(len(t))))
    return pd.concat(parts, ignore_index=True)


def age_group(years):
    return pd.cut(years, S.AGE_BINS, labels=S.AGE_NAMES, right=False).astype(object)


def nih_table():
    cols = ["label_names", "image_id", "fold", "patient_id", "patient_age", "patient_sex",
            "view_position"]
    d = scan(S.DATA / "nih" / "data", "*.parquet", cols)
    found = [set(x) for x in d.label_names]
    out = pd.DataFrame({
        "image_id": d.image_id, "patient_id": d.patient_id.astype(str),
        "age": d.patient_age.astype(float), "sex": d.patient_sex.map({"M": "Male", "F": "Female"}),
        "view": d.view_position, "official_split": d.file.str.split("-").str[0],
        "file": d.file, "row_group": d.row_group, "row": d.row,
        "n_labels": [len(x) for x in found]})
    for ours, theirs in S.NIH_FINDINGS.items():
        out[ours] = [float(theirs in x) for x in found]
    # nearest NIH equivalent of RSNA's "lung opacity", used only to compare the two labels
    out["nih_opacity"] = [float(bool(x & {"Infiltration", "Consolidation", "Pneumonia"}))
                          for x in found]
    return finish(out)


def taix_table():
    grades = [c for cols in S.TAIX_FINDINGS.values() for c in cols] + ["PulmonaryCongestion"]
    d = scan(S.DATA / "taix" / "data", "test-*.parquet",
             ["UID", "PatientID", "StudyDate", "Age", "Sex", *grades])
    out = pd.DataFrame({
        "image_id": d.UID, "patient_id": d.PatientID.astype(str),
        "age": d.Age / 365.25,                      # stored in days
        "sex": d.Sex.map({"M": "Male", "F": "Female"}), "view": "AP",
        "study_date": d.StudyDate.astype(str), "file": d.file, "row_group": d.row_group,
        "row": d.row})
    for name, cols in S.TAIX_FINDINGS.items():
        worst = d[cols].max(axis=1)
        out[name + " grade"] = worst
        out[name] = np.where(worst >= S.TAIX_PRESENT, 1.0,
                             np.where(worst == S.TAIX_UNSURE, np.nan, 0.0))
    return finish(out)


def finish(t):
    t["age_group"] = age_group(t.age)
    return t


def rsna_labels():
    """Radiologists' final reading of each RSNA image, keyed by the NIH image id."""
    folder = S.DATA / "rsna"
    notes = json.loads(next(folder.glob("*annotations*.json")).read_text(encoding="utf-8"))
    links = json.loads(next(folder.glob("*mappings*.json")).read_text(encoding="utf-8"))
    final = next(g for g in notes["labelGroups"] if g["name"] == "Calculated")
    names = {x["id"]: x["name"].strip() for x in final["labels"]}
    marks = pd.DataFrame([(a["StudyInstanceUID"], names[a["labelId"]])
                          for d in notes["datasets"] for a in d["annotations"]
                          if a["labelId"] in names], columns=["study", "rsna"]).drop_duplicates()
    if marks.study.duplicated().any():
        raise ValueError("an RSNA study has two different final readings")
    ids = pd.DataFrame([(x["StudyInstanceUID"], x["img_id"].rsplit(".", 1)[0], x["subset_group"])
                        for x in links], columns=["study", "image_id", "rsna_readers"])
    return ids.merge(marks, on="study").drop(columns="study")


def eligible(t):
    return t[(t.age >= S.MIN_AGE) & (t.age <= 110) & t.sex.notna()].copy()


def one_per_patient(t, seed=S.SEED):
    return (t.sample(frac=1, random_state=seed).drop_duplicates("patient_id")
            .sort_values(["file", "row_group", "row"]).reset_index(drop=True))


def assign_splits(t, seed=S.SEED):
    """Five folds of patients, balanced within each sex-by-age cell."""
    rng = np.random.default_rng(seed)
    t = t.copy()
    t["fold"] = -1
    for _, idx in t.groupby(["sex", "age_group"]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        t.loc[idx, "fold"] = (np.arange(len(idx)) + rng.integers(S.N_FOLDS)) % S.N_FOLDS
    return t


def to_rgb(raw):
    """8-bit images pass through. 16-bit ones (TAIX-Ray keeps native ranges) are windowed to
    their own 0.5-99.5 percentiles; a plain convert('RGB') would turn them white."""
    from PIL import Image
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("L", "RGB", "RGBA", "P", "LA"):
        return im.convert("RGB")
    a = np.asarray(im).astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return Image.fromarray(a.astype(np.uint8)).convert("RGB")


def read_images(manifest, folder, column):
    """Yield (manifest row, RGB image), opening each row group once."""
    for (file, rg), part in manifest.groupby(["file", "row_group"], sort=True):
        col = pq.ParquetFile(folder / file).read_row_group(rg, columns=[column]).column(column)
        for r in part.itertuples(index=False):
            yield r, to_rgb(col[r.row].as_py()["bytes"])


SOURCES = {"nih": (S.DATA / "nih" / "data", "image"), "rsna": (S.DATA / "nih" / "data", "image"),
           "taix": (S.DATA / "taix" / "data", "Image")}
