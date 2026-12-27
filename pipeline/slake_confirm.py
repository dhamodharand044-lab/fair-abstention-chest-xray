"""Full-size check of the SLAKE matches. No GPU, about 5 minutes, after slake_match.py.

    python slake_confirm.py

Why it exists: slake_match.py missed its own preset test. It found only 49% of altered (cropped,
smaller, compressed) copies above its mark, where 99% was required. By its rule the method may
not be used alone. But all 179 SLAKE chest X-rays had a match with a correlation of 0.9999996 or
more, so the pictures seem to be unaltered copies, for which that test is not needed. This was
seen before any result by sex or age. The rule below was written after seeing it, and before
any full-size comparison was made:

1. Right pairs: every SLAKE chest X-ray and its match are compared pixel by pixel at SLAKE's own
   size. All of them need a correlation of 0.99 or more.
2. Wrong pairs: the same comparison with the most similar X-ray of any OTHER patient. All of
   them need to stay below 0.99.
3. If both hold, no SLAKE X-ray is left unfound, and the list is used. If a single one fails,
   the repeat without SLAKE patients is not run, and the report says so.
4. An NIH X-ray of another patient whose thumbnail also matches at 0.9999 or more would be a
   copy inside NIH. That patient is left out too.
"""
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

import settings as S
import slake_match as M

NEEDED, COPY = 0.99, 0.9999


def alike(a, b):
    """Correlation of all pixels and the mean difference in grey levels (0 to 255)."""
    a, b = a.convert("L"), b.convert("L")
    if a.size != b.size:
        b = b.resize(a.size, Image.LANCZOS)
    x, y = (np.asarray(i, np.float64).ravel() for i in (a, b))
    return float(np.corrcoef(x, y)[0, 1]), float(np.abs(x - y).mean()), a.size


def nih_pictures(wanted):
    out = {}
    for f in sorted((S.DATA / "nih" / "data").glob("*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(64, columns=["image_id", "image"]):
            for i, x in enumerate(b.column("image_id").to_pylist()):
                if str(x) in wanted:
                    out[str(x)] = b.column("image")[i].as_py()["bytes"]
    return {k: Image.open(io.BytesIO(v)) for k, v in out.items()}


def main():
    m = pd.read_csv(S.WORK / "slake_matches.csv", dtype={"nih_image": str, "patient_id": str})
    slake = M.slake_xrays()
    assert list(slake) == m.slake_picture.tolist()
    files = sorted((S.DATA / "nih" / "data").glob("*.parquet"))
    ids, people, small = [], [], []
    with ProcessPoolExecutor(4) as pool:
        for a, b, c, _ in pool.map(M.one_file, [(f, set()) for f in files]):
            ids += a
            people += b
            small.append(c)
    ids, people, nih = np.array(ids), np.array(people), np.concatenate(small)
    q = np.array([v for _, v in slake.values()])
    score, found = M.match(q, nih, people)
    assert (ids[found] == m.nih_image).all()
    other, rival = M.match(q, nih, people, m.patient_id.to_numpy())
    copies = {p for i in range(len(q)) for p in people[nih @ q[i] >= COPY]} - set(m.patient_id)

    pictures = nih_pictures(set(m.nih_image) | set(ids[rival]))
    with zipfile.ZipFile(M.FOLDER / M.FILES[3]) as z:
        where = {"/".join(n.split("/")[-2:]): n for n in z.namelist()}
        own = [Image.open(io.BytesIO(z.read(where[k]))) for k in m.slake_picture]
    right = [alike(a, pictures[k]) for a, k in zip(own, m.nih_image)]
    wrong = [alike(a, pictures[k])[0] for a, k in zip(own, ids[rival])]
    r = np.array([x[0] for x in right])
    ok = bool((m.correlation.to_numpy() > 0).all() and (r >= NEEDED).all()
              and max(wrong) < NEEDED)
    gone = set(m.patient_id) | copies
    study = pd.read_csv(S.WORK / "nih_study.csv", usecols=["image_id", "patient_id"],
                        dtype={"image_id": str, "patient_id": str})
    pd.DataFrame({"patient_id": sorted(gone)}).to_csv(S.WORK / "slake_patients.csv", index=False)
    note = {"confirmed": ok, "slake_chest_xrays": len(m),
            "right_pairs_lowest_correlation": float(r.min()),
            "right_pairs_largest_mean_difference_in_grey_levels": max(x[1] for x in right),
            "right_pairs_identical_in_every_pixel": sum(x[1] == 0 for x in right),
            "wrong_pairs_highest_correlation": max(wrong),
            "best_other_patient_thumbnail_correlation": float(other.max()),
            "picture_sizes": sorted({f"{x[2][0]}x{x[2][1]}" for x in right}),
            "copies_under_another_patient": len(copies), "patients_in_slake": len(gone),
            "study_patients_left_out": int(study.patient_id.isin(gone).sum()),
            "study_xrays_that_are_in_slake_themselves": int(study.image_id.isin(m.nih_image).sum())}
    text = json.dumps(note, indent=1)
    (S.WORK / "slake_confirm.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
