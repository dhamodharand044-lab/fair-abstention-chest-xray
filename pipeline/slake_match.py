"""Find the NIH patients whose X-rays are in SLAKE, which MedGemma was trained on. No GPU.

    python slake_match.py            downloads SLAKE's pictures once (212 MB), about 20 minutes

Every picture becomes a 48 x 48 grey thumbnail with mean 0 and spread 1. Two thumbnails are
compared by their correlation. Each SLAKE chest X-ray is compared with all NIH X-rays, not only
the ones we study, because we leave out patients and not pictures.

The mark is not chosen by eye. It comes from 1,000 NIH X-rays compared with those of all OTHER
patients: 99% of these wrong matches must fall below it. A second test makes 1,000 altered NIH
copies (smaller, 2% cropped, JPEG): at least 99% must find their own original above the mark,
or the method is not used. The best match above the mark counts, also when it is doubtful:
leaving out one patient too many is harmless.

Never reads sex or age. Pictures stay on the laptop; only counts are printed.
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

FOLDER, SIDE, TESTS = S.DATA / "slake", 48, 1000
FILES = ("train.json", "validation.json", "test.json", "imgs.zip")


def thumbnail(im):
    a = np.asarray(im.convert("L").resize((SIDE, SIDE), Image.BOX), np.float32).ravel()
    return (a - a.mean()) / (a.std() * SIDE + 1e-6)        # the product of two is a correlation


def altered(im):
    w, h = im.size
    im = im.convert("L").crop((w // 50, h // 50, w - w // 50, h - h // 50)).resize((512, 512))
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=75)
    return Image.open(buffer)


def one_file(job):
    path, wanted = job
    ids, people, small, copies = [], [], [], {}
    for batch in pq.ParquetFile(path).iter_batches(
            64, columns=["image_id", "patient_id", "image"]):
        for r in batch.to_pylist():
            im = Image.open(io.BytesIO(r["image"]["bytes"]))
            if str(r["image_id"]) in wanted:
                copies[str(r["image_id"])] = thumbnail(altered(im))
            ids.append(str(r["image_id"]))
            people.append(str(r["patient_id"]))
            small.append(thumbnail(im))
    return ids, people, np.array(small, np.float32), copies


def slake_xrays():
    """Chest X-rays in SLAKE: {picture number: (part of SLAKE, thumbnail)}."""
    if not all((FOLDER / f).exists() for f in FILES):
        from huggingface_hub import hf_hub_download
        for f in FILES:
            hf_hub_download("BoKelvin/SLAKE", f, repo_type="dataset", local_dir=FOLDER)
    part = {}
    for f in FILES[:3]:
        for q in json.loads((FOLDER / f).read_text(encoding="utf-8")):
            if q["modality"].replace("-", "").lower() == "xray":
                part[q["img_name"]] = f.split(".")[0]
    with zipfile.ZipFile(FOLDER / FILES[3]) as z:
        where = {"/".join(n.split("/")[-2:]): n for n in z.namelist()}
        return {k: (p, thumbnail(Image.open(io.BytesIO(z.read(where[k])))))
                for k, p in sorted(part.items())}


def match(queries, nih, people, not_from=None):
    """Best correlation and its row, for each query. `not_from` skips that patient's own X-rays."""
    best = np.empty(len(queries)), np.empty(len(queries), int)
    for i in range(0, len(queries), 100):
        c = queries[i:i + 100] @ nih.T
        if not_from is not None:
            c[not_from[i:i + 100, None] == people[None]] = -1
        best[1][i:i + 100] = c.argmax(axis=1)
        best[0][i:i + 100] = c.max(axis=1)
    return best


def main():
    slake = slake_xrays()
    files = sorted((S.DATA / "nih" / "data").glob("*.parquet"))
    every = pd.concat([pd.read_parquet(f, columns=["image_id"]) for f in files]).image_id.astype(str)
    wanted = set(every.sample(min(TESTS, len(every)), random_state=S.SEED))
    ids, people, small, copies = [], [], [], {}
    with ProcessPoolExecutor(4) as pool:
        for i, (a, b, c, d) in enumerate(pool.map(one_file, [(f, wanted) for f in files]), 1):
            ids += a
            people += b
            small.append(c)
            copies.update(d)
            print(f"{i} of {len(files)} NIH files read", flush=True)
    ids, people, nih = np.array(ids), np.array(people), np.concatenate(small)
    row = {x: i for i, x in enumerate(ids)}
    rows = np.array([row[x] for x in copies])

    wrong, _ = match(nih[rows], nih, people, people[rows])
    mark = float(np.quantile(wrong, 0.99))
    score, found = match(np.array(list(copies.values())), nih, people)
    recovered = float(((score > mark) & (people[found] == people[rows])).mean())

    score, found = match(np.array([v for _, v in slake.values()]), nih, people)
    hit = score > mark
    study = pd.read_csv(S.WORK / "nih_study.csv", usecols=["patient_id"],
                        dtype={"patient_id": str}).patient_id
    out = pd.DataFrame({"slake_picture": list(slake), "part": [p for p, _ in slake.values()],
                        "correlation": score, "nih_image": ids[found],
                        "patient_id": people[found], "matched": hit})
    out.to_csv(S.WORK / "slake_matches.csv", index=False)               # stays on the laptop
    gone = set(out[hit].patient_id)
    note = {"mark": mark, "altered_copies_recovered": recovered, "method_ok": recovered >= 0.99,
            "slake_chest_xrays": len(out), "matched": int(hit.sum()),
            "matched_in_slake_training_part": int((hit & (out.part == "train")).sum()),
            "correlation_of_matches_lowest_and_median":
                [float(score[hit].min()), float(np.median(score[hit]))] if hit.any() else None,
            "patients_matched": len(gone), "study_patients_left_out": int(study.isin(gone).sum())}
    text = json.dumps(note, indent=1)
    (S.WORK / "slake_match.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
