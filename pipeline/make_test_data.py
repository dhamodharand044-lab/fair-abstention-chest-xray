"""Small stand-in datasets with the same columns as the real ones. No patient data.

    python make_test_data.py <empty folder>
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

NIH = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema",
       "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening",
       "Pneumonia", "Pneumothorax"]


def picture(rng, sixteen_bit):
    a = rng.random((64, 64))
    im = Image.fromarray((a * 9000 + 500).astype(np.uint16)) if sixteen_bit \
        else Image.fromarray((a * 255).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, "PNG" if sixteen_bit else "JPEG")
    return {"bytes": b.getvalue(), "path": None}


def shard(path, rows, group):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=group)


def make(root, patients=1200, seed=0):
    rng = np.random.default_rng(seed)
    nih, links, notes = {"train": [], "test": []}, [], []
    for p in range(patients):
        age, sex = int(rng.integers(5, 95)), "MF"[int(rng.random() < .45)]
        for k in range(int(rng.integers(1, 4))):
            lab = [i for i in range(14) if rng.random() < .15]
            iid = f"{p:08d}_{k:03d}"
            nih["test" if p % 10 == 0 else "train"].append({
                "image": picture(rng, False), "labels": lab, "label_names": [NIH[i] for i in lab],
                "image_id": iid, "fold": None if p % 10 == 0 else p % 10, "patient_id": p,
                "follow_up": k, "patient_age": age, "patient_sex": sex,
                "view_position": ["PA", "AP"][int(rng.random() < .4)]})
            if rng.random() < .5:
                links.append({"img_id": iid + ".png", "subset_group": 0, "StudyInstanceUID": iid,
                              "orig_labels": []})
                notes.append({"StudyInstanceUID": iid, "labelId": "L_" + "abc"[rng.integers(3)]})
    for s, rows in nih.items():
        shard(root / "nih" / "data" / f"{s}-00000-of-00001.parquet", rows, 100)
    g = lambda top: int(rng.integers(0, top))
    taix = [{"UID": f"u{p}_{k}", "Fold": 0, "Split": "test", "PatientID": f"h{p}",
             "PhysicianID": "d", "StudyDate": "2020-01-01", "Age": int(rng.integers(6000, 34000)),
             "Sex": "MF"[g(2)], "HeartSize": g(4), "PulmonaryCongestion": g(5),
             **{f"{f}_{s}": g(5) for f in ("PleuralEffusion", "PulmonaryOpacities", "Atelectasis")
                for s in ("Right", "Left")}, "Image": picture(rng, True)}
            for p in range(patients) for k in range(2)]
    shard(root / "taix" / "data" / "test-00000-of-00001.parquet", taix, 100)
    r = root / "rsna"
    r.mkdir()
    labels = [{"id": "L_a", "name": "Normal"}, {"id": "L_b", "name": "Lung Opacity"},
              {"id": "L_c", "name": "No Lung Opacity / Not Normal"}]
    (r / "x-annotations.json").write_text(json.dumps(
        {"labelGroups": [{"name": "Calculated", "labels": labels}],
         "datasets": [{"annotations": notes}]}))
    (r / "x-mappings.json").write_text(json.dumps(links))


if __name__ == "__main__":
    make(Path(sys.argv[1]))
