"""Phase 7 on made-up patients: python -m pytest -q test_stage3.py"""
import json

import numpy as np
import pandas as pd
import pytest

import settings as S
from test_stage2 import Here

T = list(S.TAIX_FINDINGS)
N = list(S.NIH_FINDINGS)


def people(n, rng, ages=(.3, .45, .25)):
    t = pd.DataFrame({"image_id": [f"{i:06d}" for i in range(n)], "patient_id": range(n),
                      "sex": np.where(rng.random(n) < .4, "Female", "Male"),
                      "age_group": rng.choice(S.AGE_NAMES, n, p=ages), "file": "x",
                      "row_group": 0, "row": range(n), "view": "AP", "n_labels": 0})
    t["age"] = t.age_group.map({"18-39": 30, "40-64": 50, "65+": 82})
    t["fold"] = t.groupby(["sex", "age_group"]).cumcount() % 5
    return t


def scores(t, sick, rng, move=0.0):
    out = {"image_id": t.image_id}
    for f in S.QUESTIONS:
        base = rng.normal(size=len(t)) + 2 * sick.get(f, np.zeros(len(t))) + move
        out |= {f"{f}|{i}": base + rng.normal(0, .1, len(t)) for i in range(5)}
        out[f"{f}|rating"] = 3
    return pd.DataFrame(out)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    old, S.WORK = S.WORK, tmp_path_factory.mktemp("work")
    assert S.ROOT not in S.WORK.parents                 # never the real results
    rng = np.random.default_rng(1)
    t = people(9000, rng)
    sick = {f: (rng.random(9000) < .12).astype(float) for f in N}
    sick["Lung opacity"] = (rng.random(9000) < .25).astype(float)
    x = scores(t, sick, rng)
    # men with pneumothorax score higher, so women are missed more often
    lift = 1.2 * ((t.sex == "Male") & (sick["Pneumothorax"] == 1))
    for i in range(5):
        x[f"Pneumothorax|{i}"] += lift
    t.assign(**{f: sick[f] for f in N}).to_csv(S.WORK / "nih_study.csv", index=False)
    x.to_csv(S.WORK / "scores_medgemma_nih.csv", index=False)
    y = sick["Lung opacity"]
    r = t.assign(**{"Lung opacity": y, "nih_opacity": np.where(rng.random(9000) < .15, 1 - y, y)})
    r.iloc[:5000].to_csv(S.WORK / "rsna_study.csv", index=False)
    x.to_csv(S.WORK / "phase7_scores_medgemma_16bit.csv", index=False)
    u = people(6000, rng, (.12, .38, .5))
    grades = {f: rng.choice(5, 6000, p=[.4, .1, .3, .15, .05]) for f in T}
    # this hospital's scores are 0.8 lower
    scores(u, {f: g >= 2 for f, g in grades.items()}, rng, -.8).to_csv(
        S.WORK / "scores_medgemma_taix.csv", index=False)
    u.assign(**{f + " grade": g for f, g in grades.items()}).to_csv(
        S.WORK / "taix_study.csv", index=False)
    pd.DataFrame([{"analysis": "main", "outcome": "silent_miss", "pair": p, "gap": .01,
                   "low": -.01, "high": .03} for p in ("Women minus men", "65+ minus 18-39")]) \
        .to_csv(S.WORK / "phase4_tests.csv", index=False)
    yield S.WORK
    S.WORK = old


def test_whole_block(folder, monkeypatch, tmp_path, capsys):
    import phase7_freeze as Z
    import phase7_labels as L
    import phase7_precision as P
    import phase7_transfer as X
    import rules as R
    import stage3_verify
    t = pd.read_csv(folder / "nih_study.csv")
    raw = pd.read_csv(folder / "scores_medgemma_nih.csv")
    rule = {}
    for f in N:
        s, y = raw[[f"{f}|{i}" for i in range(5)]].mean(axis=1).to_numpy(), (t[f] == 1).to_numpy()
        rule[f] = Z.one_rule(s, y, ~y, list(Z.groups_of(t).values()), 17)
    (folder / "phase6_final_rule.json").write_text(json.dumps(rule))
    with pytest.raises(SystemExit):                     # not the published rule
        Z.main()
    monkeypatch.setattr(Z, "PUBLISHED", tmp_path / "p.json")
    Z.PUBLISHED.write_text(json.dumps({"rule": rule}))
    Z.main()

    monkeypatch.setattr(X, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(L, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(R, "RESAMPLES", 160)
    monkeypatch.setattr(X, "REPEATS", 6)
    monkeypatch.setattr(L, "EXTRA", 40)
    monkeypatch.setattr(L, "TIMES", 3)
    monkeypatch.setattr(P, "RESAMPLES", 60)
    X.main()
    s = pd.read_csv(folder / "phase7_summary.csv").set_index(["set", "rule"])
    a, b = s.loc[("A1 unchanged, main", "band")], s.loc[("A2 full local, main", "band")]
    assert a.worst_off > .12 > .10 > b.worst_off        # lower scores break the old rule only
    assert s.loc[("A1 unchanged, main", "equal")].referred_per_finding == \
        pytest.approx(a.referred_per_finding, abs=.01)
    few = pd.read_csv(folder / "phase7_small_samples.csv")
    assert (few[few.rule == "band"].groupby("size")["65+"].mean() < .10).all()
    v = json.loads((folder / "phase7_verdict.json").read_text())
    assert not v["A1 unchanged"]["rule_1_safety"]["pass"]
    assert v["A2 full local"]["rule_1_safety"]["pairs_shown"] >= 8

    L.main()
    d = pd.read_csv(folder / "phase7b_disagreement.csv")
    assert d[d.group == "Women"].value.between(.1, .2).all()
    e = pd.read_csv(folder / "phase7b_added_errors.csv")
    e = e[(e.pair == "sex") & (e.kind == "false labels") & (e.errors_in == "women")]
    assert e.sort_values("share").silent_miss_gap.is_monotonic_increasing

    import phase7_posthoc as H
    monkeypatch.setattr(H, "DRAWS", 10)
    H.main()
    h = pd.read_csv(folder / "phase7_posthoc.csv").set_index(["study", "rule"])
    assert h.worst_off["TAIX-Ray, full local", "ours"] == pytest.approx(b.worst_off)
    assert h.referred["TAIX-Ray, unchanged", "ours"] == pytest.approx(a.referred_per_finding)
    assert (h.xs("pooled", level=1).referred <= h.xs("ours", level=1).referred).all()

    P.report()
    p = pd.read_csv(folder / "phase7_precision.csv").set_index(["measure", "version"])
    assert p.value["miss gap before referral", "16-bit"] > .1
    assert p.value["silent miss gap", "16-bit minus 4-bit"] == 0
    assert json.loads((folder / "phase7_precision.json").read_text())["difference_persists_at_16_bit"]

    # the verification reads only the sampled patients, as on the laptop
    ids = P.sample().image_id
    raw[raw.image_id.astype(int).isin(ids.astype(int))].assign(
        image_id=lambda x: x.image_id.map("{:06d}".format)).to_csv(
        folder / "phase7_scores_medgemma_16bit.csv", index=False)
    stage3_verify.main()
    assert json.loads((folder / "stage3_verify.json").read_text())["agrees"]
    assert "calculations agree" in capsys.readouterr().out


def test_unchanged_rule_ignores_labels(folder):
    import phase7_transfer as X
    rule = json.loads((folder / "phase7_frozen_rule.json").read_text())["rule"]
    d = X.load()
    a = X.unchanged(d, rule)
    d.sick[:], d.well[:] = ~d.sick, ~d.well
    b = X.unchanged(d, rule)
    assert all((a[k] == b[k]).all() for k in a)
