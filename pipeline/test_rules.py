"""Checks of the frozen rules and the two record checks: python -m pytest -q test_rules.py"""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import rules as R
import settings as S
from test_pipeline import world  # noqa: F401


def study(n=3000, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    cell = rng.integers(0, 4, n)
    Y = rng.random((n, 2)) < 0.15
    S_ = rng.normal(size=(n, 2)) + 1.8 * Y
    S_[cell < 2] += shift
    fold = np.empty(n, int)
    for c in range(4):
        i = np.flatnonzero(cell == c)
        fold[i] = np.arange(len(i)) % 5
    return S_, Y, fold, cell


def test_cut_off_and_ties():
    assert R.cut_off(np.arange(10.0)) == 2                       # 8 of 10 at or above it
    assert R.cut_off(np.array([1, 1, 1, 1, 5.0])) == 1           # tied patients all count as caught
    s = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9.0])
    assert R.half_width(s, 5) == 1                               # 5, then 4 and 6 tie: all three
    assert (np.abs(s - 5) <= R.half_width(s, 5)).sum() == 3


def test_weights_of_one_change_nothing():
    s = np.random.default_rng(1).normal(size=501)
    assert R.half_width(s, .3) == R.half_width(s, .3, np.ones(501))
    twice = np.concatenate([s, s[:200]])
    assert R.half_width(twice, .3) == R.half_width(s, .3, np.r_[np.full(200, 2.0), np.ones(301)])


def test_held_out_fold_never_sets_its_own_rule():
    s, y, fold, _ = study()
    a = R.usual_rule(s, y, fold)[1]
    y2 = y.copy()
    y2[fold == 0] = ~y2[fold == 0]
    assert (R.usual_rule(s, y2, fold)[1][fold == 0] == a[fold == 0]).all()


def test_rescue_comes_from_combined_misses():
    Y = np.ones((10, 2), bool)
    missed, decision = np.zeros((10, 2), bool), np.full((10, 2), R.PRESENT)
    missed[:4, 0], missed[:1, 1] = True, True
    decision[:3, 0], decision[3, 0], decision[0, 1] = R.ABSENT, R.REFER, R.REFER
    before, silent, rescue = R.outcomes(missed, decision, Y, np.ones(10, bool), np.array([.5, .5]))
    assert (before, silent) == pytest.approx((.25, .15)) and rescue == pytest.approx(.4)
    none = R.outcomes(missed & False, decision * 0 + 1, Y, np.ones(10, bool), np.array([.5, .5]))
    assert none[1] == 0 and np.isnan(none[2])                    # nothing missed: rescue undefined


def test_resamples_keep_patients_whole_and_cells_full():
    _, _, fold, cell = study()
    for r in R.resamples(cell, fold, 3, 1):
        assert (np.bincount(cell[r] * 5 + fold[r]) == np.bincount(cell * 5 + fold)).all()


def test_sign_p_value_and_a_real_gap():
    s, y, fold, cell = study(6000, shift=-0.8)                   # group a scores lower
    out = R.compare(s, y, fold, cell, cell < 2, cell >= 2, n=200)
    assert out["silent_miss"]["low"] > 0 and out["silent_miss"]["p"] == pytest.approx(2 / 201)
    assert out["before_referral"]["gap"] > out["silent_miss"]["gap"] > 0
    assert R.two_sided_p(np.array([-1.0, 1, 1, 1])) == pytest.approx(.8)


def test_safety_verdicts():
    assert R.safety(0, 200, 17) == "shown" and R.safety(16, 200, 17) == "not shown"
    assert R.safety(60, 200, 17) == "broken"
    assert R.upper_bound(16, 200, 17) > .10


def test_safe_rule_and_equal_referrals():
    s, y, fold, cell = study(12000, 3)
    g = [cell == k for k in range(2)]
    band, equal = R.safe_rule(s, y, fold, [g, g])
    for f in range(2):
        for m in g:
            assert (band[m & y[:, f], f] == R.ABSENT).mean() < .10
        assert abs((band[:, f] == R.REFER).mean() - (equal[:, f] == R.REFER).mean()) < .02
    d = np.array([[R.REFER, R.REFER], [R.REFER, 1], [1, 0], [0, 0]])
    assert R.workload(d) == (.5, .75)


def test_sample_check(world, monkeypatch):  # noqa: F811
    import infer
    import phase2_pilot
    import phase3_run
    import sample_check
    # this test writes and deletes score files, so it must never see the real folder
    assert S.WORK == world / "work" and S.ROOT not in S.WORK.parents
    monkeypatch.setattr(S, "COMPARE_HEALTHY", 60)
    full = pd.read_csv(S.WORK / "nih_study.csv", dtype={"image_id": str})
    cols = infer.SCORE_COLS
    rng = np.random.default_rng(0)
    score = lambda t: t[["image_id"]].join(
        pd.DataFrame(rng.normal(size=(len(t), len(cols))), t.index, cols))
    score(full).to_csv(S.WORK / "scores_medgemma_nih.csv", index=False)
    score(phase3_run.compare_sample()).to_csv(S.WORK / "scores_qwen_nih.csv", index=False)
    quick = phase2_pilot.pilot_sample(60)
    score(quick).to_csv(S.WORK / "phase2_scores_qwen.csv", index=False)
    monkeypatch.setattr(sample_check, "QUICK", 30)
    sample_check.main()
    out = json.loads((S.WORK / "sample_check.json").read_text())
    assert out["same_4000_as_the_seeded_draw"] and out["same_1000_as_the_quick_test"]
    assert out["quick_test_is_the_first_1000_of_the_same_draw"]
    assert .9 < out["other_seeds"]["spread_against_chance"] < 1.1
    for name in ("scores_medgemma_nih.csv", "scores_qwen_nih.csv", "phase2_scores_qwen.csv"):
        (S.WORK / name).unlink()


def test_slake_match(tmp_path, monkeypatch):
    import make_test_data as M
    import slake_match
    monkeypatch.setattr(S, "DATA", tmp_path)
    monkeypatch.setattr(S, "WORK", tmp_path)
    monkeypatch.setattr(slake_match, "FOLDER", tmp_path / "slake")
    rng = np.random.default_rng(0)

    def smooth():
        small = Image.fromarray((rng.random((9, 9)) * 255).astype(np.uint8))
        return small.resize((300, 300), Image.BICUBIC)

    def png(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return b.getvalue()

    pics = [smooth() for _ in range(240)]
    M.shard(tmp_path / "nih/data/train-0.parquet",
            [{"image_id": f"i{k}", "patient_id": k // 2, "image": {"bytes": png(p), "path": None}}
             for k, p in enumerate(pics)], 50)
    pd.DataFrame({"patient_id": range(100)}).to_csv(tmp_path / "nih_study.csv", index=False)
    (tmp_path / "slake").mkdir()
    show = {"xmlab1": pics[10], "xmlab2": pics[210], "xmlab3": smooth(), "xmlab4": smooth()}
    rows = [{"img_name": f"{k}/source.jpg", "modality": "CT" if k == "xmlab4" else "X-Ray"}
            for k in show]
    for name, part in zip(slake_match.FILES, (rows[:1], rows[1:2], rows[2:])):
        (tmp_path / "slake" / name).write_text(json.dumps(part))
    with zipfile.ZipFile(tmp_path / "slake/imgs.zip", "w") as z:
        for k, im in show.items():
            z.writestr(f"imgs/{k}/source.jpg", png(slake_match.altered(im)))
    slake_match.main()
    out = json.loads((tmp_path / "slake_match.json").read_text())
    assert out["method_ok"] and out["slake_chest_xrays"] == 3
    assert out["matched"] == 2 and out["matched_in_slake_training_part"] == 1
    assert out["study_patients_left_out"] == 1                   # patient 5; 105 is not studied
    import slake_confirm
    seen = tmp_path / "slake_matches.csv"
    whole = seen.read_text()
    with pytest.raises(AssertionError):                          # a list that is not SLAKE's
        seen.write_text("\n".join(whole.splitlines()[:-1]))
        slake_confirm.main()
    seen.write_text(whole)
    study = pd.read_csv(tmp_path / "nih_study.csv").assign(image_id=[f"i{2 * k}" for k in range(100)])
    study.to_csv(tmp_path / "nih_study.csv", index=False)
    slake_confirm.main()                                         # xmlab3 is not an NIH picture
    assert not json.loads((tmp_path / "slake_confirm.json").read_text())["confirmed"]
    for name, part in zip(slake_match.FILES, (rows[:1], rows[1:2], [])):
        (tmp_path / "slake" / name).write_text(json.dumps(part))
    with zipfile.ZipFile(tmp_path / "slake/imgs.zip", "w") as z:
        for k, im in show.items():
            z.writestr(f"imgs/{k}/source.jpg", png(im))          # unaltered copies
    slake_match.main()
    slake_confirm.main()
    out = json.loads((tmp_path / "slake_confirm.json").read_text())
    assert out["confirmed"] and out["right_pairs_identical_in_every_pixel"] == 2
    assert out["study_patients_left_out"] == 1 and out["wrong_pairs_highest_correlation"] < .99
    assert out["study_xrays_that_are_in_slake_themselves"] == 1
