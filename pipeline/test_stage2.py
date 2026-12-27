"""Phases 4 to 6 on made-up patients: python -m pytest -q test_stage2.py"""
import json

import numpy as np
import pandas as pd
import pytest

import settings as S
import simulate_rules as Z

F = list(S.NIH_FINDINGS)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """6,000 patients; women score lower, and Qwen3-VL scored all sick and 1,500 others."""
    old, S.WORK = S.WORK, tmp_path_factory.mktemp("work")
    assert S.ROOT not in S.WORK.parents                 # never the real results
    s, y, fold, cell, sex, age = Z.study(3, women=-.8)
    rng = np.random.default_rng(0)
    k = np.sort(rng.choice(len(s), 6000, replace=False))
    s, y, fold, sex, age = s[k], y[k], fold[k], sex[k], age[k]
    t = pd.DataFrame({"image_id": [f"{i:08d}_000" for i in k], "patient_id": k,
                      "sex": np.where(sex == 0, "Female", "Male"),
                      "age_group": np.array(S.AGE_NAMES)[age], "fold": fold,
                      "view": np.where(rng.random(6000) < .3, "AP", "PA"),
                      **{f: y[:, i].astype(float) for i, f in enumerate(F)}})
    t["n_labels"] = y.sum(axis=1) + rng.integers(0, 3, 6000)
    t.to_csv(S.WORK / "nih_study.csv", index=False)

    def scores(rows, noise):
        out = {"image_id": t.image_id[rows]}
        for i, f in enumerate(F):
            for j in range(5):
                out[f"{f}|{j}"] = s[rows, i] + rng.normal(0, noise, len(rows))
            out[f"{f}|rating"] = 3 + np.tanh(s[rows, i])
        return pd.DataFrame(out)

    scores(np.arange(6000), .2).to_csv(S.WORK / "scores_medgemma_nih.csv", index=False)
    sick = y.any(axis=1)
    rows = np.r_[np.flatnonzero(sick), rng.choice(np.flatnonzero(~sick), 1500, replace=False)]
    scores(rows, .5).to_csv(S.WORK / "scores_qwen_nih.csv", index=False)
    pd.DataFrame({"patient_id": t.patient_id[:40]}).to_csv(S.WORK / "slake_patients.csv", index=False)
    (S.WORK / "slake_confirm.json").write_text('{"confirmed": true}')
    yield S.WORK
    S.WORK = old


class Here:
    """Runs the jobs in this process, so the settings of the test apply."""
    def __init__(self, *_): pass
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def map(self, f, jobs): return map(f, list(jobs))

    def submit(self, f, x):
        value = f(x)
        return type("Done", (), {"result": lambda _: value})()


def test_whole_block(folder, monkeypatch, capsys):
    import phase4_audit
    import phase5_explain
    import phase6_correct
    import rules
    import stage2_verify
    import variants
    d = variants.load()
    for how in (None, "x"):
        a, b = rules.usual_rule(d.s, d.y, d.fold), variants.decide(d.s, d.y, d.fold, how=how)
        assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    q = variants.load("qwen")
    assert q.w.sum() == pytest.approx(6000)
    a = rules.usual_rule(q.s, q.y, q.fold, q.w)
    b = variants.decide(q.s, q.y, q.fold, q.w)
    assert (a[1] == b[1]).all()

    for m in (phase4_audit, phase5_explain, phase6_correct, stage2_verify):
        monkeypatch.setattr(m, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(rules, "RESAMPLES", 40)
    monkeypatch.setattr(rules.compare, "__defaults__", (40, 20261225, None))
    monkeypatch.setattr(phase4_audit, "EXTRA", 20)
    monkeypatch.setattr(phase5_explain, "RESAMPLES", 40)
    monkeypatch.setattr(stage2_verify, "DRAWS", 40)
    monkeypatch.setattr(phase4_audit, "holm", lambda p: np.asarray(p))      # 40 draws are few
    small = phase4_audit.pilot_sample
    monkeypatch.setattr(phase4_audit, "pilot_sample", lambda: small(600))
    phase4_audit.main()
    t = pd.read_csv(folder / "phase4_tests.csv")
    main = t[(t.analysis == "main") & (t.pair == "Women minus men")].set_index("outcome")
    assert main.gap.silent_miss > .1 and main.p.silent_miss == pytest.approx(2 / 41)
    assert (t[t.analysis == "no SLAKE patients"].patients == 5960).all()

    phase5_explain.main()
    g = pd.read_csv(folder / "phase5_gaps.csv").set_index(["pair", "version", "outcome"])
    sex = g.loc["Women minus men"]
    assert sex.loc[("usual", "silent_miss"), "gap"] == pytest.approx(main.gap.silent_miss)
    for version in ("A shift", "B own"):                # the built-in gap is a pure shift
        assert abs(sex.loc[(version, "silent_miss"), "gap"]) < .05
        assert sex.loc[(version, "silent_miss"), "share_explained"] > .7
    assert abs(sex.loc[("C same mix", "silent_miss"), "change"]) < .03

    phase6_correct.main()
    r = pd.read_csv(folder / "phase6_rules.csv").set_index("rule")
    ours, same = r.loc["worst-group band (ours)"], r.loc["usual rule, same referrals as ours"]
    assert ours.referred_per_finding == pytest.approx(same.referred_per_finding, abs=.03)
    assert r.loc["no abstention"].referred_per_finding == 0
    assert set(json.loads((folder / "phase6_final_rule.json").read_text())) == set(F)

    stage2_verify.main()
    assert json.loads((folder / "stage2_verify.json").read_text())["agrees"]
    assert "calculations agree" in capsys.readouterr().out


def test_quick_limit_and_personal_band():
    from fair_abstention import exact_tail_limit
    from phase6_correct import quick_limit
    rng = np.random.default_rng(0)
    for n in (0, 30, 61, 62, 200, 3000):
        x = rng.normal(size=n)
        assert quick_limit(x, .1, .05 / 34) == exact_tail_limit(x, .1, .05 / 34)


def test_same_mix_removes_a_gap_that_comes_from_the_mix():
    import rules as R
    import variants
    rng, n = np.random.default_rng(0), 40000
    a = rng.random(n) < .5
    bedside = rng.random(n) < np.where(a, .7, .2)
    missed = (rng.random(n) < np.where(bedside, .4, .1))[:, None]
    y, kind = np.ones((n, 1), bool), (3 * bedside)[:, None]
    q = np.where(missed, R.ABSENT, R.PRESENT)
    before = variants.as_gaps(variants.both(missed, q, y, a, ~a, np.ones(1)))[0]
    after = variants.as_gaps(variants.same_mix(missed, q, y, kind, a, ~a, np.ones(1)))[0]
    assert before > .1 and abs(after) < .015
