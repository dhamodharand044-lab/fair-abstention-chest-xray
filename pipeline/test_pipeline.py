"""Checks on stand-in data: python -m pytest -q test_pipeline.py"""
import copy
import numpy as np
import pandas as pd
import pytest

import settings as S


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("w")
    S.DATA, S.WORK = root / "datasets", root / "work"
    import data
    data.SOURCES = {"nih": (S.DATA / "nih/data", "image"), "rsna": (S.DATA / "nih/data", "image"),
                    "taix": (S.DATA / "taix/data", "Image")}
    import make_test_data
    S.DATA.mkdir()
    make_test_data.make(S.DATA, patients=300)
    import phase1_prepare
    phase1_prepare.SOURCES = data.SOURCES
    phase1_prepare.main()
    return root


class Stub:
    """Scores drawn from the image's own pixels, so row-to-image mix-ups would show."""
    stamp, model = "", type("M", (), {"config": None})()

    def score(self, image, fast=True):
        import infer
        m = float(np.asarray(image).mean())
        return [m] * len(infer.SCORE_COLS + infer.RATE_COLS) + [0.99] * len(infer.MASS_COLS)


def test_tables(world):
    t = pd.read_csv(S.WORK / "nih_study.csv")
    assert t.patient_id.is_unique and t.age.min() >= 18
    assert set(t.fold) == set(range(S.N_FOLDS))
    assert (t.image_id.str[:8].astype(int) == t.patient_id).all()


def test_taix_grades(world):
    t = pd.read_csv(S.WORK / "taix_study.csv")
    g = t["Pleural effusion grade"]
    assert t.loc[g == 1, "Pleural effusion"].isna().all()
    assert (t.loc[g >= 2, "Pleural effusion"] == 1).all()
    assert (t.loc[g == 0, "Pleural effusion"] == 0).all()
    assert t.age.max() < 111


def test_sixteen_bit_pictures_are_not_white(world):
    import data
    t = pd.read_csv(S.WORK / "taix_study.csv").head(3)
    for _, im in data.read_images(t, *data.SOURCES["taix"]):
        assert 60 < np.asarray(im).mean() < 200


def test_run_resumes_after_a_crash(world):
    import data
    import infer
    t = pd.read_csv(S.WORK / "nih_study.csv").head(40)
    images = lambda done: data.read_images(t[~t.image_id.isin(done)], *data.SOURCES["nih"])
    whole, broken = S.WORK / "a.csv", S.WORK / "b.csv"
    infer.run(Stub(), images, whole)
    lines = whole.read_text().splitlines(keepends=True)
    broken.write_text("".join(lines[:20]) + lines[20][:30])          # cut mid-line
    n, _ = infer.run(Stub(), images, broken)
    assert n == 40 - 19
    a, b = (infer.load_scores(p).set_index("image_id").sort_index() for p in (whole, broken))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 40


def test_pilot_and_main_run(world, monkeypatch, capsys):
    import data
    import infer
    import phase2_pilot
    import phase3_run
    monkeypatch.setattr(infer, "load", lambda *a, **k: Stub())
    for m in (phase2_pilot, phase3_run):
        monkeypatch.setattr(m, "SOURCES", data.SOURCES)
    monkeypatch.setattr("sys.argv", ["x", "--model", "qwen", "--n", "60"])
    phase2_pilot.main()
    monkeypatch.setattr("sys.argv", ["x", "--model", "qwen", "--n", "60", "--report-only"])
    phase2_pilot.main()
    a, b = (pd.read_csv(S.WORK / f"phase2_{x}_qwen.csv") for x in ("auroc", "both_mixes"))
    pd.testing.assert_frame_equal(a, b)
    monkeypatch.setattr("sys.argv", ["x", "--model", "qwen", "--n", "60", "--full-precision"])
    phase2_pilot.main()
    p = pd.read_csv(S.WORK / "phase2_precision_qwen.csv")
    assert (p.xrays == 60).all() and (p.rank_agreement == 1).all()
    monkeypatch.setattr(phase3_run, "version", lambda name: "0")
    for model in ("medgemma", "qwen"):
        monkeypatch.setattr("sys.argv", ["x", "--model", model, "--try", "3"])
        phase3_run.main()
        said = capsys.readouterr().out
        assert "PROBLEM" not in said and said.count("; ok") == len(phase3_run.sources_for(model))
        assert not phase3_run.score_file(model, "nih").exists()      # a test saves nothing
        for _ in range(2):                                           # the second adds nothing
            monkeypatch.setattr("sys.argv", ["x", "--model", model])
            phase3_run.main()
        assert ": 0 new X-rays" in capsys.readouterr().out
    phase3_run.check()
    c = pd.read_csv(S.WORK / "phase3_check.csv")
    assert set(c.model) == {"medgemma", "qwen"} and (c.missing == 0).all()
    q = c[c.model == "qwen"]
    assert len(q) == len(S.NIH_FINDINGS) and q.quick_test.notna().all()
    assert set(c[c.model == "medgemma"].data) == {"nih", "rsna", "taix"}
    for source, tables in (("nih", ["nih", "rsna"]), ("taix", ["taix"])):
        got = pd.read_csv(phase3_run.score_file("medgemma", source), dtype={"image_id": str})
        want = {i for t in tables for i in
                pd.read_csv(S.WORK / f"{t}_study.csv", dtype={"image_id": str}).image_id}
        assert got.image_id.is_unique and set(got.image_id) == want
    assert len(list(S.WORK.glob("phase3_started_medgemma_*.json"))) >= 1
    monkeypatch.setattr("sys.argv", ["x", "--model", "medgemma", "--n", "60"])
    phase2_pilot.main()
    import stage1_verify
    monkeypatch.setattr(stage1_verify, "pilot_sample", lambda: phase2_pilot.pilot_sample(60))
    monkeypatch.setattr(stage1_verify, "RESAMPLES", 20)
    monkeypatch.setattr(stage1_verify, "model_versions", dict)
    stage1_verify.main()
    v = pd.read_csv(S.WORK / "stage1_verify.csv")
    v = v[v.patients == "all"].merge(c, on=["model", "data", "finding"])
    assert len(v) == len(c) and np.allclose(v.auroc_x, v.auroc_y, atol=6e-4)
    assert (v.low <= v.auroc_x).all() and (v.auroc_x <= v.high).all()
    with pytest.raises(SystemExit):                                  # dropped after phase 2
        monkeypatch.setattr("sys.argv", ["x", "--model", "gemma"])
        phase3_run.main()


def test_compare_sample(world, monkeypatch):
    import phase3_run
    monkeypatch.setattr(S, "COMPARE_HEALTHY", 50)
    c, t = phase3_run.compare_sample(), pd.read_csv(S.WORK / "nih_study.csv")
    assert c.patient_id.is_unique and abs(c.weight.sum() - len(t)) < 1e-6
    for f in S.NIH_FINDINGS:
        assert c[f].sum() == t[f].sum()


def test_weighted_auroc():
    from fair_abstention import auroc
    from phase3_run import weighted_auroc
    rng = np.random.default_rng(0)
    s, y, w = rng.integers(0, 20, 300), rng.integers(0, 2, 300), rng.integers(1, 4, 300)
    s, y, w = map(pd.Series, (s, y, w))
    assert weighted_auroc(s, y, w * 0 + 1) == pytest.approx(auroc(s, y))
    assert weighted_auroc(s, y, w) == pytest.approx(auroc(np.repeat(s, w), np.repeat(y, w)))


@pytest.mark.parametrize("family", ["gemma", "qwen"])
def test_fast_path_equals_ordinary_way(family):
    """Tiny random models in 32-bit, where both ways must agree and match the model's logits."""
    torch = pytest.importorskip("torch")
    import infer
    from tiny_models import tiny
    model, prefix = tiny(family)
    tails = [[11, 12, 13], [14, 15, 16, 17, 18], [19, 20], [21], [22, 23, 24, 25]]
    for group in (1, 2, 4, 5):
        fast = infer.ends_from_prefix(model.model, prefix, tails, group)
        for t, h in zip(tails, fast):
            x = dict(prefix, input_ids=torch.cat([prefix["input_ids"], torch.tensor([t])], 1))
            x["attention_mask"] = torch.ones_like(x["input_ids"])
            for k in ("token_type_ids", "mm_token_type_ids"):
                if k in x:
                    x[k] = torch.cat([x[k], torch.zeros(1, len(t), dtype=torch.long)], 1)
            with torch.inference_mode():
                want = model(**x).logits[0, -1]
            assert torch.allclose(model.lm_head(h), want, atol=1e-4)


@pytest.mark.parametrize("family", ["gemma", "qwen"])
def test_arithmetic_steps_reach_the_32bit_answer(family):
    """With stand-ins for 4-bit layers, the last step must equal a model that was always 32-bit."""
    torch = pytest.importorskip("torch")
    import infer
    from tiny_models import tiny

    class Packed(torch.nn.Module):          # calculates in compute_dtype, as bitsandbytes does
        def __init__(self, old):
            super().__init__()
            self.old, self.compute_dtype, self.compute_type_is_set = [old], torch.bfloat16, True

        def forward(self, x):
            w = self.old[0].weight.to(self.compute_dtype)
            b = self.old[0].bias
            y = x.to(self.compute_dtype) @ w.T
            return (y if b is None else y + b.to(self.compute_dtype)).to(x.dtype)

    model, prefix = tiny(family)
    scale = getattr(model.get_input_embeddings(), "embed_scale", None)
    model = model.to(torch.bfloat16)
    if scale is not None:                   # Gemma rounds this one number on purpose
        model.get_input_embeddings().embed_scale = scale.to(torch.bfloat16)
    for m in list(model.model.language_model.modules()):
        for name, child in list(m.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(m, name, Packed(child))
    tails = [[11, 12, 13], [14, 15, 16, 17, 18], [19, 20]]

    def ends(m, dtype):
        x = dict(prefix, pixel_values=prefix["pixel_values"].to(dtype))
        return infer.ends_from_prefix(m.model, x, tails, 4).float()

    true = copy.deepcopy(model)             # every part widened by hand
    for m in true.modules():
        if isinstance(m, Packed):
            m.compute_dtype = torch.float32
    true = true.float()
    if scale is not None:
        true.get_input_embeddings().embed_scale = scale.to(torch.bfloat16).float()
    want, errors = ends(true, torch.float32), []
    before = ends(model, torch.bfloat16)
    for how in infer.ARITHMETICS:
        infer.set_arithmetic(model, how)
        dtype = torch.bfloat16 if how == "16bit" else torch.float32
        got = ends(model, dtype)
        assert how == "16bit" or not torch.equal(got, before)      # each step has an effect
        errors.append((got - want).abs().max().item())
    assert errors[0] > 1e-3 and errors[2] < errors[0] and errors[3] < 1e-5, errors


def test_answers_are_read_correctly():
    torch = pytest.importorskip("torch")
    import infer
    from tiny_models import tiny
    v = object.__new__(infer.VisionLanguageModel)
    v.model, _ = tiny("gemma")
    v.yes, v.no, v.digits = [5, 6], [7, 8], [[11], [12], [13], [14], [15]]
    h = torch.randn(30, 32) * 5
    lp = v.model.lm_head(h).log_softmax(-1)
    got = v.read(h)
    want = lp[:25][:, v.yes].logsumexp(1) - lp[:25][:, v.no].logsumexp(1)
    assert np.allclose(got[:25], want.detach(), atol=1e-4)
    d = lp[25:][:, 11:16].softmax(1) @ torch.arange(1.0, 6.0)
    assert np.allclose(got[25:30], d.detach(), atol=1e-4)
    mass = lp[:25][:, v.yes + v.no].exp().sum(1)
    assert np.allclose(got[30:35], [mass[i::5].mean().item() for i in range(5)], atol=1e-4)
    assert got[35] == pytest.approx(lp[25:][:, 11:16].exp().sum(1).mean().item(), abs=1e-4)
    assert len(got) == len(infer.FIELDS) - 2


def test_other_wording_is_refused(world, monkeypatch):
    import data
    import infer
    t = pd.read_csv(S.WORK / "nih_study.csv").head(3)
    images = lambda done: data.read_images(t[~t.image_id.isin(done)], *data.SOURCES["nih"])
    path = S.WORK / "w.csv"
    infer.run(Stub(), images, path)
    wide = Stub()
    wide.stamp = "+full32"
    with pytest.raises(ValueError, match="arithmetic"):
        infer.run(wide, images, path)
    monkeypatch.setattr(infer, "WORDING", "deadbeef")
    with pytest.raises(ValueError, match="other questions"):
        infer.run(Stub(), images, path)
    path.write_text("image_id,answer_mass\n1,0.5\n")
    with pytest.raises(ValueError, match="other columns"):
        infer.run(Stub(), images, path)


def test_natural_mix_recovers_the_whole_study(world):
    """Weighted pilot AUROC should match the value over all patients."""
    import phase2_pilot
    from fair_abstention import auroc
    t = pd.read_csv(S.WORK / "nih_study.csv", dtype={"patient_id": str})
    rng, f = np.random.default_rng(1), "Atelectasis"
    # the model confuses other findings with this one, as Qwen did
    t[f"{f}|mean"] = t[f] + 1.5 * t[phase2_pilot.FINDINGS].max(axis=1) + rng.normal(size=len(t))
    whole = auroc(t[f"{f}|mean"], t[f])
    errors = []
    for seed in range(40):
        S_seed, S.SEED = S.SEED, seed
        p = phase2_pilot.pilot_sample(120)
        S.SEED = S_seed
        y = p[f]
        s = t.set_index("image_id").loc[p.image_id, f"{f}|mean"].values
        s, y, w = (pd.Series(np.asarray(x)) for x in (s, y, p.weight))
        errors.append(phase2_pilot.weighted_auroc(s, y, w) - whole)
    assert abs(np.mean(errors)) < 0.02
