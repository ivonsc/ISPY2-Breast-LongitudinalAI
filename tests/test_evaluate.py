"""Tests for scripts/06_evaluate.py on synthetic step-04/05 outputs, tiny tensors and random CNN weights."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402

_spec = importlib.util.spec_from_file_location("step06", os.path.join(ROOT, "scripts", "06_evaluate.py"))
step06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step06)
SUB = ["HRposHER2neg", "HER2pos", "TripleNeg", "unknown"]


def make_fake(root, n_val=60, n_test=60, seed=0):
    rng = np.random.default_rng(seed)
    n = n_val + n_test
    pid = [f"ISPY2-{i:06d}" for i in range(n)]
    y = np.tile([0, 1, 0], n)[:n]
    coh = pd.DataFrame(dict(pid=pid, cohort="ISPY2", split=["val"] * n_val + ["test"] * n_test, pCR=y,
                            subtype=[SUB[i % 4] for i in range(n)]))
    train = pd.DataFrame(dict(pid=["ISPY2-T1", "ISPY2-T2"], cohort="ISPY2", split="train", pCR=[0, 1],
                              subtype="HER2pos"))
    pd.concat([coh, train]).to_csv(root / "cohort.csv", index=False)

    def noisy(scale):
        return 1 / (1 + np.exp(-(scale * (y - .4) + rng.normal(0, 1, n))))

    t = root / "teacher"
    for fs, sc in (("clinical", 1), ("clinical_emb", 1.5), ("full", 3)):
        (t / fs).mkdir(parents=True)
        p = pd.DataFrame(dict(pid=pid, split=coh.split, fold=pd.NA, p_teacher=noisy(sc), complete_visits=True))
        tr = pd.DataFrame(dict(pid=train.pid, split="train", fold=[0, 1], p_teacher=[.3, .6], complete_visits=True))
        pd.concat([tr, p]).to_csv(t / fs / "predictions.csv", index=False)
        tr[["pid", "fold", "p_teacher"]].to_csv(t / fs / "targets_train.csv", index=False)
    tens = root / "tens"
    tens.mkdir()
    pd.DataFrame(dict(pid=pid + train.pid.tolist(), visit="T0", source="breastdcedl", status="ok")).to_csv(
        tens / "tensors_index.csv", index=False)
    (t / "config.json").write_text(json.dumps(dict(feature_sets={
        fs: dict(selected_C=0.1, oof_fold_C=[0.1] * 5) for fs in ("clinical", "clinical_emb", "full")},
        md5=dict(cohort=step06.md5(root / "cohort.csv"), index=step06.md5(tens / "tensors_index.csv")))))
    settings = dict(init="scratch", seeds=[0, 1], lambdas=[0, .25, .5], temperature=1.0, teacher_prior="shift",
                    lr=1e-4, batch_size=8, max_epochs=60, patience=5, lr_patience=10, min_delta=1e-4,
                    t0_source="breastdcedl")
    for run, fs, lam, inputs, seeds in (("student", "full", 0.5, "image_clinical", [0, 1]),
                                        ("control", "clinical_emb", 0.25, "image_clinical", [0, 1]),
                                        ("image", "full", 0.0, "image", [0, 1])):
        d = root / run
        d.mkdir()
        e = pd.concat([pd.DataFrame(dict(pid=pid, split=coh.split, lam=l, p_student=noisy(sc)))
                       for l, sc in ((0.0, 1), (0.25, 1.5), (0.5, 2))])
        e.to_csv(d / "predictions_ensemble.csv", index=False)
        md5s = dict(cohort=step06.md5(root / "cohort.csv"), teacher_targets=step06.md5(t / fs / "targets_train.csv"),
                    index=step06.md5(tens / "tensors_index.csv"))
        (d / "config.json").write_text(json.dumps(dict(
            settings, seeds=seeds, selected_lambda=lam, teacher=str(t), teacher_feature_set=fs, md5=md5s,
            **(dict(student_inputs=inputs, clinical_columns=["age"]) if inputs != "image" else {}))))
    for p_, yi in zip(pid, y):
        x = rng.random((9, 16, 16)).astype(np.float32) * 100
        x[:, 4:12, 4:12] += 100 * yi
        np.save(tens / f"{p_}_T0.npy", x)
    torch.manual_seed(0)
    torch.save(A1_MRI_CNN(in_ch=9).state_dict(), root / "weights.pt")


def run(root, name="final", *extra):
    step06.main(["--cohort", str(root / "cohort.csv"), "--teacher", str(root / "teacher"), "--student",
                 str(root / "student"), "--control", str(root / "control"), "--student-image", str(root / "image"), "--tensors", str(root / "tens"),
                 "--weights", str(root / "weights.pt"), "--results", str(root / "res"), "--run-name", name,
                 "--n-boot", "50", *extra])
    return root / "res" / "06_evaluate" / name


@pytest.fixture
def data(tmp_path):
    make_fake(tmp_path)
    return tmp_path


def test_outputs(data):
    out = run(data)
    m = pd.read_csv(out / "main_table.csv")
    assert list(m.id) == [x[0] for x in step06.MODELS] and (m.n_test == 60).all()
    assert m.auroc.between(0, 1).all() and m.auroc_ci_low.le(m.auroc_ci_high).all()
    assert m.set_index("id").uses_T1_T3.to_dict()["g"] and m.uses_T1_T3.sum() == 1
    assert set(m.fit[m.id.str.endswith("_val")]) == {"fitted on val"}
    c = pd.read_csv(out / "comparisons.csv")
    assert list(zip(c.id_a, c.id_b)) == step06.COMPARISONS and c.delong_p.between(0, 1).all()
    s = pd.read_csv(out / "subtypes.csv")
    assert len(s) == len(step06.MODELS) * 3 and set(s.subtype) == set(SUB[:3]) and (s.n == 15).all()
    p = pd.read_csv(out / "predictions.csv")
    assert len(p) == 120 and "train" not in set(p.split)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["student_selected_lambda"] == 0.5 and cfg["control_selected_lambda"] == 0.25
    assert 0 <= cfg["late_fusion_alpha"] <= 1
    assert cfg["student_arch"] == "cbmscnn" and cfg["student_recipe"] is None     # fake runs predate --arch
    assert cfg["image_selected_lambda"] == 0.0 and cfg["seeds"]["image"] == [0, 1] and cfg["student_inputs"] == \
        "image_clinical"


def test_models_are_built_from_the_right_inputs(data):
    p = pd.read_csv(run(data) / "predictions.csv").set_index("pid")
    e = pd.read_csv(data / "student" / "predictions_ensemble.csv")
    sel = e[e.lam == 0.5].set_index("pid").p_student
    l0 = e[e.lam == 0.0].set_index("pid").p_student
    np.testing.assert_allclose(p.student, sel[p.index])
    np.testing.assert_allclose(p.student_l0, l0[p.index])
    ctrl = pd.read_csv(data / "control" / "predictions_ensemble.csv").query("lam == 0.25").set_index("pid")
    np.testing.assert_allclose(p.student_ctrl, ctrl.p_student[p.index])
    img = pd.read_csv(data / "image" / "predictions_ensemble.csv").query("lam == 0").set_index("pid")
    np.testing.assert_allclose(p.student_img, img.p_student[p.index])
    z = (step06.logit(p.clinical) + step06.logit(p.student_img)) / 2
    np.testing.assert_allclose(p["clinical+student_img"], 1 / (1 + np.exp(-z)))
    assert "clinical+student" not in p                              # the multimodal student is not late-fused
    full = pd.read_csv(data / "teacher" / "full" / "predictions.csv").set_index("pid").p_teacher
    np.testing.assert_allclose(p.teacher_full, full[p.index])
    # CBMS CNN probability = published model on val_tf(x)
    m = step06.step03.load_cbms_cnn(data / "weights.pt", torch.device("cpu"))
    x = np.load(data / "tens" / f"{p.index[0]}_T0.npy")
    with torch.no_grad():
        q = torch.sigmoid(m(step06.val_tf(torch.from_numpy(x))[None])).item()
    assert p.cnn_cbms.iloc[0] == pytest.approx(q, rel=1e-5)


def test_nothing_is_chosen_on_test(data):
    """Flipping the test labels changes test metrics only: probabilities, thresholds and alpha come from val/train."""
    a = run(data, "a")
    coh = pd.read_csv(data / "cohort.csv")
    t = coh.split == "test"
    coh.loc[t, "pCR"] = 1 - coh.loc[t, "pCR"]
    coh.to_csv(data / "cohort.csv", index=False)
    for d in ("student", "control", "image", "teacher"):            # as if steps 04 / 05 had read this cohort
        c = json.loads((data / d / "config.json").read_text())
        c["md5"]["cohort"] = step06.md5(data / "cohort.csv")
        (data / d / "config.json").write_text(json.dumps(c))
    b = run(data, "b", "--additional-run-reason", "test")
    pa, pb = (pd.read_csv(x / "predictions.csv").drop(columns="pCR") for x in (a, b))
    pd.testing.assert_frame_equal(pa, pb)
    ma, mb = (pd.read_csv(x / "main_table.csv") for x in (a, b))
    np.testing.assert_allclose(ma.threshold, mb.threshold)
    np.testing.assert_allclose(ma.val_auroc, mb.val_auroc)
    np.testing.assert_allclose(ma.auroc, 1 - mb.auroc)
    assert json.loads((a / "config.json").read_text())["late_fusion_alpha"] == \
        json.loads((b / "config.json").read_text())["late_fusion_alpha"]


def test_second_run_needs_a_reason(data):
    run(data, "final")
    with pytest.raises(SystemExit, match="already exists"):
        run(data, "final")
    with pytest.raises(SystemExit, match="evaluated once"):
        run(data, "again")
    out = run(data, "again", "--additional-run-reason", "bug fix")
    assert json.loads((out / "config.json").read_text())["previous_runs"] == ["final"]


def test_guards(data):
    cfg = json.loads((data / "control" / "config.json").read_text())
    (data / "control" / "config.json").write_text(json.dumps(dict(cfg, teacher_feature_set="full")))
    with pytest.raises(SystemExit, match="expected 'clinical_emb'"):
        run(data, "x")
    (data / "control" / "config.json").write_text(json.dumps(dict(cfg, teacher=str(data / "other"))))
    with pytest.raises(SystemExit, match="used the teacher run"):
        run(data, "x")
    (data / "control" / "config.json").write_text(json.dumps(cfg))
    t = json.loads((data / "teacher" / "config.json").read_text())
    del t["feature_sets"]["full"]["oof_fold_C"]
    (data / "teacher" / "config.json").write_text(json.dumps(t))
    with pytest.raises(SystemExit, match="not nested-CV"):
        run(data, "x")


def test_missing_prediction_refused(data):
    e = pd.read_csv(data / "student" / "predictions_ensemble.csv")
    e.iloc[1:].to_csv(data / "student" / "predictions_ensemble.csv", index=False)
    with pytest.raises(SystemExit, match="no prediction"):
        run(data, "x")


def test_fusion_helpers():
    assert step06.mean_logit(0.5, 0.5) == pytest.approx(0.5)
    assert step06.mean_logit(0.2, 0.8) == pytest.approx(0.5)
    assert step06.mean_logit(0.9, 0.9) == pytest.approx(0.9)
    y = np.array([0, 0, 1, 1])
    a, auc = step06.best_alpha(y, np.array([.1, .2, .3, .4]), np.array([.4, .3, .2, .1]))
    assert a == 0.5 or auc == 1.0                                   # first alpha reaching the best AUROC
    a, auc = step06.best_alpha(y, np.array([.1, .2, .3, .4]), np.array([.5, .5, .5, .5]))
    assert a == pytest.approx(0.01) and auc == 1.0                  # first maximum, as CBMS A2
    i, s = step06.calibration_fit(np.array([0, 1] * 50), np.r_[[.2, .8] * 50] + 0)
    assert s > 0


def _set(path, **kw):
    c = json.loads(path.read_text())
    path.write_text(json.dumps(dict(c, **kw)))
    return c


def test_consistency_guards(data):
    tt = data / "teacher" / "full" / "targets_train.csv"
    old = tt.read_text()
    tt.write_text(old.replace("0.6", "0.7"))                        # step 04 rerun after step 05
    with pytest.raises(SystemExit, match="changed after"):
        run(data, "x")
    tt.write_text(old)
    c = _set(data / "control" / "config.json", max_epochs=30)
    with pytest.raises(SystemExit, match="differ in more than the teacher"):
        run(data, "x")
    (data / "control" / "config.json").write_text(json.dumps(c))
    idx = data / "tens" / "tensors_index.csv"
    i = pd.read_csv(idx)
    i.loc[0, "status"] = "error"
    i.to_csv(idx, index=False)
    with pytest.raises(SystemExit, match="not the index the students"):
        run(data, "x")
    for d in ("student", "control", "image"):
        c = json.loads((data / d / "config.json").read_text())
        c["md5"]["index"] = step06.md5(idx)
        (data / d / "config.json").write_text(json.dumps(c))
    with pytest.raises(SystemExit, match="without an ok T0 row"):
        run(data, "x")


def test_image_run_guards(data):
    c = _set(data / "image" / "config.json", student_inputs="image_clinical")
    with pytest.raises(SystemExit, match="expected 'image'"):
        run(data, "x")
    (data / "image" / "config.json").write_text(json.dumps(c))
    _set(data / "student" / "config.json", student_inputs="image")
    with pytest.raises(SystemExit, match="expected 'image_clinical'"):
        run(data, "x")
    _set(data / "student" / "config.json", student_inputs="image_clinical")
    c = _set(data / "image" / "config.json", lr=1e-3)
    with pytest.raises(SystemExit, match="more than the inputs"):
        run(data, "x")
    (data / "image" / "config.json").write_text(json.dumps(dict(c, seeds=[0])))        # e.g. r18_main, 5 seeds
    with pytest.raises(SystemExit, match="more than the inputs"):
        run(data, "x")


def test_selected_lambda_zero_warns(data, capsys):
    _set(data / "student" / "config.json", selected_lambda=0.0)
    out = run(data, "z")
    assert "selected lambda is 0" in capsys.readouterr().out
    c = pd.read_csv(out / "comparisons.csv").set_index(["id_a", "id_b"])
    assert c.delong_p[("d", "e")] == 1.0


def test_cnn_check_against_cbms_embeddings(data):
    """Reference = published head on CBMS embeddings; with embeddings computed by step 03 the diff is ~0."""
    m = step06.step03.load_cbms_cnn(data / "weights.pt", torch.device("cpu"))
    coh = pd.read_csv(data / "cohort.csv").query("split == 'val'")
    paths = [str(data / "tens" / f"{p}_T0.npy") for p in coh.pid]
    e = pd.DataFrame(step06.step03.embed(m, paths, torch.device("cpu")), columns=[f"img_{i}" for i in range(256)])
    e.insert(0, "pid", coh.pid.to_numpy())
    e.to_csv(data / "mri_embeddings_val.csv", index=False)
    out = run(data, "chk", "--cbms-emb-csv", str(data / "mri_embeddings_val.csv"))
    c = pd.read_csv(out / "cnn_check.csv")
    assert c.n.iloc[0] == 60 and c.max_abs_diff.iloc[0] < 1e-5


def test_cbms_val_auroc_guard_writes_nothing(data):
    with pytest.raises(SystemExit, match="published CNN"):
        run(data, "g", "--expected-cbms-val-auroc", "0.01")
    assert not (data / "res" / "06_evaluate" / "g").exists()


def test_teacher_cohort_mismatch_refused(data):
    t = json.loads((data / "teacher" / "config.json").read_text())
    t["md5"]["cohort"] = "x"
    (data / "teacher" / "config.json").write_text(json.dumps(t))
    with pytest.raises(SystemExit, match="step-04 run"):
        run(data, "h")


def test_teacher_v2_row(data):
    v2 = data / "v2"
    (v2 / "longitudinal").mkdir(parents=True)
    coh = pd.read_csv(data / "cohort.csv")
    vt = coh[coh.split.isin(["val", "test"])]
    pd.DataFrame(dict(pid=vt.pid, split=vt.split, fold=pd.NA, p_teacher=np.linspace(.1, .9, len(vt)))).to_csv(
        v2 / "longitudinal" / "predictions.csv", index=False)
    (v2 / "config.json").write_text(json.dumps(dict(md5=dict(cohort=step06.md5(data / "cohort.csv")))))
    out = run(data, "v2", "--teacher-v2", str(v2))
    m = pd.read_csv(out / "main_table.csv")
    assert list(m.id[:10]) == ["a", "b", "c", "d", "e", "f", "d0", "g", "g2", "h"]
    assert m.set_index("id").uses_T1_T3["g2"] and "gs" not in set(m.id)
    assert m.uses_T1_T3.sum() == 2                                                # g and g2 only


def _kin_teacher(data, selected):
    """A step-04 run kin_v2 (base sets + full_kin, teacher_rule) and the three students retargeted to it."""
    import shutil
    kin = data / "kin_v2"
    shutil.copytree(data / "teacher", kin)
    shutil.copytree(kin / "full", kin / "full_kin")
    pk = pd.read_csv(kin / "full_kin" / "predictions.csv")
    pk["p_teacher"] = pk.p_teacher[::-1].to_numpy()                                # distinguishable from full
    pk.to_csv(kin / "full_kin" / "predictions.csv", index=False)
    cfg = json.loads((kin / "config.json").read_text())
    cfg["feature_sets"]["full_kin"] = dict(selected_C=0.1, oof_fold_C=[0.1] * 5)
    cfg["teacher_rule"] = dict(teacher=selected, diff_ci_low=0.01 if selected == "full_kin" else -0.02,
                               diff_ci_high=0.05)
    (kin / "config.json").write_text(json.dumps(cfg))
    for run_, fs in (("student", selected), ("control", "clinical_emb"), ("image", selected)):
        c = json.loads((data / run_ / "config.json").read_text())
        c["teacher"], c["teacher_feature_set"] = str(kin), fs
        c["md5"]["teacher_targets"] = step06.md5(kin / fs / "targets_train.csv")
        (data / run_ / "config.json").write_text(json.dumps(c))
    return kin


def test_new_teacher_row_gs_and_rule_b(data):
    kin = _kin_teacher(data, "full_kin")
    with pytest.raises(SystemExit, match="teacher rule"):                         # rule selected full_kin
        run(data, "x", "--student-teacher", str(kin))
    with pytest.raises(SystemExit, match="ablation only"):
        run(data, "y", "--student-teacher", str(kin), "--main-fs", "full_kin_cnn")
    out = run(data, "k", "--student-teacher", str(kin), "--main-fs", "full_kin")
    m = pd.read_csv(out / "main_table.csv").set_index("id")
    assert list(m.index[:9]) == ["a", "b", "c", "d", "e", "f", "d0", "g", "gs"]
    assert m.model["gs"] == "teacher_full_kin" and m.uses_T1_T3["gs"] and m.uses_T1_T3.sum() == 2
    P = pd.read_csv(out / "predictions.csv").set_index("pid")
    pk = pd.read_csv(kin / "full_kin" / "predictions.csv").set_index("pid").p_teacher
    np.testing.assert_allclose(P.teacher_full_kin, pk.reindex(P.index))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["main_fs"] == "full_kin" and cfg["rows_added"] == ["gs"] and cfg["md5"]["teacher_main"]


def test_rule_b_keeps_full(data):
    kin = _kin_teacher(data, "full")
    with pytest.raises(SystemExit, match="teacher rule"):
        run(data, "x", "--student-teacher", str(kin), "--main-fs", "full_kin")
    out = run(data, "k", "--teacher", str(kin))                                   # everything from kin_v2
    assert "gs" not in set(pd.read_csv(out / "main_table.csv").id)
