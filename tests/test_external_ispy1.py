"""Step 07 on a fake I-SPY2 + I-SPY1 setup: real step-04 pipelines (joblib), ResNet18 student weights, a real
step-06 run, then step 07 (frozen models, I-SPY2 val reproduction, imputation, nothing fitted on I-SPY1)."""
import importlib.util
import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step03 = _load("step03", "03_extract_embeddings.py")
step04 = _load("step04", "04_train_teacher.py")
step05c = _load("step05c", "05c_diagnose_recipe.py")
step05 = _load("step05", "05_train_student.py")
step06 = _load("step06", "06_evaluate.py")
step07 = _load("step07", "07_external_ispy1.py")
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402
from ispy2pcr.models.resnet import ResNet18Clin, ResNet18In  # noqa: E402

ROI = 8


def _tensors(folder, pids, y, rng):
    folder.mkdir()
    for p, yi in zip(pids, y):
        x = rng.random((9, 16, 16)).astype(np.float32) * 100
        x[:, 4:12, 4:12] += 60 * yi
        np.save(folder / f"{p}_T0.npy", x)
    pd.DataFrame(dict(pid=pids, visit="T0", source="breastdcedl", status="ok")).to_csv(
        folder / "tensors_index.csv", index=False)


def _masks(folder, pids):
    folder.mkdir()
    pd.DataFrame(dict(pid=pids, status="ok", tensor_match=True, cy=7.5, cx=7.5,
                      roi_fallback=[int(i == 0) for i in range(len(pids))])).to_csv(folder / "masks_index.csv",
                                                                                     index=False)


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for split, n in (("train", 30), ("val", 16), ("test", 16)):
        for i in range(n):
            rows.append(dict(pid=f"ISPY2-{split}{i:02d}", cohort="ISPY2", split=split, pCR=i % 2))
    for i in range(14):
        rows.append(dict(pid=f"ISPY1_{i:04d}", cohort="ISPY1", split="external", pCR=int(i % 3 == 0)))
    coh = pd.DataFrame(rows)
    n = len(coh)
    coh["age"] = rng.normal(50, 8, n) + 3 * coh.pCR
    coh["menopause"] = rng.integers(0, 2, n).astype(float)
    coh["tum_vol"] = rng.lognormal(9, 1, n)
    coh["HR"] = rng.integers(0, 2, n).astype(float)
    coh["HER2"] = rng.integers(0, 2, n).astype(float)
    coh["TripleNeg"] = ((coh.HR == 0) & (coh.HER2 == 0)).astype(float)
    coh["subtype"] = np.where(coh.TripleNeg == 1, "TripleNeg", np.where(coh.HER2 == 1, "HER2pos", "HRposHER2neg"))
    ext = coh.cohort == "ISPY1"
    coh.loc[ext, "menopause"] = np.nan
    coh.loc[coh.index[ext][1], "HR"] = np.nan
    coh.to_csv(tmp_path / "cohort.csv", index=False)
    i2 = coh[coh.cohort == "ISPY2"]
    _tensors(tmp_path / "t2", i2.pid.tolist(), i2.pCR, rng)
    _tensors(tmp_path / "t1", coh[ext].pid.tolist(), coh[ext].pCR, rng)
    _masks(tmp_path / "m2", i2.pid.tolist())
    _masks(tmp_path / "m1", coh[ext].pid.tolist())
    torch.manual_seed(0)
    torch.save(A1_MRI_CNN(in_ch=9).state_dict(), tmp_path / "weights.pt")

    # step 04: real pipelines on CBMS embeddings of the fake tensors
    model = step03.load_cbms_cnn(tmp_path / "weights.pt", torch.device("cpu"))
    E = step03.embed(model, [str(tmp_path / "t2" / f"{p}_T0.npy") for p in i2.pid], torch.device("cpu"))
    emb_cols = [f"img_{i}" for i in range(E.shape[1])]
    df = pd.concat([i2.reset_index(drop=True), pd.DataFrame(E, columns=emb_cols)], axis=1)
    tr = df[df.split == "train"]
    t = tmp_path / "teacher"
    for fs in ("clinical", "clinical_emb", "full"):
        (t / fs).mkdir(parents=True)
        m = step04.make_model(emb_cols, 2, C=1.0, feature_set="clinical_emb" if fs == "full" else fs)
        m.fit(tr, tr.pCR)
        joblib.dump(m, t / fs / "teacher.joblib")
        p = df.assign(p_teacher=m.predict_proba(df)[:, 1], fold=pd.NA, complete_visits=True)
        p[["pid", "split", "fold", "p_teacher", "complete_visits"]].to_csv(t / fs / "predictions.csv", index=False)
        p.loc[p.split == "train", ["pid", "fold", "p_teacher"]].to_csv(t / fs / "targets_train.csv", index=False)
    (t / "config.json").write_text(json.dumps(dict(
        feature_sets={fs: dict(selected_C=1.0, oof_fold_C=[1.0] * 5) for fs in ("clinical", "clinical_emb", "full")},
        md5=dict(cohort=step06.md5(tmp_path / "cohort.csv"), index=step06.md5(tmp_path / "t2" / "tensors_index.csv")))))

    # step 05: ResNet18 student runs (random weights), predictions written by applying them
    vt = i2[i2.split.isin(["val", "test"])].reset_index(drop=True)
    frame = vt.assign(path=[str(tmp_path / "t2" / f"{p}_T0.npy") for p in vt.pid], cy=7.5, cx=7.5)
    X = np.stack([np.load(p) for p in frame.path])
    x = step05c.make_inputs(X, None, frame, ROI, False)
    rp = step05c.RECIPES["reg_short"]
    settings = dict(init="scratch", seeds=[0, 1], lambdas=[0.0, 0.5], temperature=1.0, teacher_prior="shift",
                    lr=1e-4, batch_size=16, max_epochs=60, patience=5, lr_patience=10, min_delta=1e-4,
                    t0_source="breastdcedl", stop_metric="auroc", min_epochs=0, arch="resnet18", recipe="reg_short",
                    roi_size=ROI, reg_epochs=12, base_epochs=40, resnet_weights="imagenet", masks="m2",
                    recipe_params=rp)
    pre = step05.clinical_preprocessor().fit(i2[i2.split == "train"][step05.CLIN])
    c = torch.tensor(pre.transform(vt[step05.CLIN]), dtype=torch.float32)
    for run, fs, lam, mm in (("student", "full", 0.5, True), ("control", "clinical_emb", 0.5, True),
                             ("image", "full", 0.0, False)):
        d = tmp_path / run
        (d / "weights").mkdir(parents=True)
        if mm:
            joblib.dump(pre, d / "clinical_preprocessor.joblib")
        ens = []
        for l in settings["lambdas"]:
            ps = []
            for s in settings["seeds"]:
                torch.manual_seed(100 * s + int(10 * l) + (fs == "full") + 7 * mm)
                if mm:
                    m = ResNet18Clin(9, 6, pretrained=False, dropout=rp["dropout"])
                    with torch.no_grad():
                        m.clin_fc.weight[:] = 1.0                 # clinical inputs matter
                else:
                    m = ResNet18In(9, pretrained=False, dropout=rp["dropout"])
                torch.save(m.state_dict(), d / "weights" / f"lambda{l:g}_seed{s}.pt")
                ps.append(step05.predict(m, x, torch.device("cpu"), clin=c if mm else None))
            ens.append(pd.DataFrame(dict(pid=vt.pid, split=vt.split, lam=l, p_student=np.mean(ps, axis=0))))
        pd.concat(ens).to_csv(d / "predictions_ensemble.csv", index=False)
        md5s = dict(cohort=step06.md5(tmp_path / "cohort.csv"), teacher_targets=step06.md5(t / fs / "targets_train.csv"),
                    index=step06.md5(tmp_path / "t2" / "tensors_index.csv"), masks_index="m", recipes_script="r")
        extra = dict(student_inputs="image_clinical", clinical_columns=step05.CLIN) if mm else {}
        (d / "config.json").write_text(json.dumps(dict(settings, selected_lambda=lam, teacher=str(t),
                                                       teacher_feature_set=fs, md5=md5s, **extra)))
    common = ["--cohort", str(tmp_path / "cohort.csv"), "--teacher", str(t), "--student", str(tmp_path / "student"),
              "--control", str(tmp_path / "control"), "--student-image", str(tmp_path / "image"), "--weights", str(tmp_path / "weights.pt"),
              "--results", str(tmp_path / "res"), "--n-boot", "50"]
    step06.main(common + ["--tensors", str(tmp_path / "t2"), "--l0-tol", "1"])
    return tmp_path, common


def run07(root, common, name="final", *extra):
    common = [c for c in common if c not in ("--n-boot", "50")]          # taken from the step-06 run
    step07.main(common + ["--eval06", str(root / "res" / "06_evaluate" / "final"), "--tensors", str(root / "t1"),
                          "--masks", str(root / "m1"), "--ispy2-tensors", str(root / "t2"),
                          "--ispy2-masks", str(root / "m2"), "--run-name", name, *extra])
    return root / "res" / "07_external_ispy1" / name


def test_external_outputs(setup, capsys):
    root, common = setup
    out = run07(root, common)
    log = capsys.readouterr().out
    assert "menopause: 100% missing" in log and "roi_fallback=1" in log
    m = pd.read_csv(out / "main_table.csv")
    assert "g" not in set(m.id) and (m.cohort == "ISPY1").all() and (m.n_external == 14).all()
    assert m.auroc.between(0, 1).all()
    t06 = pd.read_csv(root / "res" / "06_evaluate" / "final" / "main_table.csv").set_index("model")
    np.testing.assert_allclose(m.set_index("model").threshold, t06.threshold.reindex(m.model))   # I-SPY2 val
    chk = pd.read_csv(out / "val_check.csv")
    assert (chk.max_abs_diff <= 1e-4).all()
    imp = pd.read_csv(out / "imputation.csv").set_index("variable")
    coh = pd.read_csv(root / "cohort.csv")
    tr = coh[(coh.cohort == "ISPY2") & (coh.split == "train")]
    assert imp.n_missing["menopause"] == 14 and imp.value["menopause"] == tr.menopause.mode().iloc[0]
    assert imp.n_missing["HR"] == 1 and imp.value["HR"] == tr.HR.median()
    c = pd.read_csv(out / "comparisons.csv")
    assert set(zip(c.id_a, c.id_b)) >= {("d", "c"), ("d", "e"), ("d", "f"), ("d", "d0")}
    p = pd.read_csv(out / "predictions.csv")
    assert p.student.nunique() > 1 and p.student_img.notna().all()


def test_nothing_fitted_on_ispy1(setup):
    """Flipping the I-SPY1 labels leaves every I-SPY1 probability and threshold unchanged."""
    root, common = setup
    a = run07(root, common, "a")
    coh = pd.read_csv(root / "cohort.csv")
    e = coh.cohort == "ISPY1"
    coh.loc[e, "pCR"] = 1 - coh.loc[e, "pCR"]
    coh.to_csv(root / "cohort.csv", index=False)
    b = run07(root, common, "b", "--additional-run-reason", "test")
    pa, pb = (pd.read_csv(x / "predictions.csv").drop(columns="pCR") for x in (a, b))
    pd.testing.assert_frame_equal(pa, pb)
    ta, tb = (pd.read_csv(x / "main_table.csv").threshold for x in (a, b))
    np.testing.assert_allclose(ta, tb)


def test_run_once_and_reproduction_guard(setup):
    root, common = setup
    run07(root, common)
    with pytest.raises(SystemExit, match="already"):
        run07(root, common, "again")
    w = root / "student" / "weights" / "lambda0.5_seed0.pt"
    sd = torch.load(w)
    sd["net.conv1.weight"] = sd["net.conv1.weight"] * 2
    torch.save(sd, w)
    with pytest.raises(SystemExit, match="do not reproduce"):
        run07(root, common, "c", "--additional-run-reason", "x")


def test_crop_names_spy1(tmp_path):
    from ispy2pcr.data.breastdcedl import index_crop
    for f in ("ISPY1_1001_spy1_vis1_dce_aqc_0.nii.gz", "ISPY1_1001_spy1_vis1_mask.nii.gz",
              "ISPY1_1002_spy2_vis1_dce_aqc_1.nii.gz", "ISPY2-1_spy2_vis1_mask.nii.gz"):
        (tmp_path / f).write_bytes(b"")
    c = index_crop(tmp_path)
    assert set(c) == {"ISPY1_1001", "ISPY1_1002", "ISPY2-1"} and c["ISPY1_1001"]["mask"] and 0 in c["ISPY1_1001"]["dce"]


def test_crop_duplicate_prefers_dataset_tag(tmp_path):
    from ispy2pcr.data.breastdcedl import index_crop
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "ISPY1_1_spy2_vis1_dce_aqc_0.nii.gz").write_bytes(b"")
    (tmp_path / "b" / "ISPY1_1_spy1_vis1_dce_aqc_0.nii.gz").write_bytes(b"")
    assert "/b/" in index_crop(tmp_path, dataset="spy1")["ISPY1_1"]["dce"][0]
    with pytest.raises(ValueError, match="duplicated"):
        index_crop(tmp_path)


def test_seed_must_match_step06(setup):
    root, common = setup
    with pytest.raises(SystemExit, match="differs from the step-06 run"):
        step07.main([*[c for c in common if c not in ("--n-boot", "50")], "--n-boot", "10",
                     "--eval06", str(root / "res" / "06_evaluate" / "final"), "--tensors", str(root / "t1"),
                     "--masks", str(root / "m1"), "--ispy2-tensors", str(root / "t2"), "--ispy2-masks", str(root / "m2")])


def test_02d_without_patients_and_roi_frame_guard(tmp_path):
    """02d with no patient to process refuses and writes no masks_index.csv (job 4319371: a header-only file
    without pid made 07 fail with KeyError); every-patient-failed still writes pid / status; 07 explains."""
    step02d = _load("step02d", "02d_t0_masks.py")
    (tmp_path / "t").mkdir()
    (tmp_path / "crop").mkdir()
    pd.DataFrame(dict(pid=["ISPY1_1"], visit="T0", status="ok", source="breastdcedl")).to_csv(
        tmp_path / "t" / "tensors_index.csv", index=False)
    pd.DataFrame(dict(pid=["ISPY1_1"], dataset="spy1")).to_csv(tmp_path / "meta.csv", index=False)
    base = ["--crop", str(tmp_path / "crop"), "--tensors", str(tmp_path / "t"), "--meta", str(tmp_path / "meta.csv"),
            "--dataset", "spy1", "--workers", "1", "--results", str(tmp_path / "res")]
    with pytest.raises(SystemExit, match="no patient to process"):
        step02d.main(base + ["--out", str(tmp_path / "m0"), "--pids", "ISPY1_9"])
    empty = pd.read_csv(tmp_path / "m0" / "masks_index.csv")
    assert len(empty) == 0 and list(empty.columns[:2]) == ["pid", "status"]
    assert step02d.main(base + ["--out", str(tmp_path / "m1")]) == 1               # no crop mask: failed
    mi = pd.read_csv(tmp_path / "m1" / "masks_index.csv")
    assert list(mi.columns[:2]) == ["pid", "status"] and mi.status[0].startswith("error")
    with pytest.raises(SystemExit, match="no ok mask"):
        step07.roi_frame(["ISPY1_1"], str(tmp_path / "t"), str(tmp_path / "m1"))
    (tmp_path / "m2").mkdir()
    (tmp_path / "m2" / "masks_index.csv").write_text("tensor_match,roi_fallback,bbox_h,bbox_w,area_px\n")
    with pytest.raises(SystemExit, match="no pid / status"):
        step07.roi_frame(["ISPY1_1"], str(tmp_path / "t"), str(tmp_path / "m2"))
