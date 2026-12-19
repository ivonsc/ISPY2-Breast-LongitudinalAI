"""Tests for scripts/04_train_teacher.py and ispy2pcr.data.spacing on synthetic data."""
import functools
import importlib.util
import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "step04", os.path.join(os.path.dirname(__file__), "..", "scripts", "04_train_teacher.py"))
step04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step04)
step04.bootstrap_ci = functools.partial(step04.bootstrap_ci, n_boot=50)       # fast tests
FIXED = {"ISPY2-208265": 0.765626, "ISPY2-627981": 0.897508, "ISPY2-726091": 1.0, "ISPY2-934459": 1.0}


def make_fake_teacher_data(root, n=(120, 40, 40), seed=0):
    """cohort.csv, embeddings_T0.csv and a tensor folder; pCR drives the FTV drop and one embedding axis."""
    rng = np.random.default_rng(seed)
    N = sum(n)
    pid = [*FIXED] + [f"ISPY2-{i:06d}" for i in range(N - len(FIXED))]
    y = rng.integers(0, 2, N)
    coh = pd.DataFrame(dict(
        pid=pid, cohort="ISPY2", split=np.repeat(["train", "val", "test"], n), pCR=y, age=rng.normal(50, 10, N),
        menopause=np.where(rng.random(N) < .05, np.nan, rng.integers(0, 2, N)), tum_vol=rng.lognormal(9.5, .8, N),
        HR=rng.integers(0, 2, N), HER2=rng.integers(0, 2, N), TripleNeg=rng.integers(0, 2, N)))
    extra = coh.iloc[:1].assign(pid="ISPY1-1", cohort="ISPY1", split="external")
    pd.concat([coh, extra]).to_csv(root / "cohort.csv", index=False)
    e = rng.normal(size=(N, 256)) + y[:, None] * .1
    e[:, 5] = 0                                                     # dead unit, as in the CBMS CNN
    pd.DataFrame(e, columns=[f"img_{i}" for i in range(256)]).assign(pid=pid, visit="T0").to_csv(
        root / "emb.csv", index=False)
    (root / "tens").mkdir()
    rows = [dict(pid=p, visit="T0", source="breastdcedl", status="ok", ftv_ml=-1.0) for p in pid]
    for k, v in enumerate(("T1", "T2", "T3"), 1):
        for p, tv, yi in zip(pid, coh.tum_vol, y):
            if p in FIXED or rng.random() > .2:
                rows.append(dict(pid=p, visit=v, source="idc", status="ok",
                                 ftv_ml=tv / 1000 * np.exp(-k * (.3 + .4 * yi) + rng.normal(0, .5))))
    idx = pd.DataFrame(rows)
    idx.to_csv(root / "tens" / "tensors_index.csv", index=False)
    m = idx[idx.source == "idc"].rename(columns={"pid": "PatientID"})[["PatientID", "visit"]]
    pd.concat([m.assign(series_type="dce"), m.assign(series_type="mask"),
               pd.DataFrame([dict(PatientID="ISPY1-1", visit="T1", series_type="dce")])]).to_csv(
        root / "tens" / "idc_manifest.csv", index=False)


def n_visits(root):
    return int((pd.read_csv(root / "tens" / "tensors_index.csv").source == "idc").sum())


def run(root, name, *extra):
    step04.main(["--cohort", str(root / "cohort.csv"), "--embeddings", str(root / "emb.csv"), "--tensors",
                 str(root / "tens"), "--results", str(root / "res"), "--run-name", name,
                 "--expected-visits", str(n_visits(root)),
                 "--c-grid", "0.001", "0.01", "0.1", *extra])
    return root / "res" / "04_train_teacher" / name


@pytest.fixture
def data(tmp_path):
    make_fake_teacher_data(tmp_path)
    return tmp_path


def test_outputs_and_no_test_metrics(data):
    out = run(data, "a")
    p = pd.read_csv(out / "predictions.csv")
    assert p.split.value_counts().to_dict() == {"train": 120, "val": 40, "test": 40}
    assert p.p_teacher.between(0, 1).all() and "pCR" not in p
    assert p[p.split == "train"].fold.notna().all() and p[p.split != "train"].fold.isna().all()
    tr = pd.read_csv(out / "targets_train.csv")                     # what step 05 reads: train only, out-of-fold
    assert set(tr.pid) == set(p.pid[p.split == "train"]) and tr.fold.notna().all()
    assert list(tr) == ["pid", "fold", "p_teacher"]
    m = pd.read_csv(out / "metrics.csv").set_index("split")
    assert list(m.index) == ["train_oof", "val"] and m.auroc["train_oof"] > 0.6
    g = pd.read_csv(out / "c_grid.csv")
    assert g.selected.sum() == 1 and g.val_auroc[g.selected].item() == g.val_auroc.max()
    assert m.auroc["val"] == pytest.approx(g.val_auroc.max())
    cfg = json.load(open(out / "config.json"))
    assert cfg["selected_C"] == g.C[g.selected].item()
    coef = pd.read_csv(out / "coefficients.csv")
    assert len(coef) == 6 + 7 + 3 + 10 and coef.coef.notna().all()


def test_test_patients_do_not_influence_anything(data):
    a = run(data, "a")
    coh, emb = pd.read_csv(data / "cohort.csv"), pd.read_csv(data / "emb.csv")
    t = coh.split == "test"
    coh.loc[t, "pCR"] = 1 - coh.loc[t, "pCR"]
    coh.loc[t, "age"] += 1000
    coh.to_csv(data / "cohort.csv", index=False)
    cols = [c for c in emb if c.startswith("img_")]
    emb.loc[emb.pid.isin(coh.pid[t]), cols] *= 50
    emb.to_csv(data / "emb.csv", index=False)
    b = run(data, "b")
    for f in ("metrics.csv", "c_grid.csv", "coefficients.csv"):
        assert (a / f).read_text() == (b / f).read_text()
    pa, pb = (pd.read_csv(x / "predictions.csv").query("split != 'test'") for x in (a, b))
    pd.testing.assert_frame_equal(pa, pb)


def test_train_probabilities_are_out_of_fold(data):
    """Recompute one fold by hand: the pipeline (imputer, scaler, PCA, LR) is fitted without its patients."""
    out = run(data, "a")
    args = type("A", (), dict(cohort=data / "cohort.csv", embeddings=data / "emb.csv", tensors=str(data / "tens"),
                              allow_incomplete=False, missing="indicator",
                              expected_visits=n_visits(data)))
    df, emb_cols, _ = step04.load_data(args)
    assert df[df.split == "test"].pCR.isna().all()
    p = pd.read_csv(out / "predictions.csv").set_index("pid")
    tr = df[df.split == "train"]
    f = tr.pid.map(p.fold)
    C = json.load(open(out / "config.json"))["selected_C"]
    m = step04.make_model(emb_cols, 10, C).fit(tr[f != 2], tr.pCR[f != 2].astype(int))
    np.testing.assert_allclose(m.predict_proba(tr[f == 2])[:, 1], p.p_teacher[tr.pid[f == 2]], rtol=1e-6)
    in_sample = joblib.load(out / "teacher.joblib").predict_proba(tr)[:, 1]
    assert not np.allclose(in_sample, p.p_teacher[tr.pid], atol=1e-3)


def test_ftv_ratios_use_corrected_t0_and_tum_vol_stays(data):
    out = run(data, "a")
    f = pd.read_csv(out / "features.csv").set_index("pid")
    coh = pd.read_csv(data / "cohort.csv").set_index("pid")
    idx = pd.read_csv(data / "tens" / "tensors_index.csv").set_index(["pid", "visit"])
    for pid, k in FIXED.items():
        t0 = coh.tum_vol[pid] / 1000 * k
        assert f.FTV_T0[pid] == pytest.approx(t0, rel=1e-5)
        assert f.FTV_T2_ratio[pid] == pytest.approx(idx.ftv_ml[(pid, "T2")] / t0, rel=1e-5)
    other = f.index.difference(FIXED)
    np.testing.assert_allclose(f.FTV_T0[other], coh.tum_vol[other] / 1000)
    assert (f.missing_T1 == f.FTV_T1.isna()).all() and f.missing_T1.sum() > 0
    c = pd.read_csv(out / "ftv_t0_corrections.csv").set_index("pid")
    assert c.factor.round(6).to_dict() == FIXED
    args = type("A", (), dict(cohort=data / "cohort.csv", embeddings=data / "emb.csv", tensors=str(data / "tens"),
                              allow_incomplete=False, missing="indicator",
                              expected_visits=n_visits(data)))
    df = step04.load_data(args)[0].set_index("pid")                 # clinical variable as in CBMS
    np.testing.assert_allclose(df.tum_vol, coh.tum_vol[df.index])


def test_unfinished_stream_is_refused(data):
    """Pending or failed visits must not be silently taken as absent."""
    p = data / "tens" / "tensors_index.csv"
    idx = pd.read_csv(p)
    i = idx.index[(idx.visit == "T3")][0]
    idx.loc[i, "status"] = "error: ValueError: x"
    idx.to_csv(p, index=False)
    with pytest.raises(SystemExit, match="1 patient-visits of IDC have no tensor"):
        run(data, "a")
    out = run(data, "b", "--allow-incomplete")
    assert pd.read_csv(out / "features.csv").set_index("pid").missing_T3[idx.pid[i]] == 1
    os.remove(data / "tens" / "idc_manifest.csv")
    with pytest.raises(SystemExit, match="idc_manifest.csv not found"):
        run(data, "c")


def test_missing_exclude(data):
    p = pd.read_csv(run(data, "a", "--missing", "exclude") / "predictions.csv")
    assert 0 < len(p) < 200 and p.complete_visits.all()


def test_truncated_manifest_is_refused(data):
    """00c --limit 2 rewrites idc_manifest.csv: the other visits must not be taken as absent."""
    p = data / "tens" / "idc_manifest.csv"
    m = pd.read_csv(p)
    m[m.PatientID.isin(list(FIXED)[:2])].to_csv(p, index=False)
    with pytest.raises(SystemExit, match="the manifest has 6 patient-visits"):
        run(data, "a")


def test_visit_with_only_one_series_is_absent(data):
    p = data / "tens" / "idc_manifest.csv"
    idx = pd.read_csv(data / "tens" / "tensors_index.csv")
    gone = next(x for x in idx.pid.unique() if not ((idx.pid == x) & (idx.visit == "T1")).any())
    pd.concat([pd.read_csv(p), pd.DataFrame([dict(PatientID=gone, visit="T1", series_type="dce")])]).to_csv(
        p, index=False)
    assert pd.read_csv(run(data, "a") / "features.csv").set_index("pid").missing_T1[gone] == 1


def test_almost_constant_probabilities_are_flagged(data, capsys):
    run(data, "a", "--c-grid", "1e-7")
    assert "almost constant" in capsys.readouterr().out
