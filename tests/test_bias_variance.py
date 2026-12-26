"""Step 09 (bias / variance diagnosis) on fake data: table from saved runs (no test row read), nested stratified
subsamples, learning curves resumable with the step-08 partition, capacity sweep."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402
from test_repeated_cv import data, run as run08  # noqa: E402,F401  (fixture: fake cohort, tensors, masks)
from test_train_teacher import n_visits, run as run04  # noqa: E402

_spec = importlib.util.spec_from_file_location("step09", os.path.join(ROOT, "scripts", "09_bias_variance.py"))
step09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step09)


def fake_student(root, name, coh, selected, seeds=(0, 1)):
    """config / history / predictions_ensemble of a finished step-05 run (val AND test rows; test has junk)."""
    d = root / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(dict(selected_lambda=selected)))
    rng = np.random.default_rng(len(name))
    h = [dict(lam=lam, seed=s, epoch=e, train_auroc=0.6 + 0.1 * e + 0.01 * s, val_auroc=0.55)
         for lam in {0.0, selected} for s in seeds for e in range(3)]
    pd.DataFrame(h).to_csv(d / "history.csv", index=False)
    vt = coh[coh.split.isin(["val", "test"])]
    pd.concat([vt[["pid", "split"]].assign(lam=lam, p_student=rng.random(len(vt))) for lam in {0.0, selected}]
              ).to_csv(d / "predictions_ensemble.csv", index=False)
    return d


def base_args(root, name, *extra):
    return ["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"), "--masks", str(root / "m"),
            "--embeddings", str(root / "emb.csv"), "--expected-visits", str(n_visits(root)), "--folds", "2",
            "--partition-seeds", "0", "1", "--inner-folds", "2", "--seeds", "0", "--reg-epochs", "1",
            "--roi-size", "16", "--resnet-weights", "none", "--c-grid", "0.01", "0.1", "--pca-components", "3",
            "--fractions", "0.5", "1.0", "--device", "cpu", "--results", str(root / "res"), "--run-name", name,
            *extra]


def test_stratified_subsample_nested():
    y = np.array([0] * 70 + [1] * 30)
    s = {f: step09.stratified_subsample(y, f, [0, 3]) for f in (0.25, 0.5, 0.75, 1.0)}
    assert [len(v) for v in s.values()] == [26, 50, 74, 100]      # round per class (18+8, 35+15, 52+22)
    assert y[s[0.5]].sum() == 15 and set(s[0.25]) <= set(s[0.5]) <= set(s[0.75])
    assert not np.array_equal(s[0.5], step09.stratified_subsample(y, 0.5, [0, 4]))     # fold-specific seed


def test_full_run(data, capsys):
    coh = pd.read_csv(data / "cohort.csv")
    coh = coh[coh.cohort == "ISPY2"]
    teacher = run04(data, "t", "--embeddings", str(data / "emb.csv"))
    st, ct, im = (fake_student(data, n, coh, s) for n, s in (("mm", 0.75), ("ctrl", 0.5), ("img", 0.0)))
    torch.save(A1_MRI_CNN(in_ch=9).state_dict(), data / "weights.pt")
    run08(data, "cv")
    cv08 = data / "res" / "08_repeated_cv" / "cv"
    runs = ["--teacher", str(teacher), "--student", str(st), "--control", str(ct), "--student-image", str(im),
            "--weights", str(data / "weights.pt"), "--cv08", str(cv08)]
    assert step09.main(base_args(data, "b", *runs, "--max-new-units", "1"))[1] is None      # curves unfinished
    out = data / "res" / "09_bias_variance" / "b"
    assert "partition = step 08 (checked)" in capsys.readouterr().out
    table, curves = step09.main(base_args(data, "b", *runs))
    assert "1 already done" in capsys.readouterr().out
    t = table.set_index("id")
    assert list(t.index) == ["a", "b", "g", "d", "e", "f", "img", "cnn"]
    # students: last-epoch per-seed train AUROC (0.6 + 0.2 + 0.005), val of the ensemble from val rows only
    assert t.train_insample["d"] == pytest.approx(0.805) and t.n_seeds["d"] == 2 and t.lam["f"] == 0.5
    assert np.isnan(t.gap_train_insample_val["d"]) and t.gap_seed["d"] == pytest.approx(0.805 - 0.55)
    assert t.lam["e"] == 0.0 and np.isnan(t.train_oof["d"]) and 0 <= t.val["d"] <= 1
    # LRs: OOF from step 04, in-sample >= OOF typically; step-08 columns filled
    for m in ("a", "b", "g"):
        assert 0 <= t.train_oof[m] <= 1 and 0 <= t.train_insample[m] <= 1
    assert t.cv08_n_folds["a"] == 4 and not np.isnan(t.cv08_train_insample_seed_mean["d"]) and not np.isnan(t.cv08_train_oof["g"])
    assert np.isnan(t.cv08_test_mean["img"]) and not np.isnan(t.curve100_rep0_test_mean["img"])
    assert np.isnan(t.cv08_test_mean["cnn"]) and "NOT REPRODUCED" in t.note["cnn"]        # random weights
    L = pd.read_csv(out / "learning_curves.csv")
    assert len(L) == 2 * 2 * 4 and set(L.id) == {"a", "e", "d", "img"}
    half, full = (L[L.fraction == f].set_index(['fold', 'id']).n_train for f in (0.5, 1.0))
    assert (half < full.reindex(half.index)).all()
    assert (out / "learning_curves.png").stat().st_size > 1000
    assert set(curves.columns) >= {"train_auroc_mean", "test_auroc_mean", "gap_mean"}
    cap = pd.read_csv(out / "capacity_fold_metrics.csv")
    assert len(cap) == 4 * 3 and set(cap.model) == set(step09.CAPACITY)
    comp = pd.read_csv(out / "capacity_comparisons.csv")
    assert list(comp.model_a) == ["lr_pairs", "hgb"] and (comp.n_folds == 4).all()
    # capacity lr = step-08 row a (same pipeline, same partition)
    fm08 = pd.read_csv(cv08 / "fold_metrics.csv").query("id == 'a'").set_index(["rep", "fold"]).auroc
    lr = cap[cap.model == "lr"].set_index(["rep", "fold"]).test_auroc
    np.testing.assert_allclose(lr.reindex(fm08.index), fm08, atol=1e-9)
    # another setting -> refused
    with pytest.raises(SystemExit, match="other settings"):
        step09.main(base_args(data, "b", *runs, "--lambda-image", "0.5"))


def test_table_ignores_test_rows(data):
    """Corrupting every test row of the step-04 predictions and student ensembles changes nothing in the table."""
    coh = pd.read_csv(data / "cohort.csv")
    coh = coh[coh.cohort == "ISPY2"]
    teacher = run04(data, "t", "--embeddings", str(data / "emb.csv"))
    st = fake_student(data, "mm", coh, 0.75)
    runs = ["--teacher", str(teacher), "--student", str(st), "--parts", "table"]
    t1, _ = step09.main(base_args(data, "x", *runs))
    for f in [teacher / fs / "predictions.csv" for fs in ("clinical", "clinical_emb", "full")] + \
            [st / "predictions_ensemble.csv"]:
        p = pd.read_csv(f)
        col = "p_teacher" if "p_teacher" in p else "p_student"
        p.loc[p.split == "test", col] = 0.123
        p.to_csv(f, index=False)
    t2, _ = step09.main(base_args(data, "x", *runs))
    pd.testing.assert_frame_equal(t1, t2)
