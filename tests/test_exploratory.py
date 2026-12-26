"""Step 08b (exploratory E1 / E2 / E5 in the step-08 framework) on fake data."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(__file__))
from test_repeated_cv import SimpleArgs, data, run as run08  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location("step08b", os.path.join(ROOT, "scripts", "08b_exploratory.py"))
step08b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step08b)


@pytest.fixture
def xdata(data):
    """+ cohort subtype and a 04b kinetic file (T0 columns, some NaN)."""
    coh = pd.read_csv(data / "cohort.csv")
    coh["subtype"] = np.where(coh.TripleNeg == 1, "TripleNeg", np.where(coh.HER2 == 1, "HER2pos", "HRposHER2neg"))
    coh.to_csv(data / "cohort.csv", index=False)
    rng = np.random.default_rng(5)
    k = coh[coh.cohort == "ISPY2"][["pid"]].copy()
    k["PE_T0"], k["LE_T0"], k["SER_T0"] = rng.random(len(k)) + coh.pCR[:len(k)].to_numpy(), rng.random(len(k)), 1.0
    k.loc[k.index[:2], ["PE_T0", "LE_T0", "SER_T0"]] = np.nan
    k["kin_nan_T0"] = k.PE_T0.isna().astype(int)
    k["ser_nan_T0"] = 0
    k["PE_T1"] = 0.0                                     # other 04b columns are ignored
    k.to_csv(data / "kin.csv", index=False)
    return data


def run(root, name, *extra):
    return step08b.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"), "--masks",
                         str(root / "m"), "--embeddings", str(root / "emb.csv"), "--kinetic", str(root / "kin.csv"),
                         "--cv08", str(root / "res" / "08_repeated_cv" / "cv"), "--expected-visits",
                         str(pd.read_csv(root / "tens" / "tensors_index.csv").source.eq("idc").sum()),
                         "--folds", "2", "--partition-seeds", "0", "1", "--inner-folds", "2", "--seeds", "0",
                         "--reg-epochs", "1", "--roi-size", "16", "--resnet-weights", "none", "--c-grid", "0.01",
                         "0.1", "--pca-components", "3", "--device", "cpu", "--results", str(root / "res"),
                         "--run-name", name, *extra])


def test_reduction_target_and_holm():
    df = pd.DataFrame(dict(FTV_T0=[10.0, 10, 10, 10, 10], FTV_T1=[5, 5, np.nan, np.nan, 50],
                           FTV_T2=[2, np.nan, np.nan, np.nan, np.nan], FTV_T3=[np.nan, 1, 4, np.nan, np.nan]))
    r = step08b.ftv_reduction_target(df)
    np.testing.assert_allclose(r[:3], [0.8, 0.9, 0.6])     # last available: T2, T3, T3
    assert np.isnan(r[3]) and r[4] == -1.0                   # no later visit -> masked; growth 5x -> clipped
    assert list(step08b.last_visit(df)) == ["T2", "T3", "T3", "", "T1"]
    np.testing.assert_allclose(step08b.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])


def test_mu0_reproduces_step08_student(xdata):
    """E2 with mu = 0 = the step-08 row d student (same seed, same data): bit-identical predictions."""
    args = SimpleArgs(xdata)
    args.kinetic = str(xdata / "kin.csv")
    df, emb_cols, _ = step08b.load(args)
    win, offs, x = step08b.step08.roi_arrays(df, 16)
    tr, te = np.arange(0, 50, 2), np.arange(1, 50, 2)
    s05 = step08b.step05
    pre = s05.clinical_preprocessor().fit(df.iloc[tr][step08b.CLIN])
    c_tr, c_te = s05.clinical_tensor(pre, df.iloc[tr]), s05.clinical_tensor(pre, df.iloc[te])
    sargs = step08b.step08.student_args(args, [0.1] * 6, -0.3)
    y = torch.tensor(df.pCR.to_numpy()[tr], dtype=torch.float32)
    pt = torch.rand(len(tr), generator=torch.Generator().manual_seed(1))
    m05, *_ = s05.train_resnet(0.75, 3, (x[tr], y, pt, x[te], df.pCR.to_numpy()[te], win[tr], offs[tr], c_tr, c_te),
                               sargs, torch.device("cpu"))
    r = torch.tensor(df.ftv_reduction.to_numpy()[tr], dtype=torch.float32)
    m0, _ = step08b.train_aux(0.75, 0.0, 3, (x[tr], y, pt, win[tr], offs[tr], c_tr, r), sargs, torch.device("cpu"))
    p05 = s05.predict(m05, x[te], torch.device("cpu"), clin=c_te)
    np.testing.assert_array_equal(p05, s05.predict(m0, x[te], torch.device("cpu"), clin=c_te))
    m1, info = step08b.train_aux(0.75, 0.5, 3, (x[tr], y, pt, win[tr], offs[tr], c_tr, r), sargs, torch.device("cpu"))
    assert not np.array_equal(p05, s05.predict(m1, x[te], torch.device("cpu"), clin=c_te))
    assert info["aux_train_mse_last_epoch"] >= 0


def test_outer_test_labels_and_targets_unused(xdata):
    args = SimpleArgs(xdata)
    args.kinetic, args.mu = str(xdata / "kin.csv"), 0.5
    df, emb_cols, _ = step08b.load(args)
    arrays = step08b.step08.roi_arrays(df, 16)
    y = df.pCR.astype(int).to_numpy()
    tr, te = next(iter(step08b.step08.StratifiedKFold(2, shuffle=True, random_state=0).split(df, y)))
    p1, _, _ = step08b.run_fold(df, tr, te, 0, 0, emb_cols, arrays, args, torch.device("cpu"))
    df2 = df.copy()
    df2.loc[te, "pCR"] = 1 - df2.loc[te, "pCR"]
    df2.loc[te, "ftv_reduction"] = 0.99                       # privileged target of the outer-test patients
    p2, _, _ = step08b.run_fold(df2, tr, te, 0, 0, emb_cols, arrays, args, torch.device("cpu"))
    cols = ["clinical_kin0", "student_aux", "aux_reduction_pred"]
    np.testing.assert_allclose(p1[cols].to_numpy(), p2[cols].to_numpy(), atol=1e-6)


def test_full_run(xdata, capsys):
    run08(xdata, "cv", "--max-new-folds", "1")                # step 08 unfinished
    assert run(xdata, "x") is None
    assert "comparisons and E5 wait" in capsys.readouterr().out
    run08(xdata, "cv")
    summ, comp, subs = run(xdata, "x")
    log = capsys.readouterr().out
    assert "4 already done" in log and "last visit used: T3 " in log and "none (masked)" in log
    out = xdata / "res" / "08b_exploratory" / "x"
    assert list(summ.id) == ["a", "d", "e", "f", "g", "E1", "E2"]
    fam = comp[comp.family == "holm"]
    assert list(zip(fam.id_a, fam.id_b)) == step08b.FAMILY
    np.testing.assert_allclose(fam.p_holm, step08b.holm(fam.p.to_numpy()))
    assert (fam.p_holm >= fam.p - 1e-12).all() and comp[comp.family == "descriptive"].p_holm.isna().all()
    # rows a, d of step 08 reused unchanged
    fm08 = pd.read_csv(xdata / "res" / "08_repeated_cv" / "cv" / "fold_metrics.csv")
    fm = pd.read_csv(out / "fold_metrics.csv")
    for mid in ("a", "d"):
        np.testing.assert_allclose(fm[fm.id == mid].auroc.to_numpy(), fm08[fm08.id == mid].auroc.to_numpy())
    assert set(subs.subtype) == set(step08b.SUBTYPES) and set(subs.level) == {"fold", "repeat"}
    rep = subs[subs.level == "repeat"]
    assert (rep.n_units == 2).all() and len(rep) == 7 * 3
    assert (out / "aux_task.csv").exists()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["holm_family"] == ["E1-a", "E1-d", "E2-a", "E2-d"] and cfg["mu"] == 0.5
    assert sum(cfg["aux_last_visit_counts"].values()) == 50
    assert (fm[fm.id == "E1"].brier != fm[fm.id == "E1"].brier_shifted).all()
    np.testing.assert_allclose(fm[fm.id == "E2"].brier, fm[fm.id == "E2"].brier_shifted)
    with pytest.raises(SystemExit, match="differs from step 08"):
        run(xdata, "z", "--clin-lr", "0.01")
    with pytest.raises(SystemExit, match="differs from step 08"):
        run(xdata, "y", "--lambda-full", "0.5")
    part = xdata / "res" / "08_repeated_cv" / "cv" / "partition.csv"
    pp = pd.read_csv(part)
    pp.loc[0, "fold"] = 1 - pp.loc[0, "fold"]
    pp.to_csv(part, index=False)
    with pytest.raises(SystemExit, match="partition"):
        run(xdata, "x")
