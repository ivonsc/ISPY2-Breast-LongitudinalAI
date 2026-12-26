"""Step 08 (repeated CV on the pooled I-SPY2 cohort) on fake data: fold coverage, resumption, no outer-test label
used for any model of its fold, Nadeau-Bengio test."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.eval.metrics import corrected_resampled_ttest  # noqa: E402
from test_train_teacher import make_fake_teacher_data, n_visits  # noqa: E402

_spec = importlib.util.spec_from_file_location("step08", os.path.join(ROOT, "scripts", "08_repeated_cv.py"))
step08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step08)


@pytest.fixture
def data(tmp_path):
    make_fake_teacher_data(tmp_path, n=(30, 10, 10))
    rng = np.random.default_rng(3)
    coh = pd.read_csv(tmp_path / "cohort.csv")
    coh = coh[coh.cohort == "ISPY2"]
    (tmp_path / "m").mkdir()
    for p, y in zip(coh.pid, coh.pCR):
        x = rng.random((9, 24, 24)).astype(np.float32) * 50
        x[:, 8:16, 8:16] += 40 * y
        np.save(tmp_path / "tens" / f"{p}_T0.npy", x)
    pd.DataFrame(dict(pid=coh.pid, status="ok", tensor_match=True, cy=11.5, cx=11.5, roi_fallback=0)).to_csv(
        tmp_path / "m" / "masks_index.csv", index=False)
    return tmp_path


def run(root, name, *extra):
    return step08.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"), "--masks",
                        str(root / "m"), "--embeddings", str(root / "emb.csv"), "--expected-visits",
                        str(n_visits(root)), "--folds", "2", "--partition-seeds", "0", "1", "--inner-folds", "2",
                        "--seeds", "0", "--reg-epochs", "1", "--roi-size", "16", "--resnet-weights", "none",
                        "--c-grid", "0.01", "0.1", "--pca-components", "3", "--device", "cpu",
                        "--results", str(root / "res"), "--run-name", name, *extra])


def test_outputs_and_coverage(data):
    summ, comp = run(data, "a")
    out = data / "res" / "08_repeated_cv" / "a"
    P = pd.read_csv(out / "predictions.csv")
    assert set(P.columns) >= {"pid", "rep", "fold", "pCR"} | {m for _, m in step08.MODELS}
    for _, g in P.groupby("rep"):
        assert len(g) == 50 and g.pid.is_unique                 # all 982-analogue patients, test labels included
    assert len(pd.read_csv(out / "fold_metrics.csv")) == 4 * 6 and len(pd.read_csv(out / "repeat_metrics.csv")) == 12
    fm = pd.read_csv(out / "fold_metrics.csv")
    st = fm[fm.id.isin(["d", "e", "f"])]
    np.testing.assert_allclose(st.brier, st.brier_shifted)                # students: no shift
    assert (fm[fm.id == "a"].brier != fm[fm.id == "a"].brier_shifted).all()
    assert list(comp[["id_a", "id_b"]].itertuples(index=False, name=None)) == step08.COMPARISONS
    assert (comp.n_folds == 4).all() and (comp.df == 3).all()
    info = json.loads((out / "folds" / "rep0_fold0.json").read_text())
    assert len(info["inner_oof_C_full"]) == 2 and info["n_train"] + info["n_test"] == 50
    assert abs(info["target_mean_used_full"] - info["n_pcr_train"] / info["n_train"]) < 0.15     # prior shift
    seeds = pd.read_csv(out / "folds" / "rep0_fold0_seeds.csv")
    assert sorted(seeds.lam.unique()) == [0.0, 0.5, 0.75]
    assert summ.set_index("id").uses_T1_T3.to_dict() == dict(a=False, b=False, d=False, e=False, f=False, g=True)


def test_resume_fold_by_fold(data, capsys):
    assert run(data, "r", "--max-new-folds", "1") is None
    folds = data / "res" / "08_repeated_cv" / "r" / "folds"
    assert sorted(f.name for f in folds.glob("*.csv") if "seeds" not in f.name) == ["rep0_fold0.csv"]
    first = (folds / "rep0_fold0.csv").stat().st_mtime_ns
    run(data, "r")
    assert "1 already done" in capsys.readouterr().out and (folds / "rep0_fold0.csv").stat().st_mtime_ns == first
    run(data, "full")
    a, b = (pd.read_csv(data / "res" / "08_repeated_cv" / n / "predictions.csv") for n in ("r", "full"))
    pd.testing.assert_frame_equal(a, b, atol=1e-6)               # resumed = uninterrupted
    with pytest.raises(SystemExit, match="other settings"):
        run(data, "r", "--lambda-full", "0.5")
    cfg = data / "res" / "08_repeated_cv" / "r" / "config.json"
    c = json.loads(cfg.read_text())
    c["md5"]["code_08_repeated_cv.py"] = "changed"                 # another code version
    cfg.write_text(json.dumps(c))
    with pytest.raises(SystemExit, match="other settings"):
        run(data, "r")
    part = data / "res" / "08_repeated_cv" / "full" / "partition.csv"
    pp = pd.read_csv(part)
    pp.loc[0, "fold"] = 1 - pp.loc[0, "fold"]
    pp.to_csv(part, index=False)
    with pytest.raises(SystemExit, match="partition differs"):
        run(data, "full")


def test_outer_test_labels_unused(data):
    """Flipping the labels of the outer-test patients changes no prediction of that fold."""
    args = SimpleArgs(data)
    df, emb_cols, _ = step08.load_all(args)
    arrays = step08.roi_arrays(df, 16)
    y = df.pCR.astype(int).to_numpy()
    tr, te = next(iter(step08.StratifiedKFold(2, shuffle=True, random_state=0).split(df, y)))
    p1, _, _ = step08.run_fold(df, tr, te, 0, 0, emb_cols, arrays, args, step08.torch.device("cpu"))
    df2 = df.copy()
    df2.loc[te, "pCR"] = 1 - df2.loc[te, "pCR"]
    p2, _, _ = step08.run_fold(df2, tr, te, 0, 0, emb_cols, arrays, args, step08.torch.device("cpu"))
    cols = [m for _, m in step08.MODELS]
    np.testing.assert_allclose(p1[cols].to_numpy(), p2[cols].to_numpy(), atol=1e-6)


class SimpleArgs:
    def __init__(self, root):
        self.cohort, self.tensors, self.masks = str(root / "cohort.csv"), str(root / "tens"), str(root / "m")
        self.embeddings, self.expected_visits, self.allow_incomplete = str(root / "emb.csv"), n_visits(root), False
        self.ftv_eps, self.pca_components, self.c_grid, self.inner_folds, self.seed = 0.01, 3, [0.01, 0.1], 2, 0
        self.seeds, self.lambda_full, self.lambda_ctrl, self.recipe, self.reg_epochs = [0], 0.75, 0.5, "reg_short", 1
        self.roi_size, self.resnet_weights, self.lr, self.clin_lr, self.batch_size = 16, "none", 1e-4, 1e-3, 16
        self.temperature = 1.0


def test_nadeau_bengio():
    d = np.array([0.02, 0.01, 0.03, -0.01, 0.02])
    r = corrected_resampled_ttest(d, 80, 20)
    se = np.sqrt((1 / 5 + 20 / 80) * d.var(ddof=1))
    assert r["t"] == pytest.approx(d.mean() / se) and r["J"] == 5
    from scipy import stats
    assert r["p"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / se), 4))
    assert r["ci_low"] == pytest.approx(d.mean() - stats.t.ppf(.975, 4) * se)
    naive = d.mean() / np.sqrt(d.var(ddof=1) / 5)
    assert abs(r["t"]) < abs(naive)                              # the correction widens the CI
