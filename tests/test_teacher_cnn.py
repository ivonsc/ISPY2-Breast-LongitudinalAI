"""Step 04c (longitudinal CNN teacher) on fake data: OOF layout readable by step 05, no test label used."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step04c = _load("step04c", "04c_teacher_longitudinal_cnn.py")
step05 = _load("step05", "05_train_student.py")
from test_kinetic_features import _visit_data  # noqa: E402
from test_train_teacher import make_fake_teacher_data  # noqa: E402


@pytest.fixture
def data(tmp_path):
    make_fake_teacher_data(tmp_path, n=(40, 16, 16))
    vm = _visit_data(tmp_path)
    idx = pd.read_csv(tmp_path / "tens" / "tensors_index.csv")
    idx["pixel_spacing"] = np.where(idx.visit == "T0", np.nan, 0.5)
    idx.to_csv(tmp_path / "tens" / "tensors_index.csv", index=False)
    vm = vm.assign(cy=3.5, cx=3.5, roi_centre="mask_centroid")
    vm.to_csv(tmp_path / "vm" / "visit_masks.csv", index=False)
    pd.DataFrame(dict(pid=idx[idx.visit == "T0"].pid, status="ok", cy=3.5, cx=3.5)).to_csv(
        tmp_path / "m0" / "masks_index.csv", index=False)
    coh = pd.read_csv(tmp_path / "cohort.csv")
    pd.DataFrame(dict(pid=coh.pid, xy_spacing=1.0)).to_csv(tmp_path / "meta.csv", index=False)
    return tmp_path


def run(root, name, *extra):
    from test_train_teacher import n_visits
    step04c.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"), "--t0-masks",
                  str(root / "m0"), "--visit-masks", str(root / "vm"), "--meta", str(root / "meta.csv"),
                  "--roi-size", "8", "--epochs", "1", "--folds", "2", "--seeds", "0", "--resnet-weights", "none",
                  "--device", "cpu", "--expected-visits", str(n_visits(root)), "--results", str(root / "res"),
                  "--run-name", name, *extra])
    return root / "res" / "04c_teacher_cnn" / name


def test_teacher_cnn_outputs(data):
    out = run(data, "a", "--fusion", "attention")
    cfg = json.loads((out / "config.json").read_text())
    assert set(cfg["feature_sets"]) == {"longitudinal", "t0_only"} and cfg["feature_sets"]["longitudinal"]["oof"]
    assert not any(c.endswith(("_T1", "_T2", "_T3")) for c in cfg["feature_sets"]["t0_only"]["tabular"])
    coh = pd.read_csv(data / "cohort.csv")
    for fs in ("longitudinal", "t0_only"):
        p = pd.read_csv(out / fs / "predictions.csv")
        assert set(p.split) == {"train", "val", "test"} and p.p_teacher.between(0, 1).all()
        t, _, _ = step05.load_teacher_targets(str(out), fs)                       # step-05 compatible
        assert set(t.pid) == set(coh.pid[(coh.split == "train") & (coh.cohort == "ISPY2")])
    r = pd.read_csv(out / "rois.csv")
    from ispy2pcr.data.spacing import SPACING_FIX, true_spacing
    t1 = r[(r.visit != "T0") & (r.present == 1)]
    plain = t1[~t1.pid.isin(SPACING_FIX)]
    assert np.allclose(plain.scale, 0.5)                                          # 0.5 mm -> 1.0 mm T0 grid
    fixed = t1[t1.pid.isin(SPACING_FIX)]
    assert np.allclose(fixed.scale, [0.5 / true_spacing(p, 1.0) for p in fixed.pid])   # corrected T0 spacing
    assert (r.dropped == "clamped").sum() == 1


def test_test_labels_unused_and_concat(data):
    a = run(data, "a", "--fusion", "concat", "--feature-sets", "longitudinal")
    coh = pd.read_csv(data / "cohort.csv")
    t = coh.split == "test"
    coh.loc[t, "pCR"] = 1 - coh.loc[t, "pCR"]
    coh.to_csv(data / "cohort.csv", index=False)
    b = run(data, "b", "--fusion", "concat", "--feature-sets", "longitudinal")
    pa, pb = (pd.read_csv(x / "longitudinal" / "predictions.csv") for x in (a, b))
    np.testing.assert_allclose(pa.p_teacher, pb.p_teacher, atol=1e-6)


def test_visit_roi_resample():
    x = np.arange(2 * 20 * 20, dtype=np.float32).reshape(2, 20, 20)
    r, pad = step04c.visit_roi(x, 10, 10, 0.5, 8)
    assert r.shape == (2, 8, 8) and pad == 0 and r.min() >= 0 and r.max() <= 1
    r, pad = step04c.visit_roi(x, 10, 10, 0.25, 8)                                # 5 px image -> padded
    assert pad > 0.5


def test_t0_only_ignores_later_visits(data):
    """Changing every T1-T3 tensor and T1-T3 kinetic value leaves the t0_only teacher unchanged."""
    from test_kinetic_features import run04b
    run04b(data)
    kin = data / "res" / "04b_kinetic_features" / "default" / "kinetic_features.csv"
    a = run(data, "a", "--feature-sets", "t0_only", "--kinetic", str(kin))
    for f in (data / "tens").glob("*_T[123].npy"):
        np.save(f, np.load(f)[::-1].copy() * 3)
    k = pd.read_csv(kin)
    later = [c for c in k if c.endswith(("_T1", "_T2", "_T3")) and not c.startswith("missing_")]
    k[later] = k[later] * 2 + 1
    k.to_csv(kin, index=False)
    b = run(data, "b", "--feature-sets", "t0_only", "--kinetic", str(kin))
    pa, pb = (pd.read_csv(x / "t0_only" / "predictions.csv") for x in (a, b))
    np.testing.assert_allclose(pa.p_teacher, pb.p_teacher, atol=1e-6)
