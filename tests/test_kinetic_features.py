"""Step 04b (kinetic features) and the full_kin ablation of step 04."""
import importlib.util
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


step04b = _load("step04b", "04b_kinetic_features.py")
step04 = _load("step04", "04_train_teacher.py")
from test_train_teacher import make_fake_teacher_data, run  # noqa: E402


def test_kinetics_values():
    x = np.zeros((9, 4, 4), np.float32)
    x[3], x[4], x[5] = 100, 250, 200
    m = np.zeros((4, 4), np.uint8)
    m[1:3, 1:3] = 1
    k = step04b.kinetics(x, m)
    assert k["PE"] == pytest.approx(1.5) and k["LE"] == pytest.approx(1.0) and k["SER"] == pytest.approx(1.5)
    assert np.isnan(step04b.kinetics(x, np.zeros_like(m))["PE"])
    x[5] = 100                                                      # no late enhancement -> SER undefined
    assert np.isnan(step04b.kinetics(x, m)["SER"])
    x[5] = 100.2                                                    # denominator just above the guard: clipped
    assert step04b.kinetics(x, m)["SER"] == step04b.SER_MAX
    x[5] = 50                                                       # late below pre: negative ratio -> 0
    assert step04b.kinetics(x, m)["SER"] == step04b.SER_MIN


def _visit_data(root):
    """Tensors + 02d / 02e masks for the fake teacher data (index rows already there)."""
    rng = np.random.default_rng(1)
    idx = pd.read_csv(root / "tens" / "tensors_index.csv")
    idx["slice_rule"], idx["phase_source"], idx["z_center"] = "mask_midpoint", "metadata", 0
    idx.to_csv(root / "tens" / "tensors_index.csv", index=False)
    (root / "m0").mkdir()
    (root / "vm").mkdir()
    rows = []
    for r in idx.itertuples():
        x = rng.random((9, 8, 8)).astype(np.float32) * 50 + 100
        x[4] += 80
        x[5] += 60
        np.save(root / "tens" / f"{r.pid}_{r.visit}.npy", x)
        m = np.zeros((8, 8), np.uint8)
        m[2:6, 2:6] = 1
        if r.visit == "T0":
            np.save(root / "m0" / f"{r.pid}_T0_mask.npy", m)
        else:
            empty = len(rows) == 0
            np.save(root / "vm" / f"{r.pid}_{r.visit}_mask.npy", m * (not empty))
            rows.append(dict(pid=r.pid, visit=r.visit, voi_fallback=int(empty), clamped=int(len(rows) == 1),
                             z_center=0, status="ok"))
    pd.DataFrame(rows).to_csv(root / "vm" / "visit_masks.csv", index=False)
    pd.DataFrame(dict(pid=idx[idx.visit == "T0"].pid, status="ok")).to_csv(root / "m0" / "masks_index.csv",
                                                                         index=False)
    return pd.DataFrame(rows)


def run04b(root, *extra):
    return step04b.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"), "--t0-masks",
                         str(root / "m0"), "--visit-masks", str(root / "vm"), "--results", str(root / "res"), *extra])


def test_kinetic_cli_and_full_kin(tmp_path, capsys):
    make_fake_teacher_data(tmp_path)
    vm = _visit_data(tmp_path)
    df = run04b(tmp_path)
    first = vm.iloc[0]
    r = df.set_index("pid").loc[first.pid]
    assert r[f"kin_nan_{first.visit}"] == 1 and r[f"voi_fallback_{first.visit}"] == 1
    assert np.isnan(r[f"PE_{first.visit}"])
    assert df.PE_T0.notna().all() and (df.missing_T1 + df.PE_T1.notna() + df.kin_nan_T1 == 1).all()
    np.testing.assert_allclose(df.dPE_T2.dropna(), (df.PE_T2 - df.PE_T0).dropna())
    # 02e failure for a present visit is refused
    pd.read_csv(tmp_path / "vm" / "visit_masks.csv").iloc[1:].to_csv(tmp_path / "vm" / "visit_masks.csv", index=False)
    with pytest.raises(SystemExit, match="no ok 02e mask"):
        run04b(tmp_path, "--run-name", "x")
    # step 04 with --kinetic adds full_kin (ablation)
    out = run(tmp_path, "k", "--kinetic", str(tmp_path / "res" / "04b_kinetic_features" / "default" /
                                             "kinetic_features.csv"))
    c = pd.read_csv(out / "comparison.csv")
    assert "full_kin" in set(c.feature_set) and (c[c.feature_set == "full_kin"].role == "candidate").all()
    coef = pd.read_csv(out / "full_kin" / "coefficients.csv")
    assert {"SER_T0", "dPE_T1", "dLE_T3", "dSER_T2", "clamped_T1", "seg_excluded_T1", "kin_nan_T0",
            "voi_fallback_T2", "ser_nan_T1"} <= set(coef.feature)
    v = pd.read_csv(out / "vs_full.csv")
    assert v.comparable.all()                                                   # only full_kin_cnn train_oof is not
    import json
    rule = json.load(open(out / "config.json"))["teacher_rule"]
    printed = capsys.readouterr().out
    assert "TEACHER RULE" in printed and f"step-05 teacher = {rule['teacher']}" in printed and "95 % CI" in printed
    r = v[(v.feature_set == "full_kin") & (v.split == "train_oof")].iloc[0]
    assert rule["diff_ci_low"] == pytest.approx(r.diff_ci_low)
    assert rule["teacher"] == ("full_kin" if r.diff_ci_low > 0 else "full")
    vv = v.copy()
    vv.loc[(vv.feature_set == "full_kin") & (vv.split == "train_oof"), ["diff_ci_low", "diff_ci_high"]] = [0.01, 0.2]
    assert step04.teacher_rule(vv)["teacher"] == "full_kin"
    vv.loc[(vv.feature_set == "full_kin") & (vv.split == "train_oof"), "diff_ci_low"] = 0.0      # strictly above 0
    assert step04.teacher_rule(vv)["teacher"] == "full"
    assert step04.teacher_rule(v[v.feature_set != "full_kin"]) is None
    assert set(v.feature_set) == {"clinical", "clinical_emb", "clinical_ftv", "full_kin"}
    assert set(v.split) == {"train_oof", "val"} and v.delong_p.between(0, 1).all()
    np.testing.assert_allclose(v["diff"], v.auroc - v.auroc_full)
    assert (c.p_mean.between(0, 1)).all()


def test_seg_excluded_visit_is_absent_for_kinetics(tmp_path):
    make_fake_teacher_data(tmp_path)
    vm = _visit_data(tmp_path)
    v = pd.read_csv(tmp_path / "vm" / "visit_masks.csv")
    i = 2
    v.loc[i, "status"] = "excluded: transposed SEG: orientation check failed"
    os.remove(tmp_path / "vm" / f"{v.pid[i]}_{v.visit[i]}_mask.npy")
    v.to_csv(tmp_path / "vm" / "visit_masks.csv", index=False)
    df = run04b(tmp_path).set_index("pid")            # not refused: excluded is not a missing 02e mask
    r = df.loc[v.pid[i]]
    assert r[f"seg_excluded_{v.visit[i]}"] == 1 and r[f"kin_nan_{v.visit[i]}"] == 1
    assert np.isnan(r[f"PE_{v.visit[i]}"]) and r[f"missing_{v.visit[i]}"] == 0     # FTV presence unchanged
    assert df[[c for c in df if c.startswith("seg_excluded_")]].to_numpy().sum() == 1
