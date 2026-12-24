"""Tests for scripts/05c_diagnose_recipe.py on tiny synthetic tensors (CPU, no download)."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

HERE = os.path.dirname(__file__)
_s = importlib.util.spec_from_file_location("step05c", os.path.join(HERE, "..", "scripts", "05c_diagnose_recipe.py"))
step05c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(step05c)
_t = importlib.util.spec_from_file_location("t05", os.path.join(HERE, "test_train_student.py"))
t05 = importlib.util.module_from_spec(_t)
_t.loader.exec_module(t05)


@pytest.fixture
def data(tmp_path):
    t05.make_fake_student_data(tmp_path)                             # 9 x 16 x 16, blob at 4:12 for pCR
    coh = pd.read_csv(tmp_path / "cohort.csv").query("cohort == 'ISPY2'")
    (tmp_path / "m").mkdir()
    rows = []
    for p in coh.pid:
        m = np.zeros((16, 16), np.uint8)
        m[5:11, 5:11] = 1
        np.save(tmp_path / "m" / f"{p}_T0_mask.npy", m)
        rows.append(dict(pid=p, status="ok", tensor_match=True, cy=7.5, cx=7.5, roi_fallback=0))
    pd.DataFrame(rows).to_csv(tmp_path / "m" / "masks_index.csv", index=False)
    for p in coh.pid[coh.split == "test"]:                         # test tensors are never read
        os.remove(tmp_path / "tens" / f"{p}_T0.npy")
    return tmp_path


def run(root, name, *extra):
    return step05c.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"),
                         "--masks", str(root / "m"), "--device", "cpu", "--resnet-weights", "none",
                         "--results", str(root / "res"), "--run-name", name, *extra])


def test_checks_and_variants(data):
    rc = run(data, "a", "--checks", "--overfit-epochs", "3", "--overfit-gate", "0", "--overfit-models", "cbmscnn",
             "--variants", "roi8_cbmscnn", "roi8_resnet18_mask", "full_cbmscnn", "--seeds", "0", "1",
             "--epochs", "3", "--min-epochs", "0")
    out = data / "res" / "05c_diagnose_recipe" / "a"
    assert rc == 0
    lab = pd.read_csv(out / "checks_labels.csv")
    assert len(lab) == 5 and lab.file_exists.all() and set(lab.split) == {"train"}
    o = pd.read_csv(out / "overfit_summary.csv")
    assert o.n.iloc[0] == 32 and o.passed.all()
    s = pd.read_csv(out / "summary.csv")
    assert sorted(s.variant) == sorted(["roi8_cbmscnn", "roi8_resnet18_mask", "full_cbmscnn"])
    assert (s.recipe == "base").all() and list(s.rank_last) == [1, 2, 3]
    assert s.ens_val_auroc_last.between(0, 1).all() and (s.n_seeds == 2).all()
    h = pd.read_csv(out / "history.csv")
    for c in ("train_auroc", "train_p_sd", "val_auroc", "val_p_sd"):
        assert h[c].notna().all()
    assert len(h) == 3 * 2 * 3
    lr = h[h.variant == "full_cbmscnn"].groupby("seed").lr.min()
    assert (lr > 0).all()                                           # cosine never reaches 0
    p = pd.read_csv(out / "predictions_val.csv")
    assert set(p.pid) == set(pd.read_csv(data / "cohort.csv").query("split == 'val'").pid)
    assert json.loads((out / "config.json").read_text())["resnet_weights"] == "none"


def test_gate_stops_before_variants(data):
    rc = run(data, "g", "--checks", "--overfit-epochs", "2", "--overfit-gate", "1.01",
             "--variants", "roi8_cbmscnn", "--epochs", "2")                  # neither architecture passes
    out = data / "res" / "05c_diagnose_recipe" / "g"
    assert rc == 2 and (out / "overfit_summary.csv").exists() and not (out / "summary.csv").exists()


def test_inputs_and_variant_names(data):
    assert step05c.parse_variant("roi96_resnet18_mask") == dict(size=96, arch="resnet18", mask=True)
    assert step05c.parse_variant("full_cbmscnn") == dict(size=None, arch="cbmscnn", mask=False)
    with pytest.raises(SystemExit):
        step05c.parse_variant("roi96_vgg")
    x = np.random.default_rng(0).random((2, 9, 16, 16)).astype(np.float32) * 50
    m = np.zeros((2, 16, 16), np.float32)
    m[:, 2:4, 2:4] = 1
    coh = pd.DataFrame(dict(cy=[2.5, 12.0], cx=[2.5, 12.0]))
    t = step05c.make_inputs(x, m, coh, 8, True).numpy()
    assert t.shape == (2, 10, 8, 8)
    assert np.allclose(t[:, :9].min(axis=(2, 3)), 0) and np.allclose(t[:, :9].max(axis=(2, 3)), 1, atol=1e-5)
    assert set(np.unique(t[:, 9])) <= {0.0, 1.0} and t[0, 9].sum() == 4
    with pytest.raises(SystemExit, match="--masks"):
        step05c.main(["--cohort", "x", "--tensors", "y", "--variants", "roi96_cbmscnn"])


def test_gate_needs_only_one_architecture():
    s = pd.DataFrame(dict(model=["cbmscnn", "resnet18"], passed=[False, True]))
    assert step05c.gate_decision(s) == (True, ["cbmscnn"])
    assert step05c.gate_decision(s.assign(passed=[False, False])) == (False, ["cbmscnn", "resnet18"])
    assert step05c.gate_decision(s.assign(passed=[True, True])) == (True, [])


def test_skip_overfit_gate_runs_the_variants(data, capsys):
    rc = run(data, "s", "--checks", "--overfit-epochs", "2", "--overfit-gate", "1.01", "--skip-overfit-gate",
             "--variants", "roi8_cbmscnn", "--seeds", "0", "--epochs", "2", "--min-epochs", "0")
    out = data / "res" / "05c_diagnose_recipe" / "s"
    assert rc == 0 and (out / "summary.csv").exists()
    o = pd.read_csv(out / "overfit_summary.csv")
    assert set(o.model) == {"cbmscnn", "resnet18"} and not o.passed.any()
    assert "not passed by cbmscnn, resnet18 (--skip-overfit-gate)" in capsys.readouterr().out


def test_recipes(data):
    rc = run(data, "r", "--variants", "roi8_resnet18", "--recipes", "base", "reg_short", "reg_strong", "reg_freeze",
             "reg_smooth", "--seeds", "0", "1", "--epochs", "2", "--reg-epochs", "4", "--min-epochs", "0")
    out = data / "res" / "05c_diagnose_recipe" / "r"
    assert rc == 0
    s = pd.read_csv(out / "summary.csv")
    assert set(s.recipe) == set(step05c.RECIPES) and (s.n_seeds == 2).all()
    assert s.set_index("recipe").epochs.to_dict() == dict(base=2, reg_short=4, reg_strong=4, reg_freeze=4, reg_smooth=4)
    # ranking: by ensemble AUROC at the last epoch, ties -> simplest recipe
    key = list(zip(-s.ens_val_auroc_last.round(12), s.recipe.map(step05c.SIMPLICITY.index)))
    assert key == sorted(key) and list(s.rank_last) == list(range(1, 6))
    h = pd.read_csv(out / "history.csv")
    fr = h[h.recipe == "reg_freeze"].groupby("epoch").frozen.first()
    assert fr.tolist() == [True, True, True, False]
    assert not h[h.recipe != "reg_freeze"].frozen.any()


def test_freeze_keeps_early_layers_and_smoothing_targets(data):
    import torch
    torch.manual_seed(0)
    m = step05c.make_model("resnet18", 9, False, dropout=0.5)
    assert isinstance(m.net.fc, torch.nn.Sequential) and m.net.fc[0].p == 0.5
    w0, l4 = m.net.conv1.weight.detach().clone(), m.net.layer4[0].conv1.weight.detach().clone()
    rm = m.net.bn1.running_mean.clone()
    x = torch.rand(8, 9, 16, 16)
    y = np.array([0, 1] * 4)
    rows, *_ = step05c.fit(m, x, y, None, None, None, torch.device("cpu"), 0, 1, 1e-2, 4, augment=False,
                           cosine=False, wd=1e-3, smoothing=0.1, freeze_epochs=1)
    assert torch.equal(m.net.conv1.weight, w0) and torch.equal(m.net.bn1.running_mean, rm)
    assert not torch.equal(m.net.layer4[0].conv1.weight, l4)
    assert all(p.requires_grad for p in m.parameters())             # unfrozen again afterwards


def test_jitter_windows():
    import torch
    rng = np.random.default_rng(0)
    X = rng.random((3, 9, 32, 32)).astype(np.float32)
    coh = pd.DataFrame(dict(cy=[16.0, 2.0, 30.0], cx=[16.0, 29.0, 3.0]))
    base = step05c.make_inputs(X, None, coh, 12, False)
    win, offs = step05c.make_windows(X, None, coh, 12, False, 4)
    assert win.shape == (3, 9, 20, 20)
    for i in range(3):                                              # the un-jittered window is the ROI window
        oy, ox = offs[i]
        np.testing.assert_allclose(step05c.minmax(win[i][:, oy:oy + 12, ox:ox + 12], False), base[i].numpy())
    g = torch.Generator().manual_seed(0)
    b = step05c.jitter_batch(win, offs, torch.arange(3), 12, 4, 0.1, False, g)
    assert b.shape == (3, 9, 12, 12) and b.max() <= 1.1 + 1e-6 and b.min() >= 0
    same = step05c.jitter_batch(win, offs, torch.arange(3), 12, 0, 0.0, False, torch.Generator().manual_seed(1))
    assert same.shape == base.shape                                 # no jitter: only flips / rot90 of the ROI
