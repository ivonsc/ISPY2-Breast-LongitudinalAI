"""Tests for scripts/05_train_student.py on tiny synthetic tensors (CPU, a few epochs)."""
import functools
import importlib.util
import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

_spec = importlib.util.spec_from_file_location(
    "step05", os.path.join(os.path.dirname(__file__), "..", "scripts", "05_train_student.py"))
step05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step05)
step05.bootstrap_ci = functools.partial(step05.bootstrap_ci, n_boot=50)       # fast tests


def make_fake_student_data(root, n=(40, 20, 20), seed=0, hw=16):
    rng = np.random.default_rng(seed)
    N = sum(n)
    pid = [f"ISPY2-{i:06d}" for i in range(N)]
    split = np.repeat(["train", "val", "test"], n)
    y = np.tile([0, 1], N // 2 + 1)[:N]
    rc = np.random.default_rng(seed + 100)        # own stream: the image tensors stay as before
    coh = pd.DataFrame(dict(pid=pid, cohort="ISPY2", split=split, pCR=y, age=rc.normal(50, 10, N),
                            menopause=rc.integers(0, 2, N).astype(float), tum_vol=rc.lognormal(3, 1, N),
                            HR=rc.integers(0, 2, N).astype(float), HER2=rc.integers(0, 2, N).astype(float),
                            TripleNeg=rc.integers(0, 2, N).astype(float)))
    coh.loc[[1, 5], "menopause"] = np.nan                               # imputed with the train mode
    coh.loc[N - 1, "HR"] = np.nan                                       # a test patient: train median
    pd.concat([coh, pd.DataFrame([dict(pid="ISPY1-1", cohort="ISPY1", split="external", pCR=1)])]).to_csv(
        root / "cohort.csv", index=False)
    tens = root / "tens"
    tens.mkdir()
    for p, yi in zip(pid, y):
        x = rng.random((9, hw, hw)).astype(np.float32) * 100
        x[:, 4:12, 4:12] += 200 * yi                                # bright blob -> pCR
        np.save(tens / f"{p}_T0.npy", x)
    pd.DataFrame(dict(pid=pid, visit="T0", source="breastdcedl", status="ok")).to_csv(
        tens / "tensors_index.csv", index=False)
    t = root / "teacher"
    (t / "full").mkdir(parents=True)
    tr = coh[coh.split == "train"]
    pd.DataFrame(dict(pid=tr.pid, fold=np.arange(len(tr)) % 5,
                      p_teacher=np.clip(0.3 + 0.4 * tr.pCR + rng.normal(0, .1, len(tr)), 0, 1))).to_csv(
        t / "full" / "targets_train.csv", index=False)
    (t / "config.json").write_text(json.dumps(dict(allow_incomplete=False, stream_problems=[],
                                                    feature_sets=dict(full=dict(selected_C=1.0, oof_fold_C=[1.0] * 5)))))


def run(root, name, *extra):
    step05.main(["--cohort", str(root / "cohort.csv"), "--tensors", str(root / "tens"),
                 "--teacher", str(root / "teacher"), "--results", str(root / "res"), "--run-name", name,
                 "--lambdas", "0", "0.5", "1", "--seeds", "0", "1", "--max-epochs", "3", "--patience", "2",
                 "--device", "cpu", "--arch", "cbmscnn", *extra])
    return root / "res" / "05_train_student" / name


@pytest.fixture
def data(tmp_path):
    make_fake_student_data(tmp_path)
    return tmp_path


def test_outputs_and_no_test_labels(data):
    out = run(data, "a")
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 6 and runs.best_epoch.between(0, 2).all()
    p = pd.read_csv(out / "predictions.csv")
    assert "pCR" not in p and p.p_student.between(0, 1).all()
    assert p.split.value_counts().to_dict() == {"val": 20 * 6, "test": 20 * 6}
    e = pd.read_csv(out / "predictions_ensemble.csv")
    assert len(e) == 40 * 3
    g = p.groupby(["pid", "lam"]).p_student.mean().rename("m").reset_index().merge(e, on=["pid", "lam"])
    assert np.allclose(g.m, g.p_student)
    s = pd.read_csv(out / "lambda_summary.csv")
    assert list(s.lam) == [0, 0.5, 1] and s.selected.sum() == 1
    m = pd.read_csv(out / "metrics_selected.csv")
    assert list(m.split) == ["val"] and m.lam[0] == float(s.lam[s.selected].iloc[0])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["selected_lambda"] == m.lam[0] and len(os.listdir(out / "weights")) == 6
    h = pd.read_csv(out / "history.csv")
    assert (h[h.lam == 0].train_kd == 0).all() and (h[h.lam == 1].train_bce == 0).all()


def test_reproducible_and_existing_run_refused(data):
    a = pd.read_csv(run(data, "a") / "predictions.csv")
    b = pd.read_csv(run(data, "b") / "predictions.csv")
    assert np.allclose(a.p_student, b.p_student, atol=1e-6)
    with pytest.raises(SystemExit):
        run(data, "a")


def test_test_labels_never_read(data):
    coh = pd.read_csv(data / "cohort.csv")
    coh.loc[coh.split == "test", "pCR"] = 1 - coh.loc[coh.split == "test", "pCR"]
    coh.to_csv(data / "cohort.csv", index=False)
    a = pd.read_csv(run(data, "flipped") / "predictions.csv")
    coh.loc[coh.split == "test", "pCR"] = np.nan
    coh.to_csv(data / "cohort.csv", index=False)
    b = pd.read_csv(run(data, "nan") / "predictions.csv")
    assert np.allclose(a.p_student, b.p_student, atol=1e-6)


def test_teacher_guards(data):
    cfg = json.loads((data / "teacher" / "config.json").read_text())
    (data / "teacher" / "config.json").write_text(json.dumps(dict(cfg, allow_incomplete=True)))
    with pytest.raises(SystemExit, match="allow-incomplete"):
        run(data, "x")
    (data / "teacher" / "config.json").write_text(json.dumps(dict(cfg, feature_sets=dict(full=dict(selected_C=1.0)))))
    with pytest.raises(SystemExit, match="nested-CV"):                # old step-04 run (C on val AUROC)
        run(data, "old")
    (data / "teacher" / "config.json").write_text(json.dumps(cfg))
    t = pd.read_csv(data / "teacher" / "full" / "targets_train.csv")
    t.iloc[1:].to_csv(data / "teacher" / "full" / "targets_train.csv", index=False)
    with pytest.raises(SystemExit, match="missing"):
        run(data, "y")


def test_missing_tensor_refused(data):
    os.remove(data / "tens" / "ISPY2-000050_T0.npy")
    with pytest.raises(SystemExit, match="without an ok T0"):
        run(data, "z")


def test_distill_loss():
    logit = torch.tensor([0.0, 2.0])
    y = torch.tensor([0.0, 1.0])
    pt = torch.tensor([0.5, 0.9])
    l0, bce, kd = step05.distill_loss(logit, y, pt, 0.0)
    assert kd == 0 and torch.isclose(l0, bce)
    l1, bce1, kd1 = step05.distill_loss(logit, y, pt, 1.0)
    assert bce1 == 0 and torch.isclose(l1, kd1)
    lh, b, k = step05.distill_loss(logit, y, pt, 0.5)
    assert torch.isclose(lh, 0.5 * b + 0.5 * k)
    # KD is minimised (gradient 0) when the student equals the teacher
    z = torch.logit(pt).clone().requires_grad_(True)
    step05.distill_loss(z, y, pt, 1.0)[0].backward()
    assert torch.allclose(z.grad, torch.zeros(2), atol=1e-6)
    zt = torch.logit(pt).clone().requires_grad_(True)
    step05.distill_loss(zt, y, pt, 1.0, temperature=2.0)[0].backward()
    assert torch.allclose(zt.grad, torch.zeros(2), atol=1e-6)


def test_teacher_prior_shift(data):
    p = np.array([0.5, 0.2, 0.9])
    q = step05.prior_shift(p, n_pos=1, n_neg=3)
    assert q[0] == pytest.approx(0.25)                              # 50 % -> the prior 1 / 4
    assert np.all(np.diff(np.argsort(q)) == np.diff(np.argsort(p)))  # ranking kept
    cfg = json.loads((run(data, "s") / "config.json").read_text())
    assert cfg["teacher_prior"] == "shift" and cfg["prior_shift_logit"] == pytest.approx(0.0)  # 20/20 fake train
    cfg = json.loads((run(data, "n", "--teacher-prior", "none") / "config.json").read_text())
    assert cfg["p_teacher_mean_used"] == pytest.approx(cfg["p_teacher_mean_raw"])


def test_epoch_log_stop_on_loss_min_epochs_and_reference(data):
    import torch
    from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN
    torch.manual_seed(0)
    torch.save(A1_MRI_CNN(in_ch=9).state_dict(), data / "w.pt")
    out = step05.main(["--cohort", str(data / "cohort.csv"), "--tensors", str(data / "tens"),
                       "--teacher", str(data / "teacher"), "--results", str(data / "res"), "--run-name", "diag",
                       "--lambdas", "0", "--seeds", "0", "--max-epochs", "6", "--patience", "1", "--min-epochs", "4",
                       "--stop-metric", "loss", "--reference-weights", str(data / "w.pt"),
                       "--init", "cbms", "--weights", str(data / "w.pt"), "--device", "cpu", "--arch", "cbmscnn"])
    d = data / "res" / "05_train_student" / "diag"
    h = pd.read_csv(d / "history.csv")
    for c in ("train_eval_bce", "train_auroc", "train_p_sd", "val_bce", "val_auroc", "val_p_sd"):
        assert h[c].notna().all()
    assert len(h) >= 4                                              # no stop before --min-epochs
    r = pd.read_csv(d / "runs.csv").iloc[0]
    assert r.best_epoch == h.val_bce.idxmin()                       # best epoch by val loss
    assert r.best_val_auroc == pytest.approx(h.val_auroc[r.best_epoch])
    ref = pd.read_csv(d / "reference.csv")
    assert ref.val_auroc.between(0, 1).all()




def _fake_masks(root):
    coh = pd.read_csv(root / "cohort.csv").query("cohort == 'ISPY2'")
    (root / "m").mkdir()
    rows = []
    for p in coh.pid:
        m = np.zeros((16, 16), np.uint8)
        m[5:11, 5:11] = 1
        np.save(root / "m" / f"{p}_T0_mask.npy", m)
        rows.append(dict(pid=p, status="ok", tensor_match=True, cy=7.5, cx=7.5, roi_fallback=int(p.endswith("1"))))
    pd.DataFrame(rows).to_csv(root / "m" / "masks_index.csv", index=False)


def test_resnet18_student_fixed_schedule(data, capsys):
    _fake_masks(data)
    out = run(data, "rn", "--arch", "resnet18", "--recipe", "reg_strong", "--roi-size", "8", "--masks",
              str(data / "m"), "--reg-epochs", "2", "--resnet-weights", "none", "--lambdas", "0", "1")
    r = pd.read_csv(out / "runs.csv")
    assert len(r) == 4 and (r.best_epoch == 1).all() and (r.epochs_run == 2).all()     # last epoch, no early stop
    h = pd.read_csv(out / "history.csv")
    assert (h[h.lam == 0].train_kd == 0).all() and (h[h.lam == 1].train_bce == 0).all()
    assert h.lr.min() > 0 and "frozen" in h
    last = h.groupby(["lam", "seed"]).val_auroc.last().reset_index()
    np.testing.assert_allclose(r.sort_values(["lam", "seed"]).best_val_auroc, last.sort_values(["lam", "seed"]).val_auroc)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["arch"] == "resnet18" and cfg["recipe"] == "reg_strong" and cfg["batch_size"] == 16
    assert cfg["recipe_params"]["jitter"] == 8 and "masks_index" in cfg["md5"]
    assert "roi_fallback=1" in capsys.readouterr().out
    p = pd.read_csv(out / "predictions.csv")
    assert set(p.split) == {"val", "test"} and p.p_student.between(0, 1).all()


def test_multimodal_student(data, capsys):
    _fake_masks(data)
    out = run(data, "mm", "--arch", "resnet18", "--recipe", "reg_short", "--roi-size", "8", "--masks",
              str(data / "m"), "--reg-epochs", "2", "--resnet-weights", "none", "--lambdas", "0", "0.5")
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["student_inputs"] == "image_clinical" and cfg["clinical_columns"] == step05.CLIN
    pre = joblib.load(out / "clinical_preprocessor.joblib")
    coh = pd.read_csv(data / "cohort.csv")
    tr = coh[(coh.cohort == "ISPY2") & (coh.split == "train")]
    assert cfg["clinical_imputer"]["menopause"] == tr.menopause.mode().iloc[0]           # train only
    assert np.isclose(cfg["clinical_imputer"]["age"], tr.age.median())
    z = pre.transform(tr[step05.CLIN])
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-9)                                  # scaler fitted on train
    sd = torch.load(out / "weights" / "lambda0_seed0.pt", weights_only=True)
    assert sd["img_fc.weight"].shape == (1, 512) and sd["clin_fc.weight"].shape == (1, 6)
    h = pd.read_csv(out / "history.csv")
    assert h.clin_w_norm.notna().all()
    # clinical head starts from a train LR (train prior, no class weight)
    from sklearn.linear_model import LogisticRegression
    lr0 = LogisticRegression(max_iter=5000).fit(pre.transform(tr[step05.CLIN]), tr.pCR.astype(int))
    np.testing.assert_allclose(cfg["clin_init_coef"], lr0.coef_[0], rtol=1e-4, atol=1e-6)
    assert cfg["clin_init"] == "lr" and cfg["clin_lr"] == 1e-3
    m = step05.ResNet18Clin(9, 6, pretrained=False)
    m.load_state_dict(sd)
    assert m.img_fc.weight.abs().sum() > 0                          # the image branch did train from zero
    p = pd.read_csv(out / "predictions.csv")
    assert p.p_student.notna().all() and len(p) == 2 * 2 * 40


def test_clinical_weights_learn():
    """With the recipe lr 1e-4 alone the clinical weights barely move; with --clin-lr they learn a strong signal."""
    torch.manual_seed(0)
    n = 160
    clin = torch.randn(n, 6)
    y = (clin[:, 0] + 0.3 * torch.randn(n) > 0).float()
    x = torch.rand(n, 9, 8, 8)
    out = {}
    for clin_lr in (1e-4, 1e-2):
        torch.manual_seed(0)
        m = step05.ResNet18Clin(9, 6, pretrained=False, dropout=0.5)
        w0 = m.clin_fc.weight[0, 0].item()
        rest = [q for k, q in m.named_parameters() if not k.startswith("clin_fc.")]
        opt = torch.optim.AdamW([dict(params=rest, lr=1e-4), dict(params=m.clin_fc.parameters(), lr=clin_lr)])
        for _ in range(20):
            for i in range(0, n, 16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    m(x[i:i + 16], clin[i:i + 16]).view(-1), y[i:i + 16])
                opt.zero_grad()
                loss.backward()
                opt.step()
        out[clin_lr] = m.clin_fc.weight[0, 0].item() - w0
    assert abs(out[1e-4]) < 0.05 and out[1e-2] > 20 * abs(out[1e-4])


def test_clin_matches_step04():
    spec = importlib.util.spec_from_file_location(
        "step04", os.path.join(os.path.dirname(__file__), "..", "scripts", "04_train_teacher.py"))
    s4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s4)
    assert step05.CLIN == s4.CLIN


def test_image_only_option_and_cbmscnn_guard(data):
    _fake_masks(data)
    out = run(data, "img", "--arch", "resnet18", "--recipe", "reg_short", "--roi-size", "8", "--masks",
              str(data / "m"), "--reg-epochs", "1", "--resnet-weights", "none", "--lambdas", "0",
              "--student-inputs", "image")
    assert not (out / "clinical_preprocessor.joblib").exists()
    assert json.loads((out / "config.json").read_text())["student_inputs"] == "image"
    with pytest.raises(SystemExit, match="image only"):
        run(data, "cb", "--student-inputs", "image_clinical")


def test_resnet18_needs_recipe_and_masks(data):
    with pytest.raises(SystemExit, match="--recipe and --masks"):
        run(data, "x", "--arch", "resnet18")
