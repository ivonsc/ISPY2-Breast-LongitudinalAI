"""Tests for scripts/03_extract_embeddings.py on fake tensors and random CNN weights."""
import importlib.util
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

_spec = importlib.util.spec_from_file_location("step03", os.path.join(ROOT, "scripts", "03_extract_embeddings.py"))
step03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step03)

COLS = [f"img_{i}" for i in range(256)]


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    model = A1_MRI_CNN(in_ch=9)
    wpath = tmp_path / "weights.pt"
    torch.save(model.state_dict(), wpath)
    tens = tmp_path / "tensors"
    tens.mkdir()
    rng = np.random.default_rng(0)
    for pid in ["P-001", "P-002", "ACRIN-6698-X"]:
        for v in ["T0", "T1", "T3"]:
            np.save(tens / f"{pid}_{v}.npy", (rng.random((9, 32, 32)) * 1000).astype(np.float32))
    (tens / "tensors_index.csv").write_text("not a tensor\n")
    (tens / "notes.npy.bak").write_text("ignored\n")
    return model, wpath, tens, tmp_path


def _reference(model, path):
    """CBMS B1 pipeline written independently: per-channel min-max (eps 1e-6) -> features -> gap."""
    x = torch.from_numpy(np.load(path).astype(np.float32))
    mn = x.amin(dim=(1, 2), keepdim=True)
    mx = x.amax(dim=(1, 2), keepdim=True)
    x = (x - mn) / (mx - mn + 1e-6)
    with torch.no_grad():
        return model.eval().forward_features(x[None])[0].numpy()


def test_outputs_and_values(setup):
    model, wpath, tens, tmp = setup
    res = tmp / "results"
    per = step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                       "--results", str(res), "--run-name", "t", "--batch-size", "2"])
    out = res / "03_embeddings" / "t"
    assert sorted(os.listdir(out)) == ["config.json", "embeddings_T0.csv", "embeddings_T1.csv", "embeddings_T3.csv"]
    for v in ["T0", "T1", "T3"]:
        df = pd.read_csv(out / f"embeddings_{v}.csv")
        assert list(df.columns) == ["pid", "visit"] + COLS
        assert len(df) == 3 and (df.visit == v).all()
        for _, r in df.iterrows():
            ref = _reference(model, tens / f"{r.pid}_{v}.npy")
            np.testing.assert_allclose(r[COLS].to_numpy(float), ref, rtol=1e-5, atol=1e-6)
    assert set(per) == {"T0", "T1", "T3"}


def test_batch_size_does_not_change_embeddings(setup):
    _, wpath, tens, tmp = setup
    a = step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                     "--results", str(tmp / "a"), "--batch-size", "1", "--visits", "T0"])["T0"]
    b = step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                     "--results", str(tmp / "b"), "--batch-size", "64", "--visits", "T0"])["T0"]
    np.testing.assert_allclose(a[COLS].to_numpy(float), b[COLS].to_numpy(float), rtol=1e-5, atol=1e-6)


def test_validation_against_reference_csv(setup):
    model, wpath, tens, tmp = setup
    ref = pd.DataFrame([_reference(model, tens / "ACRIN-6698-X_T0.npy")], columns=COLS)
    ref["pid"] = "ACRIN-6698-X"
    other = ref.copy()
    other["pid"] = "P-999"
    ref_csv = tmp / "mri_embeddings_test.csv"
    pd.concat([ref, other]).to_csv(ref_csv, index=False)
    step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                 "--results", str(tmp / "r"), "--run-name", "v",
                 "--validate-csv", str(ref_csv), "--validate-pids", "ACRIN-6698-X"])
    val = pd.read_csv(tmp / "r" / "03_embeddings" / "v" / "validation.csv")
    assert len(val) == 1 and val.status[0] == "ok"
    assert val.pearson_r[0] > 0.999999 and val.max_abs_diff[0] < 1e-5


def test_strict_state_dict(tmp_path):
    bad = A1_MRI_CNN(in_ch=3).state_dict()     # wrong in_ch -> shape mismatch
    p = tmp_path / "bad.pt"
    torch.save(bad, p)
    with pytest.raises(RuntimeError):
        step03.load_cbms_cnn(p, torch.device("cpu"))


def test_full_pickled_model_rejected(tmp_path):
    p = tmp_path / "full.pth"
    torch.save(A1_MRI_CNN(in_ch=9), p)
    with pytest.raises(Exception):
        step03.load_cbms_cnn(p, torch.device("cpu"))


def test_cuda_request_without_cuda():
    if torch.cuda.is_available():
        assert step03.resolve_device("cuda").type == "cuda"
    else:
        with pytest.raises(RuntimeError):
            step03.resolve_device("cuda")
    assert step03.resolve_device("cpu").type == "cpu"


def test_wrong_shape_fails(tmp_path):
    p = tmp_path / "X_T0.npy"
    np.save(p, np.zeros((3, 16, 16), np.float32))
    with pytest.raises(ValueError, match="expected"):
        step03.embed(A1_MRI_CNN(in_ch=9).eval(), [str(p)], torch.device("cpu"))


def test_constant_channel_no_nan(tmp_path):
    x = np.random.default_rng(1).random((9, 16, 16)).astype(np.float32)
    x[4] = 7.0                                   # constant channel -> 0 after min-max, no NaN
    p = tmp_path / "X_T0.npy"
    np.save(p, x)
    e = step03.embed(A1_MRI_CNN(in_ch=9).eval(), [str(p)], torch.device("cpu"))
    assert e.shape == (1, 256) and np.isfinite(e).all()


def test_validate_all_pids(setup):
    model, wpath, tens, tmp = setup
    rows = []
    for pid in ["P-001", "P-002", "NOT-OURS"]:
        src = pid if pid != "NOT-OURS" else "P-001"
        rows.append(list(_reference(model, tens / f"{src}_T0.npy")) + [pid])
    ref_csv = tmp / "ref.csv"
    pd.DataFrame(rows, columns=COLS + ["pid"]).to_csv(ref_csv, index=False)
    step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                 "--results", str(tmp / "r"), "--run-name", "all",
                 "--validate-csv", str(ref_csv), "--validate-pids", "all"])
    val = pd.read_csv(tmp / "r" / "03_embeddings" / "all" / "validation.csv")
    assert sorted(val.pid) == ["P-001", "P-002"] and (val.max_abs_diff < 1e-5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cpu_gpu_agree(setup):
    _, wpath, tens, tmp = setup
    a = step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cpu",
                     "--results", str(tmp / "c"), "--visits", "T0"])["T0"]
    b = step03.main(["--tensors", str(tens), "--weights", str(wpath), "--device", "cuda",
                     "--results", str(tmp / "g"), "--visits", "T0"])["T0"]
    np.testing.assert_allclose(a[COLS].to_numpy(float), b[COLS].to_numpy(float), atol=1e-4)
