"""Tests for scripts/02c_tensors_breastdcedl.py and src/ispy2pcr/data/breastdcedl.py on a fake crop."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import make_fake_idc  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "step02c", os.path.join(HERE, "..", "scripts", "02c_tensors_breastdcedl.py"))
step02c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step02c)
from ispy2pcr.data.idc_dicom import build_25d  # noqa: E402
from ispy2pcr.data.breastdcedl import index_crop  # noqa: E402
ROOT = os.path.join(HERE, "..")


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("fake"))
    make_fake_idc.main(root)
    return root


def _args(src, tmp, *extra, meta=None):
    return ["--crop", src, "--out", str(tmp / "t"), "--meta", str(meta or os.path.join(src, "fake_meta.csv")),
            "--workers", "1", "--results", str(tmp / "r"), *extra]


def test_crop_tensor_equals_idc_tensor(src, tmp_path):
    """Same patient from the crop and from the DICOM -> the same (9, H, W) tensor and index columns."""
    assert step02c.main(_args(src, tmp_path)) == 0
    x = np.load(tmp_path / "t" / "FAKE-0_T0.npy")
    m = pd.read_csv(os.path.join(src, "manifest.csv"))
    g = m[(m.PatientID == "FAKE-0") & (m.visit == "T0")].set_index("series_type")
    d = {t: os.path.join(src, "FAKE-0", g.loc[t].StudyInstanceUID, f"{mod}_{g.loc[t].SeriesInstanceUID}")
         for t, mod in (("dce", "MR"), ("mask", "SEG"))}
    y, _, _, info = build_25d(d["dce"], d["mask"], phases=(0, 2, 5))
    assert x.dtype == y.dtype == np.float32 and np.array_equal(x, y)
    r = pd.read_csv(tmp_path / "t" / "tensors_index.csv").iloc[0]
    assert set(info) <= set(r.index)
    assert (r.source, r.phase_source, r.slice_rule, r.status) == ("breastdcedl", "breastdcedl", "mask_midpoint", "ok")
    assert r.z_center + make_fake_idc.CROP_Z0 == info["z_center"]
    assert r.ftv_ml == pytest.approx(pd.read_csv(os.path.join(src, "fake_meta.csv")).tum_vol[0] / 1000)
    assert r.ftv_ml == pytest.approx(info["ftv_ml"])                       # mm3 -> ml
    assert (tmp_path / "t" / "qc" / "FAKE-0_T0.png").exists()


def test_small_tumour_keeps_the_cbms_rule(src, tmp_path):
    """No FTV fallback at T0: CBMS always used the mask midpoint."""
    meta = pd.read_csv(os.path.join(src, "fake_meta.csv")).assign(tum_vol=200.0)
    meta.to_csv(tmp_path / "m.csv", index=False)
    assert step02c.main(_args(src, tmp_path, meta=tmp_path / "m.csv")) == 0
    r = pd.read_csv(tmp_path / "t" / "tensors_index.csv").iloc[0]
    assert r.slice_rule == "mask_midpoint" and r.ftv_ml == pytest.approx(0.2)


@pytest.mark.parametrize("change, error", [
    (dict(post_late=6), "crop phases"), (dict(mask_end=2), "midpoint"), (dict(pid="NO-FILES"), "no crop mask")])
def test_mismatch_with_metadata_is_an_error(src, tmp_path, change, error):
    good = pd.read_csv(os.path.join(src, "fake_meta.csv"))
    meta = good.assign(**change)
    if "pid" in change:
        meta = pd.concat([good, meta])
    meta.to_csv(tmp_path / "m.csv", index=False)
    assert step02c.main(_args(src, tmp_path, meta=tmp_path / "m.csv")) == 1
    idx = pd.read_csv(tmp_path / "t" / "tensors_index.csv").set_index("pid")
    pid = meta.pid.iloc[-1]
    assert error in idx.status[pid] and not (tmp_path / "t" / f"{pid}_T0.npy").exists()


def test_resume_and_idc_t0_replaced(src, tmp_path):
    step02c.main(_args(src, tmp_path))
    npy, idx_path = tmp_path / "t" / "FAKE-0_T0.npy", tmp_path / "t" / "tensors_index.csv"
    t0 = os.stat(npy).st_mtime_ns
    step02c.main(_args(src, tmp_path))
    assert os.stat(npy).st_mtime_ns == t0                                  # skipped
    pd.read_csv(idx_path).assign(source="idc").to_csv(idx_path, index=False)
    step02c.main(_args(src, tmp_path))
    assert os.stat(npy).st_mtime_ns != t0
    assert list(pd.read_csv(idx_path).source) == ["breastdcedl"]


# md5 of the fake I-SPY2 tensor (FAKE-0, crop files dce_aqc_0/2/5) built by the code BEFORE the I-SPY1 acq<k> naming
# was added (commit 1fb5ca5, 2026-12-26): the I-SPY2 tensors must not change.
FAKE0_MD5 = "41912e55f7ebbf6126cbec5126be5633"


def _md5(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _spy1_copy(src, tmp, phases=(0, 2, 5)):
    """FAKE-0 renamed as an I-SPY1 patient with the Zenodo ordinal names acq0-2 (folders spt1_dce / spy1_mask)."""
    import shutil
    root = tmp / "BreastDCEDL_spy1"
    (root / "spt1_dce").mkdir(parents=True)
    (root / "spy1_mask").mkdir()
    crop = os.path.join(src, "crop")
    for k, p in enumerate(phases):
        shutil.copy(os.path.join(crop, "crop_min_dce", f"FAKE-0_spy2_vis1_dce_aqc_{p}.nii.gz"),
                    root / "spt1_dce" / f"ISPY1_9001_spy1_vis1_acq{k}.nii.gz")
    shutil.copy(os.path.join(crop, "crop_min_mask", "FAKE-0_spy2_vis1_mask.nii.gz"),
                root / "spy1_mask" / "ISPY1_9001_spy1_vis1_mask.nii.gz")
    (root / "spt1_dce" / "desktop.ini").write_text("")
    meta = pd.read_csv(os.path.join(src, "fake_meta.csv"))
    m1 = meta[meta.pid == "FAKE-0"].assign(pid="ISPY1_9001", dataset="spy1")
    pd.concat([meta, m1]).to_csv(tmp / "meta.csv", index=False)
    return root, tmp / "meta.csv"


def test_ispy2_tensors_unchanged(src, tmp_path):
    assert step02c.main(_args(src, tmp_path, "--no-qc")) == 0
    assert _md5(tmp_path / "t" / "FAKE-0_T0.npy") == FAKE0_MD5
    idx = pd.read_csv(tmp_path / "t" / "tensors_index.csv")
    assert "crop_naming" not in idx and idx.phases_requested.tolist() == ["0,2,5"]
    e = index_crop(src)["FAKE-0"]
    assert set(e) == {"dce", "mask"} and sorted(e["dce"]) == [0, 2, 5]


def test_ispy1_ordinal_acq_names(src, tmp_path):
    """acq<k> = k-th of (pre, post_early, post_late): the renamed copy gives the I-SPY2 tensor bit for bit."""
    root, meta = _spy1_copy(src, tmp_path)
    e = index_crop(str(root), dataset="spy1")["ISPY1_9001"]
    assert sorted(e["acq"]) == [0, 1, 2] and e["dce"] == {}
    out = tmp_path / "t1"
    assert step02c.main(["--crop", str(root), "--out", str(out), "--meta", str(meta), "--dataset", "spy1",
                         "--workers", "1", "--no-qc", "--results", str(tmp_path / "r")]) == 0
    assert _md5(out / "ISPY1_9001_T0.npy") == FAKE0_MD5
    idx = pd.read_csv(out / "tensors_index.csv")
    assert idx.crop_naming.tolist() == ["acq_ordinal"] and idx.phases_requested.tolist() == ["0,2,5"]
    # 02d on the same I-SPY1 copy: a matching mask, pid column present
    import importlib.util
    spec = importlib.util.spec_from_file_location("step02d", os.path.join(ROOT, "scripts", "02d_t0_masks.py"))
    step02d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step02d)
    assert step02d.main(["--crop", str(root), "--tensors", str(out), "--meta", str(meta), "--dataset", "spy1",
                         "--out", str(tmp_path / "m1"), "--workers", "1", "--results", str(tmp_path / "r")]) == 0
    mi = pd.read_csv(tmp_path / "m1" / "masks_index.csv")
    assert mi.pid.tolist() == ["ISPY1_9001"] and mi.status.tolist() == ["ok"] and mi.tensor_match.all()


def test_ispy1_missing_acq_fails_with_pid(src, tmp_path):
    root, meta = _spy1_copy(src, tmp_path)
    os.remove(root / "spt1_dce" / "ISPY1_9001_spy1_vis1_acq2.nii.gz")
    out = tmp_path / "t1"
    assert step02c.main(["--crop", str(root), "--out", str(out), "--meta", str(meta), "--dataset", "spy1",
                         "--workers", "1", "--no-qc", "--results", str(tmp_path / "r")]) == 1
    idx = pd.read_csv(out / "tensors_index.csv")
    assert idx.status.iloc[0].startswith("error") and "acq[0, 1] != acq0, acq1, acq2" in idx.status.iloc[0]
