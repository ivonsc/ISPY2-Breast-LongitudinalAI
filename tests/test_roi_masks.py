"""Tests for ispy2pcr.data.roi and scripts/02d_t0_masks.py (fake BreastDCEDL crop)."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import make_fake_idc  # noqa: E402
from ispy2pcr.data.roi import centroid, crop_roi, roi_window  # noqa: E402


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", "scripts", file))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


step02c, step02d = _load("step02c", "02c_tensors_breastdcedl.py"), _load("step02d", "02d_t0_masks.py")


def test_roi_window_centre_and_borders():
    assert roi_window(128, 128, 256, 256, 96) == (80, 80)
    assert roi_window(5, 250, 256, 256, 96) == (0, 160)             # clamped inside the image
    x = np.arange(2 * 256 * 256, dtype=np.float32).reshape(2, 256, 256)
    r = crop_roi(x, 100.4, 60.6, 96)
    assert r.shape == (2, 96, 96) and r[0, 0, 0] == x[0, 52, 13]
    small = np.ones((1, 50, 60), np.float32)
    small[0, 0, 0] = -3
    p = crop_roi(small, 25, 30, 96)                                 # image smaller than the window: padded
    assert p.shape == (1, 96, 96) and p[0, 95, 95] == -3 and p[0, 1, 1] == 1
    m = np.zeros((10, 10), bool)
    m[2:4, 6:9] = True
    assert centroid(m) == (2.5, 7.0)
    with pytest.raises(ValueError):
        centroid(np.zeros((3, 3), bool))


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("fake"))
    make_fake_idc.main(root)
    return root


def test_02d_masks_match_their_tensors(src, tmp_path):
    meta = os.path.join(src, "fake_meta.csv")
    assert step02c.main(["--crop", src, "--out", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
                         "--results", str(tmp_path / "r"), "--no-qc"]) == 0
    args = ["--crop", src, "--tensors", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
            "--results", str(tmp_path / "r")]
    assert step02d.main(args + ["--out", str(tmp_path / "m")]) == 0
    mi = pd.read_csv(tmp_path / "m" / "masks_index.csv")
    assert (mi.status == "ok").all() and mi.tensor_match.all()
    r = mi.iloc[0]
    m = np.load(tmp_path / "m" / f"{r.pid}_T0_mask.npy")
    x = np.load(tmp_path / "t" / f"{r.pid}_T0.npy")
    assert m.dtype == np.uint8 and m.shape == x.shape[1:] and m.sum() == r.area_px > 0
    assert m[int(round(r.cy)), int(round(r.cx))] == 1 or r.y_min <= r.cy <= r.y_max
    # a tensor that is not the one rebuilt from the crop is reported (mask would not belong to it)
    np.save(tmp_path / "t" / f"{r.pid}_T0.npy", x[::-1].copy())
    assert step02d.main(args + ["--out", str(tmp_path / "m2"), "--run-name", "b"]) == 1
    assert not pd.read_csv(tmp_path / "m2" / "masks_index.csv").tensor_match.iloc[0]
    with pytest.raises(SystemExit, match="must not be the tensor folder"):
        step02d.main(args + ["--out", str(tmp_path / "t")])


def test_02d_empty_central_slice_uses_crop_centre(tmp_path, capsys):
    """Mask discontinuous in z, midpoint in a gap: kept, ROI on the crop centre, roi_fallback=1, exit 0."""
    import nibabel as nib
    from ispy2pcr.data.breastdcedl import index_crop
    src = str(tmp_path / "fake")
    make_fake_idc.main(src)
    meta = os.path.join(src, "fake_meta.csv")
    assert step02c.main(["--crop", src, "--out", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
                         "--results", str(tmp_path / "r"), "--no-qc"]) == 0
    entry = index_crop(src)["FAKE-0"]
    img = nib.load(entry["mask"])
    m = np.asarray(img.dataobj).copy()
    zs = np.where(m.any(axis=(1, 2)))[0]
    zc = (zs.min() + zs.max()) // 2
    m[zc - 2:zc + 3] = 0                                            # gap around the midpoint, extremes kept
    nib.save(nib.Nifti1Image(m, img.affine), entry["mask"])
    rc = step02d.main(["--crop", src, "--tensors", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
                       "--results", str(tmp_path / "r"), "--out", str(tmp_path / "m"), "--roi-sizes", "8", "96"])
    assert rc == 0
    r = pd.read_csv(tmp_path / "m" / "masks_index.csv").iloc[0]
    assert r.status == "ok" and r.tensor_match and r.roi_fallback == 1 and r.roi_centre == "crop_centre"
    assert (r.cy, r.cx) == ((r.h - 1) / 2, (r.w - 1) / 2) and r.area_px == 0
    assert np.load(tmp_path / "m" / "FAKE-0_T0_mask.npy").sum() == 0
    s = pd.read_csv(tmp_path / "r" / "02d_t0_masks" / "default" / "summary.csv").iloc[0]
    assert s.roi_fallback == 1 and s.roi_fallback_pids == "FAKE-0" and s.failed == 0
    assert "WARNING: FAKE-0: empty mask on the central slice" in capsys.readouterr().out


def test_02d_counts_bboxes_larger_than_the_window(src, tmp_path, capsys):
    meta = os.path.join(src, "fake_meta.csv")
    assert step02c.main(["--crop", src, "--out", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
                         "--results", str(tmp_path / "r"), "--no-qc"]) == 0
    assert step02d.main(["--crop", src, "--tensors", str(tmp_path / "t"), "--meta", meta, "--workers", "1",
                         "--results", str(tmp_path / "r"), "--out", str(tmp_path / "m"),
                         "--roi-sizes", "1", "1000"]) == 0
    r = pd.read_csv(tmp_path / "m" / "masks_index.csv").iloc[0]
    assert r.roi_fallback == 0 and r.bbox_h == r.y_max - r.y_min + 1
    s = pd.read_csv(tmp_path / "r" / "02d_t0_masks" / "default" / "summary.csv").iloc[0]
    assert s.bbox_gt_1 == 1 and s.bbox_gt_1000 == 0
    assert "bbox larger than 1 px" in capsys.readouterr().out
