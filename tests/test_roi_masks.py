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
