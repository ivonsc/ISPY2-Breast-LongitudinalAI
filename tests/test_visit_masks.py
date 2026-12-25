"""Step 02e on the fake IDC tree: SEG-only central-slice masks of T1-T3 match the step-02 tensors / index."""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("step02e", os.path.join(ROOT, "scripts", "02e_visit_masks.py"))
step02e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step02e)


def test_visit_masks(tmp_path):
    idc = tmp_path / "idc"
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_fake_idc.py"), str(idc)], check=True,
                   capture_output=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "02_precompute_tensors.py"), "--idc", str(idc),
                    "--out", str(tmp_path / "tens"), "--meta", str(idc / "fake_meta.csv"), "--no-qc", "--workers", "1"],
                   check=True, capture_output=True, cwd=tmp_path)
    pd.read_csv(idc / "manifest.csv").to_csv(tmp_path / "tens" / "idc_manifest.csv", index=False)
    rc = step02e.main(["--tensors", str(tmp_path / "tens"), "--out", str(tmp_path / "vm"), "--dicom-dir",
                       str(tmp_path / "tmp"), "--source", str(idc), "--results", str(tmp_path / "res")])
    assert rc == 0
    vm = pd.read_csv(tmp_path / "vm" / "visit_masks.csv")
    idx = pd.read_csv(tmp_path / "tens" / "tensors_index.csv")
    later = idx[(idx.status == "ok") & idx.visit.isin(["T1", "T2", "T3"])]
    assert len(vm) == len(later) and (vm.status == "ok").all()
    for r in vm.itertuples():
        m = np.load(tmp_path / "vm" / f"{r.pid}_{r.visit}_mask.npy")
        x = np.load(tmp_path / "tens" / f"{r.pid}_{r.visit}.npy")
        row = later.set_index(["pid", "visit"]).loc[(r.pid, r.visit)]
        assert m.shape == x.shape[1:] and m.sum() == row.slice_area_px
    fb = vm.set_index(["pid", "visit"]).loc[("FAKE-0", "T3")]
    assert fb.voi_fallback == 1 and fb.roi_centre in ("voi_centre", "mask_centroid")
    assert not os.listdir(tmp_path / "tmp")                 # DICOM deleted
    # resumable: a second run has nothing to do
    assert step02e.main(["--tensors", str(tmp_path / "tens"), "--out", str(tmp_path / "vm"), "--dicom-dir",
                         str(tmp_path / "tmp"), "--source", str(idc), "--results", str(tmp_path / "res")]) == 0
    assert len(pd.read_csv(tmp_path / "vm" / "visit_masks.csv")) == len(vm)


def _transposed_case(h=20, w=30, nz=5, z=2):
    """Tensor (9, h, w) with an enhancing tumour; SEG in (w, h) orientation (its transpose)."""
    rng = np.random.default_rng(0)
    x = rng.random((9, h, w)).astype(np.float32) * 10 + 100
    x[4, 4:9, 18:26] += 150                                  # early enhancement of the tumour at rows 4-8, cols 18-25
    m = np.zeros((nz, h, w), bool)
    m[z, 4:9, 18:26] = True
    m[z + 1, 5:8, 19:24] = True
    seg = np.swapaxes(m, 1, 2)                               # what the SEG gives: (nz, w, h)
    voi = np.swapaxes(np.ones_like(m), 1, 2)
    row = dict(ftv_voxels=int(m.sum()), pixel_spacing=0.7, slice_thickness=2.0, z_start=z, z_end=z + 1, z_center=z,
               ftv_ml=float(m.sum() * 0.7 ** 2 * 2.0 / 1000))
    return x, seg, voi, row, m


def test_transposed_seg_accepted():
    x, seg, voi, row, m = _transposed_case()
    mt, vt, info, reason = step02e.check_transposed(seg, voi, x, row)
    assert reason == "" and (mt == m).all() and vt.shape == m.shape
    assert info["enh_in"] > info["enh_bg"] and np.isclose(info["ftv_ml_recomputed"], row["ftv_ml"])


def test_transposed_seg_ftv_mismatch_excluded():
    x, seg, voi, row, _ = _transposed_case()
    row["ftv_ml"] *= 1.1
    assert "FTV" in step02e.check_transposed(seg, voi, x, row)[3]


def test_transposed_seg_orientation_failure_excluded():
    x, seg, voi, row, _ = _transposed_case()
    x[4] = x[3]                                              # enhancement where the UNtransposed mask would lie
    x[4, 18:26, 4:9] += 150
    assert "orientation" in step02e.check_transposed(seg, voi, x, row)[3]
    x, seg, voi, row, m = _transposed_case()
    x[4] = x[3]                                              # enhancement where a 90-degree rotation would put it
    x[4][np.rot90(seg[2], 1)[:20, :30]] += 150
    assert "orientation" in step02e.check_transposed(seg, voi, x, row)[3]


def test_transposed_seg_uses_seg_spacing():
    x, seg, voi, row, _ = _transposed_case()
    assert "FTV" in step02e.check_transposed(seg, voi, x, row, seg_spacing=[0.7, 0.8])[3]
    assert step02e.check_transposed(seg, voi, x, row, seg_spacing=[0.7, 0.7])[3] == ""
