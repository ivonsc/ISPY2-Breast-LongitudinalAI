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
