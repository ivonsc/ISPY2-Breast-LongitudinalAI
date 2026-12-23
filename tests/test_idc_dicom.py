"""Step 02 on fake IDC data: SEG encodings, the three slice rules, per-patient phases, index."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pydicom
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from ispy2pcr.data.idc_dicom import build_25d, choose_slice, clamp_phases, index_dce, read_seg, seg_encoding  # noqa: E402
import make_fake_idc  # noqa: E402

CENTRES = {"T0": 8, "T1": 10, "T2": 11, "T3": 9}   # centre_z per visit in make_fake_idc


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("fake_idc"))
    make_fake_idc.main(root)
    return root


def _folders(root, pid, visit):
    m = pd.read_csv(os.path.join(root, "manifest.csv"))
    g = m[(m.PatientID == pid) & (m.visit == visit)].set_index("series_type")
    f = {}
    for t, mod in [("dce", "MR"), ("mask", "SEG")]:
        r = g.loc[t]
        f[t] = os.path.join(root, pid, r.StudyInstanceUID, f"{mod}_{r.SeriesInstanceUID}")
    return f["dce"], f["mask"]


# ---------------------------------------------------------------- choose_slice (pure numpy)
def _vol(nz=20):
    return np.zeros((nz, 8, 8), bool)


def test_rule_mask_midpoint():
    m = _vol()
    m[4:7, 2:6, 2:6] = True        # big part, max area at 4..6
    m[7:15, 3, 3] = True           # thin tail -> extent 4..14
    assert choose_slice(m, "mask_midpoint", min_voxels=5) == (9, "mask_midpoint")


def test_rule_max_area():
    m = _vol()
    m[4:7, 2:6, 2:6] = True
    m[5, 1:7, 1:7] = True          # largest slice = 5
    m[7:15, 3, 3] = True
    assert choose_slice(m, "max_area", min_voxels=5) == (5, "max_area")


@pytest.mark.parametrize("rule", ["mask_midpoint", "max_area"])
def test_rule_voi_fallback(rule):
    m = _vol()
    m[15, 3, 3] = True             # 1 voxel < min_voxels
    voi = _vol()
    voi[2:11, 1:7, 1:7] = True     # VOI box z 2..10 -> centre 6
    assert choose_slice(m, rule, voi=voi, min_voxels=50) == (6, "voi_fallback")


def test_fallback_threshold_is_strict():
    m = _vol()
    m[3:5, 0:5, 0:5] = True        # 50 voxels == min_voxels -> no fallback
    voi = np.ones_like(m)
    assert choose_slice(m, "max_area", voi=voi, min_voxels=50)[1] == "max_area"


@pytest.mark.parametrize("rule", ["mask_midpoint", "max_area"])
def test_ftv_ml_threshold(rule):
    """FTV < min_ftv_ml -> voi_fallback even when above the technical min_voxels."""
    from ispy2pcr.data.idc_dicom import MIN_FTV_ML
    assert MIN_FTV_ML == 0.5       # fixed a priori on 2026-12-13; must not be tuned
    voxel_ml = 0.6055 * 0.6055 * 2.0 / 1000.0          # I-SPY2 voxel, ~0.000733 ml
    voi = _vol()
    voi[2:11, :, :] = True         # VOI centre 6
    m = _vol()
    m[12:16, 0:5, 0:5] = True      # 100 voxels >= min_voxels, but 0.073 ml < 0.5 ml
    assert choose_slice(m, rule, voi=voi, min_voxels=50, min_ftv_ml=MIN_FTV_ML,
                        voxel_ml=voxel_ml) == (6, "voi_fallback")
    # same mask with a larger voxel (0.01 ml -> 1.0 ml) keeps the normal rule
    assert choose_slice(m, rule, voi=voi, min_voxels=50, min_ftv_ml=MIN_FTV_ML,
                        voxel_ml=0.01)[1] == rule
    # without voxel_ml only the technical minimum applies
    assert choose_slice(m, rule, voi=voi, min_voxels=50)[1] == rule


def test_small_mask_without_voi_fails():
    m = _vol()
    m[3, 3, 3] = True
    with pytest.raises(ValueError):
        choose_slice(m, "mask_midpoint", voi=None, min_voxels=50)


# ---------------------------------------------------------------- DICOM reading
def test_both_encodings_give_the_tumour(fake):
    for pid, enc in [("FAKE-0", "volser_bitmap"), ("FAKE-1", "fractional")]:
        dce, seg = _folders(fake, pid, "T0")
        ds = pydicom.dcmread(os.path.join(seg, os.listdir(seg)[0]))
        assert seg_encoding(ds) == enc
        ph, hdr = index_dce(dce)
        positions = [p for p, _ in ph[0]]
        mask, voi = read_seg(seg, positions, normal_ref=np.array(hdr.ImageOrientationPatient, float),
                             return_voi=True)
        assert np.array_equal(mask, make_fake_idc.fake_tumour(8)), pid
        assert (voi is not None) == (enc == "volser_bitmap")
        if voi is not None:
            zv = np.where(voi.any(axis=(1, 2)))[0]
            assert (zv.min(), zv.max()) == (0, 8 + make_fake_idc.VOI_HALF_Z)
            assert not (mask & ~voi).any()         # tumour lies inside the VOI


@pytest.mark.parametrize("visit,rule,expected", [
    ("T0", "mask_midpoint", ("mask_midpoint", CENTRES["T0"] + 2)),
    ("T1", "max_area", ("max_area", CENTRES["T1"])),
    ("T3", "max_area", ("voi_fallback", CENTRES["T3"])),   # FAKE-0 T3 = tiny tumour
])
def test_build_25d_slice_rules(fake, visit, rule, expected):
    dce, seg = _folders(fake, "FAKE-0", visit)
    x, mask_c, voi_c, info = build_25d(dce, seg, phases=(0, 2, 5), slice_rule=rule)
    assert (info["slice_rule"], info["z_center"]) == expected
    assert x.shape == (9, 64, 64)
    assert info["slice_area_px"] == int(mask_c.sum())
    assert voi_c is not None and voi_c.any()


def test_build_25d_uses_requested_phases(fake):
    dce, seg = _folders(fake, "FAKE-0", "T0")
    x, _, _, info = build_25d(dce, seg, phases=(0, 2, 5))
    # background pixel = 100 + 10 * t (make_fake_idc) -> channel order [z-1: t0,t2,t5, z: ..., z+1: ...]
    assert [x[c, 0, 0] for c in range(9)] == [100, 120, 150] * 3
    assert (info["phase_pre"], info["phase_early"], info["phase_late"]) == (0, 2, 5)
    _, _, _, info_d = build_25d(dce, seg, phases=None)          # default: 0, 2, n_times-2
    assert (info_d["phase_pre"], info_d["phase_early"], info_d["phase_late"]) == (0, 2, 6)
    with pytest.raises(ValueError):
        build_25d(dce, seg, phases=(0, 2, 9))


# ---------------------------------------------------------------- end to end (script)
def test_script_index(fake, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "step02", os.path.join(HERE, "..", "scripts", "02_precompute_tensors.py"))
    step02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step02)
    out = str(tmp_path / "tens")
    idx = step02.main(["--idc", fake, "--out", out, "--meta", os.path.join(fake, "fake_meta.csv"),
                       "--workers", "1"]).set_index(["pid", "visit"])
    assert (idx.status == "ok").all()
    for col in ["slice_rule", "slice_area_px", "slice_area_mm2", "ftv_ml", "phase_pre", "phase_early",
                "phase_late", "phase_source"]:
        assert col in idx.columns
    assert idx.loc[("FAKE-0", "T0"), "slice_rule"] == "mask_midpoint"
    assert idx.loc[("FAKE-0", "T1"), "slice_rule"] == "max_area"
    assert idx.loc[("FAKE-0", "T3"), "slice_rule"] == "voi_fallback"
    assert idx.loc[("FAKE-1", "T3"), "slice_rule"] == "max_area"
    assert set(idx.xs("FAKE-0").phase_source) == {"breastdcedl"}
    assert set(idx.xs("FAKE-0").phase_late) == {5}                  # same phases in T0-T3
    assert set(idx.xs("FAKE-1").phase_source) == {"default"}
    assert set(idx.xs("FAKE-1").phase_late) == {6}
    for (pid, visit) in idx.index:
        assert os.path.exists(os.path.join(out, f"{pid}_{visit}.npy"))
        assert os.path.exists(os.path.join(out, "qc", f"{pid}_{visit}.png"))


def test_phase_grid_mismatch_fails(fake):
    """A phase with a missing slice must fail, not silently mix z positions between channels."""
    import shutil
    import tempfile
    m = pd.read_csv(os.path.join(fake, "manifest.csv"))
    g = m[(m.PatientID == "FAKE-0") & (m.visit == "T0")].set_index("series_type")
    root = os.path.join(fake, "FAKE-0", g.loc["dce"].StudyInstanceUID)
    dce = os.path.join(root, f"MR_{g.loc['dce'].SeriesInstanceUID}")
    seg = os.path.join(root, f"SEG_{g.loc['mask'].SeriesInstanceUID}")
    tmp = tempfile.mkdtemp()
    shutil.copytree(dce, os.path.join(tmp, "dce"))
    ph, _ = index_dce(os.path.join(tmp, "dce"))
    os.remove(ph[2][5][1])                          # drop one slice of phase 2 (early)
    with pytest.raises(ValueError, match="slices"):
        build_25d(os.path.join(tmp, "dce"), seg, phases=(0, 2, 5))
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- phases absent in a later visit
def test_clamp_phases():
    assert clamp_phases((0, 2, 6), range(6)) == ((0, 2, 5), True)
    assert clamp_phases((0, 2, 5), range(8)) == ((0, 2, 5), False)
    assert clamp_phases((0, 3, 6), [0, 2, 4, 6]) == ((0, 2, 6), True)       # tie -> earlier
    with pytest.raises(ValueError, match="repeats"):
        clamp_phases((0, 1, 2), [0, 1])


def test_build_25d_clamp_missing(fake):
    dce, seg = _folders(fake, "FAKE-0", "T1")
    with pytest.raises(ValueError, match="missing phases"):
        build_25d(dce, seg, phases=(0, 2, 9), slice_rule="max_area")
    x, _, _, info = build_25d(dce, seg, phases=(0, 2, 9), slice_rule="max_area", clamp_missing=True)
    assert (info["phase_late"], info["phases_requested"], info["phases_clamped"]) == (7, "0,2,9", True)
    assert [x[c, 0, 0] for c in range(3)] == [100, 120, 170]       # background = 100 + 10 * t
    _, _, _, info = build_25d(dce, seg, phases=(0, 2, 5), clamp_missing=True)
    assert info["phases_clamped"] is False


def test_process_marks_clamped_visits(fake, tmp_path):
    from ispy2pcr.data.precompute import process
    out = str(tmp_path)
    rows = {}
    for visit in ("T0", "T1"):
        dce, seg = _folders(fake, "FAKE-0", visit)
        rows[visit] = process(("FAKE-0", visit, dce, seg, out, (0, 2, 9), "breastdcedl", 3, 50, 0.5, False, True))
    assert rows["T1"]["status"] == "ok" and rows["T1"]["phase_source"] == "clamped"
    assert rows["T1"]["phase_late"] == 7
    assert rows["T0"]["status"].startswith("error: ValueError: missing phases")     # T0 is never clamped
