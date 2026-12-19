"""Tests for the geometry of scripts/02b_validate_breastdcedl.py: IDC images of another size or spacing."""
import importlib.util
import os

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "step02b", os.path.join(os.path.dirname(__file__), "..", "scripts", "02b_validate_breastdcedl.py"))
step02b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step02b)
NZ = 12


def volumes(h, seed=0):
    """3 smooth-ish phases and an asymmetric tumour mask, (NZ, h, h)."""
    rng = np.random.default_rng(seed)
    dce = [np.kron(rng.random((NZ, h // 4, h // 4)), np.ones((1, 4, 4))) * 1000 for _ in range(3)]
    mask = np.zeros((NZ, h, h), bool)
    mask[3:9, h // 2:h // 2 + 8, h // 2 - 4:h // 2 + 8] = True
    mask[3:5, h // 2 + 8:h // 2 + 12, h // 2 - 4:h // 2] = True
    return dce, mask


def compare(tmp_path, monkeypatch, pid, crop, idc, idc_sp, meta_sp, source="idc"):
    """crop, idc = (dce phases, mask) on their own grids, same slices."""
    entry = dict(dce={}, mask=str(tmp_path / "m.nii.gz"))
    nib.save(nib.Nifti1Image(crop[1].astype(float), np.eye(4)), entry["mask"])
    for p, v in zip((0, 2, 5), crop[0]):
        entry["dce"][p] = str(tmp_path / f"{p}.nii.gz")
        nib.save(nib.Nifti1Image(v, np.eye(4)), entry["dce"][p])
    z = np.where(crop[1].any((1, 2)))[0]
    zc = (z[0] + z[-1]) // 2
    meta = dict(pre=0, post_early=2, post_late=5, mask_start=z[0], mask_end=z[-1], n_times=8, xy_spacing=meta_sp,
                slice_thick=2.0, tum_vol=1000.0)
    np.save(tmp_path / f"{pid}_T0.npy", np.stack([v[k] for k in (zc - 1, zc, zc + 1) for v in idc[0]]).astype("f4"))
    idx = pd.DataFrame([dict(pid=pid, visit="T0", z_center=zc, slice_rule="mask_midpoint", phase_pre=0,
                             phase_early=2, phase_late=5, pixel_spacing=idc_sp, source=source)]).set_index(["pid", "visit"])
    monkeypatch.setattr(step02b, "idc_t0_mask", lambda root, p: idc[1])
    geo, corr = step02b.compare(pid, None, str(tmp_path), idx, entry, meta)
    return geo, min(c["pearson_r"] for c in corr)


def test_larger_idc_image_is_cut_to_the_crop_window(tmp_path, monkeypatch):
    """ISPY2-663467: IDC 312x312, crop 256x256, same spacing."""
    dce, mask = volumes(80)
    win = np.s_[:, 10:74, 6:70]
    geo, r = compare(tmp_path, monkeypatch, "P", ([v[win] for v in dce], mask[win]), (dce, mask), 0.7, 0.7)
    assert (geo["window_row"], geo["window_col"]) == (10, 6) and geo["idc_shape"] == "(80, 80)"
    assert r == pytest.approx(1) and geo["mask_dice"] == 1 and geo["inplane"] == "id"


def test_other_spacing_is_resampled(tmp_path, monkeypatch):
    """ISPY2-726091: IDC 128 px, upsampled x2 by BreastDCEDL; the metadata spacing is not halved."""
    dce, mask = volumes(32)
    up = np.ones((1, 2, 2))
    crop = [np.kron(v, up) for v in dce], np.kron(mask, up) > 0
    geo, r = compare(tmp_path, monkeypatch, "ISPY2-726091", crop, (dce, mask), 1.171875, 1.171875)
    assert geo["crop_spacing"] == 0.5859375 and geo["mask_dice"] == 1 and r == pytest.approx(1)


def test_wrong_metadata_spacing_is_not_used(tmp_path, monkeypatch):
    """ISPY2-627981: same pixels in both sources, only the metadata spacing is wrong."""
    v = volumes(64)
    geo, r = compare(tmp_path, monkeypatch, "ISPY2-627981", v, v, 0.9375, 0.989583)
    assert r == pytest.approx(1) and geo["mask_dice"] == 1


def test_tumour_outside_the_window_lowers_dice(tmp_path, monkeypatch):
    dce, mask = volumes(80)
    win = np.s_[:, 10:74, 6:70]
    crop = [v[win] for v in dce], mask[win]
    idc_mask = mask.copy()
    idc_mask[3:9, 76:80, 40:60] = True
    geo, _ = compare(tmp_path, monkeypatch, "P", crop, (dce, idc_mask), 0.7, 0.7)
    assert geo["mask_dice"] < 0.9


def test_different_images_are_still_detected(tmp_path, monkeypatch):
    dce, mask = volumes(80)
    other, _ = volumes(64, seed=1)
    _, r = compare(tmp_path, monkeypatch, "P", (other, mask[:, 10:74, 6:70]), (dce, mask), 0.7, 0.7)
    assert r < 0.5


def test_stray_voxel_does_not_move_the_window(tmp_path, monkeypatch):
    dce, mask = volumes(80)
    win = np.s_[:, 10:74, 6:70]
    idc_mask = mask.copy()
    idc_mask[5, 2, 2] = True
    geo, r = compare(tmp_path, monkeypatch, "P", ([v[win] for v in dce], mask[win]), (dce, idc_mask), 0.7, 0.7)
    assert (geo["window_row"], geo["window_col"]) == (10, 6) and r == pytest.approx(1) and geo["mask_dice"] > 0.99


def test_crop_tensor_is_not_compared_with_itself(tmp_path, monkeypatch):
    v = volumes(64)
    with pytest.raises(ValueError, match="not from IDC"):
        compare(tmp_path, monkeypatch, "P", v, v, 0.7, 0.7, source="breastdcedl")
