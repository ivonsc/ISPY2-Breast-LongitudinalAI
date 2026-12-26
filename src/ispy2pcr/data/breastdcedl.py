"""Build the CBMS T0 input from the BreastDCEDL I-SPY2 crop (Zenodo spy2_crop_min_{dce,mask}).

Files: <pid>_spy2_vis1_dce_aqc_<phase>.nii.gz (3 per patient = pre, post_early, post_late) and
<pid>_spy2_vis1_mask.nii.gz, arrays (z, H, W). The crop is cut in z, so every z index here is on the
crop grid and is not comparable with the z of the IDC series (T1-T3).

I-SPY1 crop (Zenodo BreastDCEDL_spy1, folders spt1_dce / spy1_mask): <pid>_spy1_vis1_acq<k>.nii.gz, k = 0, 1, 2 for
every patient = the k-th of the metadata (pre, post_early, post_late), NOT the raw phase number (fixed 2026-12-26,
rdlab job 4319371: 172/172 "crop phases [] != metadata"). Evidence: every Zenodo I-SPY1 patient has exactly acq0-2,
while the CBMS copy of the same patients (ISPY1_<id>_spy2_vis1_dce_aqc_<phase>) carries the metadata phase numbers
(0,1,2 / 0,2,3 / 0,2,5 in 156 of 157). The I-SPY2 names (dce_aqc_<phase>) and their handling are unchanged.
"""
import os
import re

import nibabel as nib
import numpy as np

CROP_RE = re.compile(r"^(?P<pid>.+)_(?P<tag>spy[12])_vis1_(?:dce_aqc_(?P<phase>\d+)|acq(?P<acq>\d+)|(?P<mask>mask))"
                     r"\.nii\.gz$")
# _spy1_ / _spy2_: the I-SPY1 crop (BreastDCEDL_spy1); the CBMS copy also names its I-SPY1 files ISPY1_<id>_spy2_...


def index_crop(root, dataset=None):
    """pid -> dict(dce={phase: path}, mask=path), searching `root` recursively (Zenodo and CBMS layouts).
    A file found twice is an error, except when `dataset` (spy1 / spy2) is given and exactly one of the two copies
    carries that tag: that one is kept (the I-SPY2 crop also holds I-SPY1 images named ISPY1_<id>_spy2_...)."""
    crop, tags = {}, {}
    for folder, _, files in os.walk(root):
        for f in files:
            m = CROP_RE.match(f)
            if not m:
                continue
            e = crop.setdefault(m["pid"], dict(dce={}, mask=None))
            path = os.path.join(folder, f)
            if m["acq"] is not None:            # I-SPY1 ordinal naming: kept apart, mapped in build_25d_crop
                key = (m["pid"], "acq", int(m["acq"]))
                old = e.get("acq", {}).get(int(m["acq"]))
                if old:
                    raise ValueError(f"duplicated crop file: {old} and {path}")
                tags[key] = m["tag"]
                e.setdefault("acq", {})[int(m["acq"])] = path
                continue
            key = (m["pid"], "mask" if m["mask"] else int(m["phase"]))
            old = e["mask"] if m["mask"] else e["dce"].get(int(m["phase"]))
            if old:
                if dataset and (tags[key] == dataset) != (m["tag"] == dataset):
                    if tags[key] == dataset:
                        continue                    # keep the copy with the dataset's own tag
                else:
                    raise ValueError(f"duplicated crop file: {old} and {path}")
            tags[key] = m["tag"]
            if m["mask"]:
                e["mask"] = path
            else:
                e["dce"][int(m["phase"])] = path
    return crop


def load_crop_mask(entry):
    return np.asarray(nib.load(entry["mask"]).dataobj) > 0.5


def build_25d_crop(entry, meta, k=3):
    """CBMS T0 input of one patient: same return value as idc_dicom.build_25d (x, mask_c, None, info).

    Phases = the 3 files of the patient, which must be the metadata pre/post_early/post_late. Centre =
    midpoint of the crop mask, which must be the metadata (mask_start + mask_end) // 2 used by CBMS
    (both hold for the 982 I-SPY2 patients). No FTV fallback at T0: CBMS had none.
    ftv_ml = tum_vol of the metadata (mm3) / 1000."""
    if not entry or not entry["mask"]:
        raise FileNotFoundError("no crop mask")
    phases = tuple(int(meta[c]) for c in ("pre", "post_early", "post_late"))
    ordinal = bool(entry.get("acq"))
    if ordinal:     # I-SPY1: acq<k> = k-th of (pre, post_early, post_late)
        if entry["dce"]:
            raise ValueError(f"mixed crop naming: acq{sorted(entry['acq'])} and dce_aqc_{sorted(entry['dce'])}")
        if sorted(entry["acq"]) != [0, 1, 2]:
            raise ValueError(f"I-SPY1 crop files acq{sorted(entry['acq'])} != acq0, acq1, acq2")
        if len(set(phases)) != 3:
            raise ValueError(f"metadata phases {phases} are not 3 distinct phases")
        entry = dict(entry, dce={p: entry["acq"][k] for k, p in enumerate(phases)})
    if tuple(sorted(entry["dce"])) != phases:
        raise ValueError(f"crop phases {sorted(entry['dce'])} != metadata {phases}")
    mask = load_crop_mask(entry)
    zm = np.where(mask.any(axis=(1, 2)))[0]
    if not len(zm):
        raise ValueError("empty crop mask")
    zc = int((zm.min() + zm.max()) // 2)
    z_cbms = int((meta["mask_start"] + meta["mask_end"]) // 2)
    if zc != z_cbms:
        raise ValueError(f"crop mask midpoint {zc} != CBMS centre slice {z_cbms}")
    vols = [np.asarray(nib.load(entry["dce"][p]).dataobj, dtype=np.float32) for p in phases]
    if any(v.shape != mask.shape for v in vols):
        raise ValueError(f"shapes differ: mask {mask.shape}, dce {[v.shape for v in vols]}")
    nz, half = len(mask), k // 2
    zs = [max(0, min(zc + o, nz - 1)) for o in range(-half, half + 1)]
    x = np.stack([v[z] for z in zs for v in vols])
    sp, area = float(meta["xy_spacing"]), int(mask[zc].sum())
    info = dict(n_slices=nz, n_times=int(meta["n_times"]),
                phase_pre=phases[0], phase_early=phases[1], phase_late=phases[2],
                phases_requested=",".join(map(str, phases)), phases_clamped=False,
                slice_rule="mask_midpoint", z_center=zc, z_start=int(zm.min()), z_end=int(zm.max()),
                voi_z_start=-1, voi_z_end=-1, slice_area_px=area, slice_area_mm2=area * sp * sp,
                ftv_voxels=int(mask.sum()), ftv_ml=float(meta["tum_vol"]) / 1000.0,
                pixel_spacing=sp, slice_thickness=float(meta["slice_thick"]))
    if ordinal:                 # only I-SPY1 rows get this column (I-SPY2 index columns unchanged)
        info["crop_naming"] = "acq_ordinal"
    return x, mask[zc], None, info
