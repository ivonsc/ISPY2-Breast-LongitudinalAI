# %% [markdown]
# # Step 2b — Validate IDC T0 tensors against the BreastDCEDL crop used by CBMS
#
# For each patient: builds the CBMS T0 input from `BreastDCEDL_ISPY2_min_crop` exactly as CBMS did
# (the 3 `aqc_*` files sorted by index = pre/early/late, centre slice (mask_start+mask_end)//2 from
# the metadata CSV, slices z-1, z, z+1) and compares it, channel by channel (Pearson r), with the
# step-02 tensor `<tensors>/<pid>_T0.npy`.
#
# The geometry between the two grids (in-plane flip/transpose and z offset/direction; the crop is
# cut in z) is estimated from the **masks only** (IDC VOLSER tumour vs BreastDCEDL mask, best Dice),
# never from the images, so the correlations are not optimised.
#
# Usage:
#     python scripts/02b_validate_breastdcedl.py --pids ACRIN-6698-102212 --idc ~/idc_test \
#         --tensors ~/tensors_test --crop $CBMS_DIR/BreastDCEDL_ISPY2_min_crop \
#         --meta $CBMS_DIR/metadata/BreastDCEDL_metadata_min_crop.csv --run-name local_test
# Outputs: results/02b_validate_breastdcedl/<run_name>/{correlations.csv, geometry.csv, config.json}

# %%
import argparse
import json
import os
import re
import sys

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ispy2pcr.data.idc_dicom import index_dce, read_seg  # noqa: E402

PHASES = ("pre", "early", "late")
# the 8 in-plane symmetries of a square grid, as functions on (..., H, W)
INPLANE = {
    "id": lambda a: a,
    "flipH": lambda a: a[..., ::-1, :],
    "flipW": lambda a: a[..., :, ::-1],
    "rot180": lambda a: a[..., ::-1, ::-1],
    "T": lambda a: np.swapaxes(a, -1, -2),
    "T_flipH": lambda a: np.swapaxes(a, -1, -2)[..., ::-1, :],
    "T_flipW": lambda a: np.swapaxes(a, -1, -2)[..., :, ::-1],
    "T_rot180": lambda a: np.swapaxes(a, -1, -2)[..., ::-1, ::-1],
}


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else np.nan


def load_crop(crop_dir, pid):
    dce_dir = os.path.join(crop_dir, "dce")
    files = sorted([f for f in os.listdir(dce_dir) if f.startswith(pid + "_") and f.endswith(".nii.gz")],
                   key=lambda f: int(re.search(r"(\d+)\.nii\.gz$", f).group(1)))
    vols = [np.asarray(nib.load(os.path.join(dce_dir, f)).dataobj, dtype=np.float32) for f in files]
    mfile = [f for f in os.listdir(os.path.join(crop_dir, "mask")) if f.startswith(pid + "_")]
    mask = np.asarray(nib.load(os.path.join(crop_dir, "mask", mfile[0])).dataobj) > 0.5
    return files, vols, mask


def idc_t0_mask(idc_root, pid):
    m = pd.read_csv(os.path.join(idc_root, "manifest.csv"))
    g = m[(m.PatientID == pid) & (m.visit == "T0")].set_index("series_type")
    fold = {t: os.path.join(idc_root, pid, g.loc[t].StudyInstanceUID, f"{mod}_{g.loc[t].SeriesInstanceUID}")
            for t, mod in [("dce", "MR"), ("mask", "SEG")]}
    ph, hdr = index_dce(fold["dce"])
    return read_seg(fold["mask"], [p for p, _ in ph[0]],
                    normal_ref=np.array(hdr.ImageOrientationPatient, float))


def register_masks(crop_mask, idc_mask):
    """Best (inplane, z_flip, z_offset) mapping crop slice k -> IDC slice z = off + (+/-)k, by Dice."""
    mip_idc = idc_mask.any(0)
    name = max(INPLANE, key=lambda n: dice(INPLANE[n](crop_mask.any(0)), mip_idc))
    cm = INPLANE[name](crop_mask)
    nc, ni = cm.shape[0], idc_mask.shape[0]
    best = (-1.0, None, None)
    for flip in (False, True):
        c = cm[::-1] if flip else cm
        for off in range(-nc + 1, ni):
            a = np.zeros_like(idc_mask)
            lo, hi = max(0, off), min(ni, off + nc)
            if lo >= hi:
                continue
            a[lo:hi] = c[lo - off:hi - off]
            d = dice(a, idc_mask)
            if d > best[0]:
                best = (d, flip, off)
    return name, best[1], best[2], best[0]


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", nargs="+", required=True)
    ap.add_argument("--idc", required=True, help="IDC download root (manifest.csv)")
    ap.add_argument("--tensors", required=True, help="step-02 output folder")
    ap.add_argument("--crop", required=True, help="BreastDCEDL_ISPY2_min_crop folder (read only)")
    ap.add_argument("--meta", required=True, help="BreastDCEDL metadata CSV")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); kept for uniformity")
    args = ap.parse_args(argv)
    out = os.path.join(args.results, "02b_validate_breastdcedl", args.run_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    meta = pd.read_csv(args.meta).set_index("pid")
    idx = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv")).set_index(["pid", "visit"])
    corr_rows, geo_rows = [], []
    for pid in args.pids:
        files, vols, crop_mask = load_crop(args.crop, pid)
        idc_mask = idc_t0_mask(args.idc, pid)
        inplane, zflip, zoff, d = register_masks(crop_mask, idc_mask)
        r = meta.loc[pid]
        pm = int((r.mask_start + r.mask_end) // 2)                    # CBMS rule, crop grid
        nz = vols[0].shape[0]
        half = args.k // 2
        zs = [max(0, min(pm + o, nz - 1)) for o in range(-half, half + 1)]
        cbms = np.stack([vols[j][z] for z in zs for j in range(3)])     # same order as CBMS dataset
        cbms = INPLANE[inplane](cbms)
        if zflip:   # crop z runs opposite to IDC z: z-1/z+1 swap
            cbms = np.concatenate([cbms[(args.k - 1 - i) * 3:(args.k - i) * 3] for i in range(args.k)])
        x = np.load(os.path.join(args.tensors, f"{pid}_T0.npy"))
        z_idc = int(idx.loc[(pid, "T0"), "z_center"])
        z_cbms_in_idc = zoff + (nz - 1 - pm if zflip else pm)
        geo_rows.append(dict(pid=pid, crop_files=";".join(files), crop_shape=str(vols[0].shape),
                             inplane=inplane, z_flip=zflip, z_offset=zoff, mask_dice=d,
                             cbms_center_crop=pm, cbms_center_in_idc=z_cbms_in_idc, idc_center=z_idc,
                             idc_phases=f"{idx.loc[(pid, 'T0'), 'phase_pre']},"
                                        f"{idx.loc[(pid, 'T0'), 'phase_early']},"
                                        f"{idx.loc[(pid, 'T0'), 'phase_late']}"))
        for c in range(x.shape[0]):
            corr_rows.append(dict(pid=pid, channel=c, slice=["z-1", "z", "z+1"][c // 3] if args.k == 3 else c // 3,
                                  phase=PHASES[c % 3],
                                  pearson_r=float(np.corrcoef(x[c].ravel(), cbms[c].ravel())[0, 1])))
    geo = pd.DataFrame(geo_rows)
    corr = pd.DataFrame(corr_rows)
    geo.to_csv(os.path.join(out, "geometry.csv"), index=False)
    corr.to_csv(os.path.join(out, "correlations.csv"), index=False)
    print(geo.T.to_string(header=False))
    print(corr.to_string(index=False))
    return geo, corr


if __name__ == "__main__":
    main()
