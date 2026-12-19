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
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ispy2pcr.data.breastdcedl import build_25d_crop, index_crop, load_crop_mask  # noqa: E402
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


def compare(pid, idc_root, tensors, idx, entry, meta, k=3):
    """(geometry row, one correlation row per channel) of one patient. The CBMS input is built by the same
    function as step 02c, so this also validates the T0 tensors used in the study."""
    cbms, _, _, info = build_25d_crop(entry, meta, k)
    crop_mask = load_crop_mask(entry)
    inplane, zflip, zoff, d = register_masks(crop_mask, idc_t0_mask(idc_root, pid))
    pm, nz = info["z_center"], info["n_slices"]
    cbms = INPLANE[inplane](cbms)
    if zflip:   # crop z runs opposite to IDC z: z-1/z+1 swap
        cbms = np.concatenate([cbms[(k - 1 - i) * 3:(k - i) * 3] for i in range(k)])
    x = np.load(os.path.join(tensors, f"{pid}_T0.npy"))
    r = idx.loc[(pid, "T0")]
    geo = dict(pid=pid, crop_files=";".join(os.path.basename(p) for _, p in sorted(entry["dce"].items())),
               crop_shape=str(crop_mask.shape), inplane=inplane, z_flip=zflip, z_offset=zoff, mask_dice=d,
               cbms_center_crop=pm, cbms_center_in_idc=zoff + (nz - 1 - pm if zflip else pm),
               idc_center=int(r.z_center), idc_slice_rule=r.slice_rule,
               idc_phases=f"{int(r.phase_pre)},{int(r.phase_early)},{int(r.phase_late)}")
    corr = [dict(pid=pid, channel=c, slice=["z-1", "z", "z+1"][c // 3] if k == 3 else c // 3, phase=PHASES[c % 3],
                 pearson_r=float(np.corrcoef(x[c].ravel(), cbms[c].ravel())[0, 1])) for c in range(x.shape[0])]
    return geo, corr


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", nargs="+", required=True)
    ap.add_argument("--idc", required=True, help="IDC download root (manifest.csv)")
    ap.add_argument("--tensors", required=True, help="step-02 output folder")
    ap.add_argument("--crop", required=True, help="BreastDCEDL I-SPY2 crop folder, searched recursively (read only)")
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
    crop = index_crop(args.crop)
    pairs = [compare(pid, args.idc, args.tensors, idx, crop.get(pid), meta.loc[pid], args.k) for pid in args.pids]
    geo_rows = [g for g, _ in pairs]
    corr_rows = [r for _, c in pairs for r in c]
    geo = pd.DataFrame(geo_rows)
    corr = pd.DataFrame(corr_rows)
    geo.to_csv(os.path.join(out, "geometry.csv"), index=False)
    corr.to_csv(os.path.join(out, "correlations.csv"), index=False)
    print(geo.T.to_string(header=False))
    print(corr.to_string(index=False))
    return geo, corr


if __name__ == "__main__":
    main()
