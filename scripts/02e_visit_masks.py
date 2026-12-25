# %% [markdown]
# # Step 2e — Central-slice tumour masks of the I-SPY2 T1–T3 visits (SEG only, streamed from IDC)
#
# Steps 02 / 00c kept only the 2.5D tensors of T1–T3, not their masks. This step downloads ONLY the "Analysis Mask"
# SEG of every ok T1–T3 visit of tensors_index.csv (~3 GB in all, no DCE), in batches, and saves the mask of the
# tensor's centre slice (z_center of the index), on the tensor grid, then deletes the DICOM.
# Slice positions come from the SEG frames themselves (sorted along the slice normal), which reproduces the step-02
# mask exactly (checked on ACRIN-6698-102212 T0-T3: same n_slices, ftv_voxels and centre-slice mask). Every visit is
# checked against its index row: n_slices, ftv_voxels, z_start / z_end, H x W of the tensor; a mismatch is an error
# (the visit gets no mask; never silently realigned), with ONE handled exception (2026-12-24, rdlab job 4315819: 7
# of 2225 visits, SEG in-plane shape (W, H) vs the tensor (H, W)):
#   transposed SEG: if the only failing check is the shape and the SEG shape is exactly the tensor shape reversed, the
#   mask / VOI are transposed (axes y, x swapped) and accepted only if (1) the FTV recomputed from the transposed mask
#   with the SEG's own pixel spacing (x index slice thickness) equals the index ftv_ml (rel. 1e-4; computed by step 02
#   with the DCE spacing) and its voxel count / z range the index ones. NOTE: voxel count and FTV are invariant to an
#   in-plane transpose, so (1) only confirms that this is the SEG step 02 used (and its pixel spacing), NOT the
#   orientation; step 02 took only z / counts from the mask, so the tensors, z_center and FTV of these visits are valid
#   (its QC PNGs of them are not). (2) Orientation check on the image: the mean relative early enhancement
#   (S_early - S_pre) / S_pre (clipped, low-signal pixels ignored) of the tensor's centre slice inside the transposed
#   region (slice mask; VOI for voi_fallback visits or an empty slice mask) exceeds the slice median and the same mean
#   under every other in-plane mapping: untransposed (cropped to the overlap) and both 90-degree rotations. The SEG
#   Rows / Columns / PixelSpacing / ImageOrientationPatient are logged and a QC PNG is saved
#   (results/02e_visit_masks/<run>/qc/) for visual sign-off. Accepted: status ok, seg_transposed = 1. Otherwise: status "excluded: ...", seg_excluded = 1, no mask file; 04b / 04c treat
#   the visit as absent for images / kinetics (flag seg_excluded_<visit>; its FTV, from the index, is unaffected).
#   Excluded visits do not count as failures (exit code 0 if every other visit is ok) and are not retried unless
#   --retry-excluded.
# ROI centre per visit (for the longitudinal CNN): centroid of the centre-slice tumour mask; for voi_fallback visits
# (FTV < 0.5 ml, where the few mask voxels may be spurious, e.g. a skin-edge spot) or an empty slice, the centre of the
# VOI box on that slice (roi_centre = voi_centre); if there is no VOI either, the image centre (image_centre). The flags voi_fallback (index slice_rule) and clamped (index
# phase_source) are copied for the kinetic features / CNN.
#
# Usage (rdlab login node: internet; or a node with internet):
#     python scripts/02e_visit_masks.py --tensors $DATA_ROOT/tensors --out $DATA_ROOT/visit_masks \
#         --dicom-dir $DATA_ROOT/seg_tmp --batch-size 50
#     --source <local IDC-like tree> copies the series instead of downloading (testing).
# Outputs: <out>/<pid>_<visit>_mask.npy (uint8 H x W), <out>/<pid>_<visit>_voi.npy (if VOLSER), <out>/visit_masks.csv
#          (resumable: finished visits are skipped), results/02e_visit_masks/<run_name>/{config.json, summary.csv}

# %%
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.idc_dicom import read_seg  # noqa: E402
from ispy2pcr.data.idc_download import download, downloaded_mask, series_dir  # noqa: E402
from ispy2pcr.data.roi import centroid  # noqa: E402

VISITS = ["T1", "T2", "T3"]
COLS = ["pid", "visit", "h", "w", "area_px", "z_center", "cy", "cx", "roi_centre", "voi_fallback", "clamped",
        "has_voi", "seg_transposed", "seg_excluded", "ftv_ml_recomputed", "orient_region", "enh_in", "enh_alt",
        "enh_bg", "enh_alt_detail", "seg_rows", "seg_cols", "seg_spacing", "seg_iop", "status"]
EPS = 1e-6


# %%
def seg_positions(seg_folder):
    """Sorted unique positions of the SEG frames along the slice normal (the DCE grid of the visit)."""
    f = [os.path.join(seg_folder, x) for x in os.listdir(seg_folder)]
    ds = pydicom.dcmread(f[0], stop_before_pixels=True)
    iop = np.array(ds.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    pos = {round(float(np.dot(normal, np.array(fg.PlanePositionSequence[0].ImagePositionPatient, float))), 4)
           for fg in ds.PerFrameFunctionalGroupsSequence}
    return sorted(pos)


def rel_enhancement(x):
    """(S_early - S_pre) / S_pre of the centre slice (channels 3 = pre, 4 = early, as 04b), clipped to [-1, 10];
    NaN where S_pre is below the 10th percentile of the slice (air / skin: unstable ratios)."""
    pre, early = x[3].astype(np.float64), x[4].astype(np.float64)
    ok = (pre > 0) & (pre >= np.percentile(pre, 10))
    return np.where(ok, np.clip((early - pre) / np.maximum(pre, EPS), -1, 10), np.nan)


def seg_geometry(seg_folder):
    """Rows, Columns, PixelSpacing and ImageOrientationPatient of the SEG (logged for the transposed visits)."""
    f = [os.path.join(seg_folder, x) for x in os.listdir(seg_folder)]
    ds = pydicom.dcmread(f[0], stop_before_pixels=True)
    sh = ds.SharedFunctionalGroupsSequence[0]
    sp = iop = None
    if "PixelMeasuresSequence" in sh:
        sp = [float(v) for v in sh.PixelMeasuresSequence[0].PixelSpacing]
    if "PlaneOrientationSequence" in sh:
        iop = [round(float(v), 4) for v in sh.PlaneOrientationSequence[0].ImageOrientationPatient]
    return dict(rows=int(ds.Rows), cols=int(ds.Columns), spacing=sp, iop=iop)


def _mean_in(e, region):
    v = e[region]
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else np.nan


def check_transposed(mask, voi, x, row, seg_spacing=None):
    """Transposed SEG (see header). Returns (mask, voi, info dict, reason or '' if accepted).
    FTV: voxels x SEG pixel spacing (index spacing if the SEG has none) x index slice thickness vs the index ftv_ml.
    Orientation: the region (slice mask; VOI for voi_fallback visits or an empty slice mask) placed by the transpose
    must show a higher mean relative early enhancement than the slice median and than every other in-plane mapping
    of the SEG onto the tensor: untransposed (cropped to the overlap) and the two 90-degree rotations."""
    mt = np.swapaxes(mask, 1, 2)
    vt = None if voi is None else np.swapaxes(voi, 1, 2)
    zm = np.where(mt.any(axis=(1, 2)))[0]
    sp = seg_spacing if seg_spacing else [float(row["pixel_spacing"])] * 2
    ftv = float(mt.sum()) * sp[0] * sp[1] * float(row["slice_thickness"]) / 1000.0
    info = dict(ftv_ml_recomputed=ftv)
    if (int(mt.sum()) != int(row["ftv_voxels"]) or not np.isclose(ftv, float(row["ftv_ml"]), rtol=1e-4, atol=1e-9)
            or (int(zm.min()) if len(zm) else -1) != int(row["z_start"])
            or (int(zm.max()) if len(zm) else -1) != int(row["z_end"])):
        return mt, vt, info, f"transposed SEG: FTV {ftv:.4f} ml != index {float(row['ftv_ml']):.4f} ml"
    z = int(row["z_center"])
    use_voi = vt is not None and vt[z].any() and (row.get("slice_rule") == "voi_fallback" or not mt[z].any())
    if not use_voi and not mt[z].any():
        return mt, vt, info, "transposed SEG: empty mask and VOI on the centre slice, orientation not verifiable"
    raw = voi[z] if use_voi else mask[z]                     # SEG orientation, shape (W, H)
    e = rel_enhancement(x)
    H, W = e.shape
    info.update(enh_in=_mean_in(e, raw.T), enh_bg=float(np.nanmedian(e)), orient_region="voi" if use_voi else "mask")
    alts = {"untransposed": raw, "rot90_ccw": np.rot90(raw, 1), "rot90_cw": np.rot90(raw, -1)}
    vals = {}
    for k, a in alts.items():
        h, w = min(H, a.shape[0]), min(W, a.shape[1])
        reg = np.zeros((H, W), bool)
        reg[:h, :w] = a[:h, :w]
        vals[k] = _mean_in(e, reg) if reg.any() else np.nan
    info["enh_alt"] = float(np.nanmax(list(vals.values()))) if np.isfinite(list(vals.values())).any() else np.nan
    info["enh_alt_detail"] = ";".join(f"{k}={v:.3f}" for k, v in vals.items())
    beaten = [k for k, v in vals.items() if np.isfinite(v) and not info["enh_in"] > v]
    if not info["enh_in"] > info["enh_bg"] or beaten:
        return mt, vt, info, (f"transposed SEG: orientation check failed (enhancement in {info['enh_in']:.3f}, "
                              f"slice median {info['enh_bg']:.3f}, {info['enh_alt_detail']})")
    return mt, vt, info, ""


def qc_png(x, m, path, title):
    """Transposed mask contour over the early channel (visual sign-off of the transposed / excluded visits)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for a, c, t in ((ax[0], 3, "pre"), (ax[1], 4, "early")):
        a.imshow(x[c], cmap="gray")
        if m.any():
            a.contour(m, levels=[0.5], colors="r", linewidths=0.8)
        a.set_title(t)
        a.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def one_visit(seg_folder, row, out, qc_dir=None):
    """Mask + VOI of the index centre slice; checks against the index row. Returns the masks_index row."""
    r = dict(pid=row["pid"], visit=row["visit"], voi_fallback=int(row.get("slice_rule") == "voi_fallback"),
             clamped=int(row.get("phase_source") == "clamped"), z_center=int(row["z_center"]), seg_transposed=0,
             seg_excluded=0)
    try:
        mask, voi = read_seg(seg_folder, seg_positions(seg_folder), return_voi=True)
        x = np.load(row["path"], mmap_mode="r")
        zm = np.where(mask.any(axis=(1, 2)))[0]
        checks = {"n_slices": (mask.shape[0], int(row["n_slices"])),
                  "ftv_voxels": (int(mask.sum()), int(row["ftv_voxels"])),
                  "z_start": (int(zm.min()) if len(zm) else -1, int(row["z_start"])),
                  "z_end": (int(zm.max()) if len(zm) else -1, int(row["z_end"])),
                  "shape": (tuple(mask.shape[1:]), tuple(x.shape[1:]))}
        bad = {k: v for k, v in checks.items() if v[0] != v[1]}
        if list(bad) == ["shape"] and bad["shape"][0] == bad["shape"][1][::-1]:
            g = seg_geometry(seg_folder)
            r.update(seg_rows=g["rows"], seg_cols=g["cols"], seg_spacing=str(g["spacing"]), seg_iop=str(g["iop"]))
            mask, voi, info, reason = check_transposed(mask, voi, x, row, g["spacing"])
            r.update(info)
            if qc_dir:
                z = r["z_center"]
                qc_png(np.asarray(x), mask[z] if info.get("orient_region") != "voi" else voi[z],
                       os.path.join(qc_dir, f"{r['pid']}_{r['visit']}_transposed.png"),
                       f"{r['pid']} {r['visit']} transposed SEG: {reason or 'accepted'}")
            if reason:
                r.update(seg_excluded=1, status=f"excluded: {reason}")
                return r
            r["seg_transposed"] = 1
        elif bad:
            raise ValueError(f"SEG does not match the index row: {bad}")
        z = r["z_center"]
        m = mask[z].astype(np.uint8)
        np.save(os.path.join(out, f"{r['pid']}_{r['visit']}_mask.npy"), m)
        r.update(h=m.shape[0], w=m.shape[1], area_px=int(m.sum()), has_voi=int(voi is not None))
        if m.any() and not (r["voi_fallback"] and voi is not None and voi[z].any()):
            (r["cy"], r["cx"]), r["roi_centre"] = centroid(m), "mask_centroid"
        elif voi is not None and voi[z].any():      # empty slice, or voi_fallback (a few voxels may be spurious)
            (r["cy"], r["cx"]), r["roi_centre"] = centroid(voi[z]), "voi_centre"
        else:
            r["cy"], r["cx"], r["roi_centre"] = (m.shape[0] - 1) / 2, (m.shape[1] - 1) / 2, "image_centre"
        if voi is not None:
            np.save(os.path.join(out, f"{r['pid']}_{r['visit']}_voi.npy"), voi[z].astype(np.uint8))
        r["status"] = "ok"
    except Exception as e:      # keep going; listed in visit_masks.csv
        r["status"] = f"error: {type(e).__name__}: {e}"
    return r


def fetch_local(manifest, source, dest):
    for r in manifest.to_dict("records"):
        src, dst = series_dir(source, r), series_dir(dest, r)
        if os.path.isdir(src) and not os.path.isdir(dst):
            shutil.copytree(src, dst)


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, help="folder with tensors_index.csv and idc_manifest.csv (00c)")
    ap.add_argument("--out", required=True, help="mask folder (not the tensor folder)")
    ap.add_argument("--dicom-dir", required=True, help="temporary SEG download folder (emptied per batch)")
    ap.add_argument("--source", help="local IDC-like tree to copy from instead of downloading (testing)")
    ap.add_argument("--batch-size", type=int, default=50, help="visits per download batch")
    ap.add_argument("--pids", nargs="+")
    ap.add_argument("--retry-excluded", action="store_true",
                    help="reprocess visits excluded by the transposed-SEG checks (e.g. after changing the checks)")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)
    if os.path.realpath(args.out) == os.path.realpath(args.tensors):
        raise SystemExit("--out must not be the tensor folder")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    index = index[(index.status == "ok") & (index.source == "idc") & index.visit.isin(VISITS)]
    if args.pids:
        index = index[index.pid.isin(args.pids)]
    man = pd.read_csv(os.path.join(args.tensors, "idc_manifest.csv"))
    man = man[(man.series_type == "mask") & man.visit.isin(VISITS)]
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.dicom_dir, exist_ok=True)
    run_dir = os.path.join(args.results, "02e_visit_masks", args.run_name)
    os.makedirs(os.path.join(run_dir, "qc"), exist_ok=True)       # PNGs of transposed / excluded SEGs
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    idx_path = os.path.join(args.out, "visit_masks.csv")
    prev = pd.read_csv(idx_path) if os.path.exists(idx_path) else pd.DataFrame(columns=COLS)
    fin = prev.status.astype(str).eq("ok") | (prev.status.astype(str).str.startswith("excluded")
                                              & (not args.retry_excluded))
    done = set(map(tuple, prev[fin][["pid", "visit"]].values))     # excluded visits are final, not retried
    todo = index[[(p, v) not in done for p, v in zip(index.pid, index.visit)]]
    todo = todo.merge(man.rename(columns={"PatientID": "pid"}), on=["pid", "visit"], how="left", validate="1:1")
    nomask = todo[todo.SeriesInstanceUID.isna()]
    rows = [dict(pid=r.pid, visit=r.visit, status="error: no mask series in idc_manifest.csv") for r in nomask.itertuples()]
    todo = todo[todo.SeriesInstanceUID.notna()].reset_index(drop=True)
    print(f"{len(index)} ok T1-T3 visits: {len(done)} done, {len(todo)} to process", flush=True)
    client = None
    if not args.source and len(todo):
        from ispy2pcr.data.idc_download import get_client
        client = get_client()
    keep = prev[[(p, v) not in set(zip(index.pid, index.visit)) or (p, v) in done
                 for p, v in zip(prev.pid, prev.visit)]] if len(prev) else prev
    for i in range(0, len(todo), args.batch_size):
        b = todo.iloc[i:i + args.batch_size]
        sel = b.rename(columns={"pid": "PatientID"})
        if args.source:
            fetch_local(sel, args.source, args.dicom_dir)
        else:
            try:
                download(client, sel, args.dicom_dir, progress=False)
            except Exception as e:      # incomplete series are reported per visit below
                print(f"  download error {type(e).__name__}: {e}")
        okd = downloaded_mask(sel, args.dicom_dir) if not args.source else [True] * len(sel)
        for (r, got) in zip(sel.to_dict("records"), okd):
            row = dict(r, pid=r["PatientID"])
            folder = series_dir(args.dicom_dir, r)
            rows.append(one_visit(folder, row, args.out, os.path.join(run_dir, "qc")) if got and os.path.isdir(folder)
                        else dict(pid=row["pid"], visit=row["visit"], status="error: SEG not downloaded"))
        for p in b.pid.unique():
            shutil.rmtree(os.path.join(args.dicom_dir, p), ignore_errors=True)
        res = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).reindex(columns=COLS)
        res.to_csv(idx_path, index=False)
        print(f"  {min(i + args.batch_size, len(todo))}/{len(todo)}", flush=True)
    res = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).reindex(columns=COLS)
    res.to_csv(idx_path, index=False)
    ok = res[res.status == "ok"]
    excl = res[res.status.astype(str).str.startswith("excluded")]
    s = dict(visits=len(res), ok=len(ok), seg_transposed=int(ok.seg_transposed.fillna(0).sum()),
             excluded=len(excl), failed=int(len(res) - len(ok) - len(excl)),
             roi_mask_centroid=int((ok.roi_centre == "mask_centroid").sum()),
             roi_voi_centre=int((ok.roi_centre == "voi_centre").sum()),
             roi_image_centre=int((ok.roi_centre == "image_centre").sum()),
             voi_fallback=int(ok.voi_fallback.sum()), clamped=int(ok.clamped.sum()))
    pd.DataFrame([s]).to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    print(pd.DataFrame([s]).to_string(index=False))
    for r in ok[ok.seg_transposed.fillna(0) == 1].itertuples():
        print(f"TRANSPOSED SEG {r.pid} {r.visit}: accepted (FTV {r.ftv_ml_recomputed:.3f} ml = index; enhancement "
              f"in {r.enh_in:.3f}, untransposed {r.enh_alt:.3f}, slice median {r.enh_bg:.3f})")
    for r in excl.itertuples():
        print(f"EXCLUDED {r.pid} {r.visit} (absent for images / kinetics, seg_excluded = 1): {r.status}")
    for r in res[(res.status != "ok") & ~res.status.astype(str).str.startswith("excluded")].itertuples():
        print(f"FAILED {r.pid} {r.visit}: {r.status}")
    return int(s["failed"])


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
