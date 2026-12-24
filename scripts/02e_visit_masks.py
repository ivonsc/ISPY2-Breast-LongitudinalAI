# %% [markdown]
# # Step 2e — Central-slice tumour masks of the I-SPY2 T1–T3 visits (SEG only, streamed from IDC)
#
# Steps 02 / 00c kept only the 2.5D tensors of T1–T3, not their masks. This step downloads ONLY the "Analysis Mask"
# SEG of every ok T1–T3 visit of tensors_index.csv (~3 GB in all, no DCE), in batches, and saves the mask of the
# tensor's centre slice (z_center of the index), on the tensor grid, then deletes the DICOM.
# Slice positions come from the SEG frames themselves (sorted along the slice normal), which reproduces the step-02
# mask exactly (checked on ACRIN-6698-102212 T0-T3: same n_slices, ftv_voxels and centre-slice mask). Every visit is
# checked against its index row: n_slices, ftv_voxels, z_start / z_end, H x W of the tensor; a mismatch is an error
# (the visit gets no mask; never silently realigned).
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
        "has_voi", "status"]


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


def one_visit(seg_folder, row, out):
    """Mask + VOI of the index centre slice; checks against the index row. Returns the masks_index row."""
    r = dict(pid=row["pid"], visit=row["visit"], voi_fallback=int(row.get("slice_rule") == "voi_fallback"),
             clamped=int(row.get("phase_source") == "clamped"), z_center=int(row["z_center"]))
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
        if bad:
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
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    idx_path = os.path.join(args.out, "visit_masks.csv")
    prev = pd.read_csv(idx_path) if os.path.exists(idx_path) else pd.DataFrame(columns=COLS)
    done = set(map(tuple, prev[prev.status == "ok"][["pid", "visit"]].values))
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
            rows.append(one_visit(folder, row, args.out) if got and os.path.isdir(folder)
                        else dict(pid=row["pid"], visit=row["visit"], status="error: SEG not downloaded"))
        for p in b.pid.unique():
            shutil.rmtree(os.path.join(args.dicom_dir, p), ignore_errors=True)
        res = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).reindex(columns=COLS)
        res.to_csv(idx_path, index=False)
        print(f"  {min(i + args.batch_size, len(todo))}/{len(todo)}", flush=True)
    res = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).reindex(columns=COLS)
    res.to_csv(idx_path, index=False)
    ok = res[res.status == "ok"]
    s = dict(visits=len(res), ok=len(ok), failed=int((res.status != "ok").sum()),
             roi_mask_centroid=int((ok.roi_centre == "mask_centroid").sum()),
             roi_voi_centre=int((ok.roi_centre == "voi_centre").sum()),
             roi_image_centre=int((ok.roi_centre == "image_centre").sum()),
             voi_fallback=int(ok.voi_fallback.sum()), clamped=int(ok.clamped.sum()))
    pd.DataFrame([s]).to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    print(pd.DataFrame([s]).to_string(index=False))
    for r in res[res.status != "ok"].itertuples():
        print(f"FAILED {r.pid} {r.visit}: {r.status}")
    return int(s["failed"])


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
