# %% [markdown]
# # Step 2d — Central-slice tumour mask of every T0 tensor (for tumour-centred ROIs, step 05c)
#
# For every patient with an ok BreastDCEDL T0 tensor (02c), rebuilds the CBMS input from the crop with the same code
# (build_25d_crop) and keeps the mask of the central slice. The rebuilt tensor must be IDENTICAL to the saved
# <pid>_T0.npy (tensor_match): this checks that the mask belongs to that tensor (same pid, slices and orientation).
# No label is read. Masks go to a separate folder (--out), never into the tensor folder / tensors_index.csv.
# ROI centre = centroid of the central-slice mask. Fallback (fixed 2026-12-24, before any ROI result): if that slice
# is empty (a mask discontinuous in z whose midpoint falls in a gap: ISPY2-111674 test, ISPY2-120001 train on
# rdlab), the centre of the BreastDCEDL crop ((H-1)/2, (W-1)/2; the crop is cut around the lesion; no VOI exists
# for the crop T0), with roi_fallback=1 and an all-zero mask. Those patients are kept (never excluded) and warned.
# The summary also counts the central-slice bounding boxes larger than --roi-sizes (tumours cut by such a window).
#
# Usage:
#     python scripts/02d_t0_masks.py --crop $DATA_ROOT/zenodo --tensors $DATA_ROOT/tensors \
#         --meta $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv --out $DATA_ROOT/t0_masks
# Outputs: <out>/<pid>_T0_mask.npy (uint8, H x W, central slice), <out>/masks_index.csv (pid, h, w, area_px,
#          cy, cx = ROI centre, roi_fallback, bbox, tensor_match, status);
#          results/02d_t0_masks/<run_name>/{config.json, summary.csv}
# Exit code 1 if any patient failed or its tensor does not match (a roi_fallback is not a failure).
# No patient to process (no ok BreastDCEDL T0 tensor of --dataset in --tensors): refused with counts, and
# masks_index.csv is written with its columns but no rows (2026-12-26: before, a header-only file without pid was
# left behind and step 07 failed later with KeyError 'pid'). masks_index.csv always has the columns INDEX_COLS (pid, status first).

# %%
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.breastdcedl import build_25d_crop, index_crop  # noqa: E402
from ispy2pcr.data.roi import centroid  # noqa: E402


INDEX_COLS = ["pid", "status", "tensor_match", "h", "w", "area_px", "z_center", "z_start", "z_end", "cy", "cx",
              "roi_fallback", "roi_centre", "y_min", "y_max", "x_min", "x_max", "bbox_h", "bbox_w"]


def one(job):
    pid, entry, meta, tensors, out = job
    row = dict(pid=pid)
    try:
        x, mask_c, _, info = build_25d_crop(entry, meta)
        saved = np.load(os.path.join(tensors, f"{pid}_T0.npy"))
        row["tensor_match"] = bool(saved.shape == x.shape and np.array_equal(saved, x))
        h, w = mask_c.shape
        row.update(h=h, w=w, area_px=int(mask_c.sum()), z_center=info["z_center"], z_start=info["z_start"],
                   z_end=info["z_end"])
        if mask_c.any():
            cy, cx = centroid(mask_c)
            ys, xs = np.where(mask_c)
            row.update(cy=cy, cx=cx, roi_fallback=0, roi_centre="mask_centroid", y_min=int(ys.min()),
                       y_max=int(ys.max()), x_min=int(xs.min()), x_max=int(xs.max()),
                       bbox_h=int(ys.max() - ys.min() + 1), bbox_w=int(xs.max() - xs.min() + 1))
        else:       # empty central slice: centre of the BreastDCEDL crop
            row.update(cy=(h - 1) / 2, cx=(w - 1) / 2, roi_fallback=1, roi_centre="crop_centre")
        tmp = os.path.join(out, f"{pid}_T0_mask.tmp.npy")
        np.save(tmp, mask_c.astype(np.uint8))
        os.replace(tmp, os.path.join(out, f"{pid}_T0_mask.npy"))
        row["status"] = "ok"
    except Exception as e:
        row["status"] = f"error: {type(e).__name__}: {e}"
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="unpacked BreastDCEDL crop (as 02c --crop)")
    ap.add_argument("--tensors", required=True, help="tensor folder of 02c (tensors_index.csv, <pid>_T0.npy)")
    ap.add_argument("--meta", required=True, help="BreastDCEDL metadata CSV")
    ap.add_argument("--out", required=True, help="mask folder (separate from --tensors)")
    ap.add_argument("--dataset", choices=["spy2", "spy1"], default="spy2", help="spy1 = I-SPY1 (step 07)")
    ap.add_argument("--pids", nargs="+", help="only these patients (testing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--roi-sizes", type=int, nargs="+", default=[96, 128], help="bbox sizes to count in the summary")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)
    if os.path.realpath(args.out) == os.path.realpath(args.tensors):
        raise SystemExit("--out must not be the tensor folder")
    meta = pd.read_csv(args.meta)
    meta = meta[meta.dataset == args.dataset].set_index("pid")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    t0 = index[(index.visit == "T0") & (index.status == "ok") & (index.source == "breastdcedl")]
    pids = sorted(set(t0.pid) & set(meta.index))
    if args.pids:
        pids = [p for p in pids if p in set(args.pids)]
    if not pids:
        os.makedirs(args.out, exist_ok=True)        # replace any stale header-only index: full columns, no rows
        pd.DataFrame(columns=INDEX_COLS).to_csv(os.path.join(args.out, "masks_index.csv"), index=False)
        st = index[index.visit == "T0"].groupby(["source", "status"]).size() if len(index) else "empty index"
        raise SystemExit(f"no patient to process: {len(meta)} {args.dataset} patients in --meta, {len(t0)} ok "
                         f"BreastDCEDL T0 rows in {args.tensors}/tensors_index.csv, {len(set(t0.pid) & set(meta.index))} "
                         f"in both (e.g. meta {sorted(meta.index)[:2]}, index {sorted(t0.pid)[:2]}). T0 rows by "
                         f"source / status:\n{st}\nRun 02c --dataset {args.dataset} into --tensors first. "
                         "masks_index.csv has no rows.")
    crop = index_crop(args.crop, dataset=args.dataset)
    os.makedirs(args.out, exist_ok=True)
    run_dir = os.path.join(args.results, "02d_t0_masks", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    jobs = [(p, crop.get(p), meta.loc[p].to_dict(), args.tensors, args.out) for p in pids]
    print(f"{len(jobs)} T0 masks with {args.workers} workers", flush=True)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(one, jobs, chunksize=8))
    else:
        rows = [one(j) for j in jobs]
    res = pd.DataFrame(rows).reindex(columns=INDEX_COLS)        # fixed columns, even if every patient failed
    res.to_csv(os.path.join(args.out, "masks_index.csv"), index=False)
    match = res.tensor_match.astype("boolean").fillna(False).astype(bool)
    bad = res[(res.status != "ok") | ~match]
    ok = res[res.status == "ok"]
    fb = ok[ok.roi_fallback == 1]
    side = ok[["bbox_h", "bbox_w"]].max(axis=1)
    s = dict(patients=len(res), ok=len(ok), tensor_match=int(match.sum()), failed=len(bad), roi_fallback=len(fb),
             roi_fallback_pids=" ".join(fb.pid))
    for S in args.roi_sizes:
        s[f"bbox_gt_{S}"] = int((side > S).sum())
    pd.DataFrame([s]).to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    print(pd.DataFrame([s]).drop(columns="roi_fallback_pids").to_string(index=False))
    with_mask = ok[ok.roi_fallback == 0]
    if len(with_mask):
        print(f"central-slice mask area (px, non-empty): median {with_mask.area_px.median():.0f}, "
              f"min {with_mask.area_px.min():.0f}, max {with_mask.area_px.max():.0f}; bbox max "
              f"{with_mask.bbox_h.max():.0f} x {with_mask.bbox_w.max():.0f}")
        for S in args.roi_sizes:
            n = int((side > S).sum())
            print(f"bbox larger than {S} px (height or width): {n} / {len(with_mask)} ({n / len(with_mask):.1%}): "
                  f"a {S} x {S} window cuts these tumours")
    for r in fb.itertuples():
        print(f"WARNING: {r.pid}: empty mask on the central slice z={r.z_center} (mask z {r.z_start}-{r.z_end}, "
              f"discontinuous): ROI centred on the crop centre (roi_fallback=1); patient kept")
    for r in bad.itertuples():
        print(f"FAILED {r.pid}: {r.status} (tensor_match={getattr(r, 'tensor_match', None)})")
    return len(bad)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
