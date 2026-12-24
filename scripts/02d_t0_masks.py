# %% [markdown]
# # Step 2d — Central-slice tumour mask of every T0 tensor (for tumour-centred ROIs, step 05c)
#
# For every patient with an ok BreastDCEDL T0 tensor (02c), rebuilds the CBMS input from the crop with the same code
# (build_25d_crop) and keeps the mask of the central slice. The rebuilt tensor must be IDENTICAL to the saved
# <pid>_T0.npy (tensor_match): this checks that the mask belongs to that tensor (same pid, slices and orientation).
# No label is read. Masks go to a separate folder (--out), never into the tensor folder / tensors_index.csv.
#
# Usage:
#     python scripts/02d_t0_masks.py --crop $DATA_ROOT/zenodo --tensors $DATA_ROOT/tensors \
#         --meta $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv --out $DATA_ROOT/t0_masks
# Outputs: <out>/<pid>_T0_mask.npy (uint8, H x W, central slice), <out>/masks_index.csv (pid, h, w, area_px,
#          cy, cx = centroid, bbox, tensor_match, status); results/02d_t0_masks/<run_name>/{config.json, summary.csv}
# Exit code 1 if any patient failed or its tensor does not match.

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


def one(job):
    pid, entry, meta, tensors, out = job
    row = dict(pid=pid)
    try:
        x, mask_c, _, info = build_25d_crop(entry, meta)
        saved = np.load(os.path.join(tensors, f"{pid}_T0.npy"))
        row["tensor_match"] = bool(saved.shape == x.shape and np.array_equal(saved, x))
        cy, cx = centroid(mask_c)
        ys, xs = np.where(mask_c)
        row.update(h=mask_c.shape[0], w=mask_c.shape[1], area_px=int(mask_c.sum()), cy=cy, cx=cx,
                   y_min=int(ys.min()), y_max=int(ys.max()), x_min=int(xs.min()), x_max=int(xs.max()),
                   z_center=info["z_center"])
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
    ap.add_argument("--pids", nargs="+", help="only these patients (testing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)
    if os.path.realpath(args.out) == os.path.realpath(args.tensors):
        raise SystemExit("--out must not be the tensor folder")
    meta = pd.read_csv(args.meta)
    meta = meta[meta.dataset == "spy2"].set_index("pid")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    t0 = index[(index.visit == "T0") & (index.status == "ok") & (index.source == "breastdcedl")]
    pids = sorted(set(t0.pid) & set(meta.index))
    if args.pids:
        pids = [p for p in pids if p in set(args.pids)]
    crop = index_crop(args.crop)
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
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "masks_index.csv"), index=False)
    bad = res[(res.status != "ok") | ~res.get("tensor_match", pd.Series(False, index=res.index)).fillna(False)
              .astype(bool)]
    summary = pd.DataFrame([dict(patients=len(res), ok=int((res.status == "ok").sum()),
                                 tensor_match=int(res.get("tensor_match", pd.Series(dtype=bool)).fillna(False).sum()),
                                 failed=len(bad))])
    summary.to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
    if "area_px" in res:
        print(f"central-slice mask area (px): median {res.area_px.median():.0f}, min {res.area_px.min():.0f}, "
              f"max {res.area_px.max():.0f}; bbox height max {(res.y_max - res.y_min + 1).max():.0f}, "
              f"width max {(res.x_max - res.x_min + 1).max():.0f}")
    for r in bad.itertuples():
        print(f"FAILED {r.pid}: {r.status} (tensor_match={getattr(r, 'tensor_match', None)})")
    return len(bad)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
