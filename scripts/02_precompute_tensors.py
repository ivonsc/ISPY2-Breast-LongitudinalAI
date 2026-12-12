"""Step 2 — Build CBMS-style 2.5D inputs (9 channels = 3 slices x 3 phases) for every patient and
visit downloaded from IDC, and save them as .npy plus a QC image.

Reads the manifest written by 00_download_longitudinal.py. Resumable: existing outputs are skipped.

Usage (local test):
    python scripts/02_precompute_tensors.py --idc $DATA_ROOT/idc_ispy2 --out $DATA_ROOT/tensors --workers 4
Outputs:
    <out>/<PatientID>_<visit>.npy          float32 (9, 256, 256)
    <out>/qc/<PatientID>_<visit>.png        centre slice, 3 phases, mask contour
    <out>/tensors_index.csv                 one row per patient-visit: status, z-centre, mask volume, ...
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ispy2pcr.data.idc_dicom import build_25d  # noqa: E402


def series_folder(root, r, modality):
    return os.path.join(root, r["PatientID"], r["StudyInstanceUID"], f"{modality}_{r['SeriesInstanceUID']}")


def save_qc(path, x, mask_c, k, n_ph, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = k // 2
    fig, ax = plt.subplots(1, n_ph, figsize=(3 * n_ph, 3.2))
    for j in range(n_ph):
        img = x[c * n_ph + j]
        ax[j].imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        ax[j].contour(mask_c, levels=[0.5], colors="r", linewidths=0.6)
        ax[j].set_title(f"phase {j}", fontsize=8)
        ax[j].axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def process(job):
    pid, visit, dce, seg, out, phases, k, qc = job
    npy = os.path.join(out, f"{pid}_{visit}.npy")
    row = dict(pid=pid, visit=visit, path=npy)
    if os.path.exists(npy):
        row["status"] = "exists"
        return row
    try:
        x, mask_c, info = build_25d(dce, seg, phases=phases, k=k)
        np.save(npy, x)
        if qc:
            save_qc(os.path.join(out, "qc", f"{pid}_{visit}.png"), x, mask_c, k, len(phases),
                    f"{pid} {visit} | z={info['z_center']} | {info['mask_volume_ml']:.1f} ml")
        row.update(info, status="ok")
    except Exception as e:  # keep going; failures are listed in the index
        row.update(status=f"error: {type(e).__name__}: {e}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idc", required=True, help="folder with IDC downloads and manifest.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", type=int, nargs="+", default=[0, 1, 2],
                    help="TemporalPositionIdentifier values to use (0 = pre-contrast)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-qc", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "qc"), exist_ok=True)

    m = pd.read_csv(os.path.join(args.idc, "manifest.csv"))
    jobs = []
    for (pid, visit), g in m.groupby(["PatientID", "visit"]):
        types = dict(zip(g.series_type, g.to_dict("records")))
        if not {"dce", "mask"} <= set(types):
            continue
        jobs.append((pid, visit, series_folder(args.idc, types["dce"], "MR"),
                     series_folder(args.idc, types["mask"], "SEG"),
                     args.out, tuple(args.phases), args.k, not args.no_qc))
    print(f"{len(jobs)} patient-visits to process with {args.workers} workers")

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}")

    idx_path = os.path.join(args.out, "tensors_index.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(idx_path):
        old = pd.read_csv(idx_path)
        new = pd.concat([old[~old.set_index(["pid", "visit"]).index.isin(
            new[new.status != "exists"].set_index(["pid", "visit"]).index)], new[new.status != "exists"]])
    new.sort_values(["pid", "visit"]).to_csv(idx_path, index=False)
    print(new.status.str.split(":").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
