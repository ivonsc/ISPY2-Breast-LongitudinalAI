# %% [markdown]
# # Step 2 — IDC DICOM → CBMS-style 2.5D tensors
#
# 9 channels = 3 slices (z-1, z, z+1) x 3 phases (pre, post_early, post_late), for every patient
# and visit downloaded from IDC. Reads the manifest written by 00_download_longitudinal.py.
#
# Rules:
# - **Phases per patient** from the BreastDCEDL metadata (`pre`, `post_early`, `post_late`), the
#   same TemporalPositionIdentifiers for T0–T3. Patients missing from the metadata use
#   (0, 2, n_times-2) and are flagged `phase_source="default"`.
# - **Centre slice** on the IDC VOLSER mask (never the CSV mask_start/mask_end, which live on the
#   z-cropped BreastDCEDL grid): T0 = mask midpoint (CBMS rule), T1–T3 = slice of maximum tumour
#   area. If the whole mask has < --min-voxels voxels (technical minimum) or FTV < --min-ftv-ml
#   (0.5 ml, fixed on 2026-12-13 after visual inspection of 1 patient, before any pCR result; not
#   tuned afterwards): centre of the VOI box (`slice_rule="voi_fallback"`).
# - The .npy is written only after the QC image, so a failed QC leaves no tensor behind.
#
# Usage:
#     python scripts/02_precompute_tensors.py --idc $DATA_ROOT/idc_ispy2 --out $DATA_ROOT/tensors \
#         --meta $DATA_ROOT/BreastDCEDL_metadata_min_crop.csv --workers 4
# Outputs:
#     <out>/<PatientID>_<visit>.npy   float32 (9, 256, 256)
#     <out>/qc/<PatientID>_<visit>.png centre slice, 3 phases, mask (red) and VOI box (yellow)
#     <out>/tensors_index.csv          one row per patient-visit
#     <out>/config.json

# %%
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ispy2pcr.data.idc_dicom import MIN_FTV_ML, build_25d  # noqa: E402

PHASE_NAMES = ("pre", "early", "late")


def series_folder(root, r, modality):
    return os.path.join(root, r["PatientID"], r["StudyInstanceUID"], f"{modality}_{r['SeriesInstanceUID']}")


def load_phase_table(meta_csv):
    """pid -> (pre, post_early, post_late) from the BreastDCEDL metadata."""
    m = pd.read_csv(meta_csv)
    if m.pid.duplicated().any():
        raise ValueError(f"duplicated pids in {meta_csv}")
    cols = ["pre", "post_early", "post_late"]
    m = m.dropna(subset=cols)
    return {r.pid: tuple(int(r[c]) for c in cols) for _, r in m.iterrows()}


def slice_rule_for(visit):
    return "mask_midpoint" if visit == "T0" else "max_area"


# %%
def save_qc(path, x, mask_c, voi_c, k, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_ph = len(PHASE_NAMES)
    c = k // 2
    fig, ax = plt.subplots(1, n_ph, figsize=(3 * n_ph, 3.4))
    for j in range(n_ph):
        img = x[c * n_ph + j]
        ax[j].imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        if voi_c is not None and voi_c.any():
            ax[j].contour(voi_c, levels=[0.5], colors="y", linewidths=0.6)
        if mask_c.any():
            ax[j].contour(mask_c, levels=[0.5], colors="r", linewidths=0.6)
        ax[j].set_title(PHASE_NAMES[j], fontsize=8)
        ax[j].axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def process(job):
    pid, visit, dce, seg, out, phases, phase_source, k, min_voxels, min_ftv_ml, qc, overwrite = job
    npy = os.path.join(out, f"{pid}_{visit}.npy")
    row = dict(pid=pid, visit=visit, path=npy, phase_source=phase_source)
    if os.path.exists(npy) and not overwrite:
        row["status"] = "exists"
        return row
    try:
        x, mask_c, voi_c, info = build_25d(dce, seg, phases=phases, k=k,
                                           slice_rule=slice_rule_for(visit), min_voxels=min_voxels,
                                           min_ftv_ml=min_ftv_ml)
        row.update(info)
        if qc:
            ph = f"{info['phase_pre']},{info['phase_early']},{info['phase_late']}"
            save_qc(os.path.join(out, "qc", f"{pid}_{visit}.png"), x, mask_c, voi_c, k,
                    f"{pid} {visit} | phases {ph} ({phase_source}) | z={info['z_center']} "
                    f"[{info['slice_rule']}]\nslice area {info['slice_area_mm2']:.0f} mm² | "
                    f"FTV {info['ftv_ml']:.2f} ml")
        np.save(npy, x)                     # only after QC succeeded
        row["status"] = "ok"
    except Exception as e:  # keep going; failures are listed in the index
        row["status"] = f"error: {type(e).__name__}: {e}"
    return row


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--idc", required=True, help="folder with IDC downloads and manifest.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True,
                    help="BreastDCEDL metadata CSV (pid, pre, post_early, post_late)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-voxels", type=int, default=50,
                    help="technical minimum: below this many tumour voxels use the VOI-box centre")
    ap.add_argument("--min-ftv-ml", type=float, default=MIN_FTV_ML,
                    help="below this FTV (ml) use the VOI-box centre; 0.5 ml fixed a priori "
                         "(2026-12-13), do not tune on results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="recompute existing .npy")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)
    os.makedirs(os.path.join(args.out, "qc"), exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    phase_table = load_phase_table(args.meta)
    m = pd.read_csv(os.path.join(args.idc, "manifest.csv"))
    jobs = []
    for (pid, visit), g in m.groupby(["PatientID", "visit"]):
        types = dict(zip(g.series_type, g.to_dict("records")))
        if not {"dce", "mask"} <= set(types):
            continue
        phases = phase_table.get(pid)
        source = "breastdcedl" if phases is not None else "default"
        jobs.append((pid, visit, series_folder(args.idc, types["dce"], "MR"),
                     series_folder(args.idc, types["mask"], "SEG"), args.out, phases, source,
                     args.k, args.min_voxels, args.min_ftv_ml, not args.no_qc, args.overwrite))
    n_def = len({j[0] for j in jobs if j[6] == "default"})
    print(f"{len(jobs)} patient-visits to process with {args.workers} workers "
          f"({n_def} patients not in metadata -> default phases 0,2,n_times-2)")

    rows = []
    if args.workers <= 1:
        results = map(process, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=args.workers)
        results = (f.result() for f in as_completed([ex.submit(process, j) for j in jobs]))
    for i, r in enumerate(results, 1):
        rows.append(r)
        if i % 50 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)}")
    if args.workers > 1:
        ex.shutdown()

    idx_path = os.path.join(args.out, "tensors_index.csv")
    new = pd.DataFrame(rows)
    done = new[new.status != "exists"]
    if os.path.exists(idx_path):
        old = pd.read_csv(idx_path)
        keep = ~old.set_index(["pid", "visit"]).index.isin(done.set_index(["pid", "visit"]).index)
        new = pd.concat([old[keep], done])
    new.sort_values(["pid", "visit"]).to_csv(idx_path, index=False)
    print(new.status.str.split(":").str[0].value_counts().to_string())
    ok = new[new.status == "ok"]
    if len(ok):
        print("visits per slice_rule (status ok):")
        print(ok.groupby(["visit", "slice_rule"]).size().unstack(fill_value=0).to_string())
    return new


if __name__ == "__main__":
    main()
