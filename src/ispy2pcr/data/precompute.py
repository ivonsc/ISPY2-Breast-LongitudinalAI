"""Step-02 core: IDC DICOM series of one patient-visit -> CBMS 2.5D tensor (.npy), QC PNG and index row.

Shared by scripts/02_precompute_tensors.py (whole download at once), scripts/00c_stream_idc.py
(download, process and delete in batches of patients) and scripts/02c_tensors_breastdcedl.py (T0 from
the BreastDCEDL crop)."""
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from ispy2pcr.data.breastdcedl import build_25d_crop
from ispy2pcr.data.idc_dicom import MIN_FTV_ML, build_25d
from ispy2pcr.data.idc_download import series_dir

PHASE_NAMES = ("pre", "early", "late")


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


def build_and_save(row, build, k, qc, overwrite):
    """Run `build()` -> (x, mask_c, voi_c, info), save QC + .npy and return the completed index row."""
    npy, pid, visit = row["path"], row["pid"], row["visit"]
    if os.path.exists(npy) and not overwrite:
        row["status"] = "exists"
        return row
    try:
        x, mask_c, voi_c, info = build()
        row.update(info)
        if qc:
            ph = f"{info['phase_pre']},{info['phase_early']},{info['phase_late']}"
            save_qc(os.path.join(os.path.dirname(npy), "qc", f"{pid}_{visit}.png"), x, mask_c, voi_c, k,
                    f"{pid} {visit} ({row['source']}) | phases {ph} ({row['phase_source']}) | z={info['z_center']} "
                    f"[{info['slice_rule']}]\nslice area {info['slice_area_mm2']:.0f} mm² | "
                    f"FTV {info['ftv_ml']:.2f} ml")
        tmp = npy[:-4] + ".tmp.npy"
        np.save(tmp, x)                     # only after QC succeeded; atomic rename, never half-written
        os.replace(tmp, npy)
        row["status"] = "ok"
    except Exception as e:  # keep going; failures are listed in the index
        row["status"] = f"error: {type(e).__name__}: {e}"
        if overwrite and os.path.exists(npy):   # do not leave an old tensor next to an error row
            os.remove(npy)
    return row


def process(job):
    """One patient-visit from IDC DICOM (steps 02 and 00c)."""
    pid, visit, dce, seg, out, phases, phase_source, k, min_voxels, min_ftv_ml, qc, overwrite = job
    row = dict(pid=pid, visit=visit, path=os.path.join(out, f"{pid}_{visit}.npy"), source="idc",
               phase_source=phase_source)
    def build():    # T1-T3 take the T0 phases; if a later visit lacks one, the nearest one ("clamped")
        out = build_25d(dce, seg, phases=phases, k=k, slice_rule=slice_rule_for(visit), min_voxels=min_voxels,
                        min_ftv_ml=min_ftv_ml, clamp_missing=visit != "T0")
        if out[3]["phases_clamped"]:
            row["phase_source"] = "clamped"
        return out
    return build_and_save(row, build, k, qc, overwrite)


def process_crop(job):
    """T0 of one patient from the BreastDCEDL crop (step 02c)."""
    pid, entry, meta, out, qc = job
    row = dict(pid=pid, visit="T0", path=os.path.join(out, f"{pid}_T0.npy"), source="breastdcedl",
               phase_source="breastdcedl")
    return build_and_save(row, lambda: build_25d_crop(entry, meta), 3, qc, overwrite=True)


def lock(path, what):
    """Exclusive non-blocking flock on <path>/.stream.lock; returns (file, warning or None)."""
    f = open(os.path.join(path, ".stream.lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another run (00c_stream_idc or 02c_tensors_breastdcedl) is using {what} {path}")
    except OSError as e:            # some network file systems do not support flock
        return f, f"WARNING: could not lock {path} ({e}); do not start two runs on the same {what}"
    return f, None


def make_jobs(idc_root, manifest, out, phase_table, k=3, min_voxels=50, min_ftv_ml=MIN_FTV_ML, qc=True,
              overwrite=False):
    """One job per patient-visit of `manifest` that has both a DCE and a mask series."""
    jobs = []
    for (pid, visit), g in manifest.groupby(["PatientID", "visit"]):
        types = dict(zip(g.series_type, g.to_dict("records")))
        if not {"dce", "mask"} <= set(types):
            continue
        phases = phase_table.get(pid)
        source = "breastdcedl" if phases is not None else "default"
        jobs.append((pid, visit, series_dir(idc_root, types["dce"]), series_dir(idc_root, types["mask"]),
                     out, phases, source,
                     k, min_voxels, min_ftv_ml, qc, overwrite))
    return jobs


def run_jobs(jobs, workers=1, progress_every=50, func=process):
    """Run `func` on every job (in parallel if workers > 1); returns the list of index rows."""
    rows = []
    if workers <= 1:
        results = map(func, jobs)
        ex = None
    else:
        ex = ProcessPoolExecutor(max_workers=workers)
        results = (f.result() for f in as_completed([ex.submit(func, j) for j in jobs]))
    for i, r in enumerate(results, 1):
        rows.append(r)
        if progress_every and (i % progress_every == 0 or i == len(jobs)):
            print(f"  {i}/{len(jobs)}")
    if ex is not None:
        ex.shutdown()
    return rows


def update_index(out, rows):
    """Merge new rows into <out>/tensors_index.csv (rows with status 'exists' do not replace old ones)."""
    idx_path = os.path.join(out, "tensors_index.csv")
    new = pd.DataFrame(rows)
    if new.empty:
        return pd.read_csv(idx_path) if os.path.exists(idx_path) else new
    done = new[new.status != "exists"]
    if os.path.exists(idx_path):
        old = pd.read_csv(idx_path)
        keep = ~old.set_index(["pid", "visit"]).index.isin(done.set_index(["pid", "visit"]).index)
        new = pd.concat([old[keep], done])
    new = new.sort_values(["pid", "visit"]).reset_index(drop=True)
    tmp = idx_path + ".tmp"
    new.to_csv(tmp, index=False)
    os.replace(tmp, idx_path)                      # atomic: an interrupted run never truncates the index
    return new


def rule_counts(index):
    """visit x slice_rule table of the patient-visits with status ok."""
    ok = index[index.status == "ok"] if len(index) else index
    if not len(ok):
        return pd.DataFrame()
    return ok.groupby(["visit", "slice_rule"]).size().unstack(fill_value=0)
