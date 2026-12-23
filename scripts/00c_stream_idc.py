# %% [markdown]
# # Step 0c — Stream I-SPY2 T1–T3 from IDC in batches: download → tensors (step 02) → delete DICOM
#
# T0 is not taken from IDC but from the BreastDCEDL crop (the CBMS input, step 02c). Before streaming,
# --validate-t0 N (default 20) downloads the IDC T0 of N random patients and runs step 02b on them, to
# check that IDC and BreastDCEDL are the same images (tensors in <out>/validate_t0/, not in <out>).
# IDC patients without metadata (no pCR, no split: 117 over T0–T3, only 3 of them with T1–T3) are
# skipped unless --include-unlabelled.
#
# The DICOM (T1–T3: ~221 GB, 806 patients) do not fit in the 100 GB rdlab quota. This script
# keeps only one batch of DICOM on disk at a time (~8 GB for 30 patients, ~18 GB worst case):
#   for each batch of --batch-size patients:
#     1. download the DCE + Analysis Mask series of the visits that still lack a tensor
#     2. run the step-02 core (src/ispy2pcr/data/precompute.py, same code as 02_precompute_tensors.py)
#     3. check that every visit has its .npy and an `ok` row in tensors_index.csv
#     4. delete the batch DICOM (also when a patient failed: failures are logged, not kept on disk)
#
# Resumable: patients whose visits all have a tensor are skipped. Patients that failed in step 02 are
# listed in <out>/stream_failed.csv and skipped on later runs unless --retry-failed. Series that could
# not be downloaded (retried after 1 and 5 min) and disk/quota errors leave the patient pending: the
# same command retries it. The run stops after 3 batches in a row without any finished patient.
# Exit code 1 if patients are pending or failed. The step-02 parameters
# (k, min_voxels, min_ftv_ml, meta) are stored in <out>/stream_config.json and a resume with different
# values is refused, so all tensors in <out> are built with the same settings.
#
# Run on the rdlab LOGIN node (internet needed) inside tmux, normally through 00_download_all.sh.
# Retrying failed patients (--retry-failed): slurm/00c_retry_failed.sbatch on node101 (MemoryError on login).
#     python scripts/00c_stream_idc.py --out $DATA_ROOT/tensors --dicom-dir $DATA_ROOT/idc_tmp \
#         --meta $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv \
#         --crop $DATA_ROOT/zenodo --run-name full
#     python scripts/00c_stream_idc.py ... --limit 2 --run-name test2     # first 2 patients only
# Outputs:
#     <out>/<pid>_<visit>.npy, <out>/qc/*.png, <out>/tensors_index.csv     (as step 02)
#     <out>/idc_manifest.csv, <out>/stream_config.json, <out>/stream_failed.csv
#     results/00c_stream_idc/<run_name>/{config.json, stream.log, batches.csv, summary.json,
#                                        visit_coverage.csv}
#     <out>/validate_t0/{geometry.csv, correlations.csv, tensors_index.csv, *.npy, qc/}

# %%
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.breastdcedl import index_crop  # noqa: E402
from ispy2pcr.data.idc_dicom import MIN_FTV_ML  # noqa: E402
from ispy2pcr.data.idc_download import (build_manifest, download, downloaded_mask,  # noqa: E402
                                        get_client, series_dir)
from ispy2pcr.data.precompute import (load_phase_table, lock, make_jobs, rule_counts,  # noqa: E402
                                      run_jobs, update_index)

_spec = importlib.util.spec_from_file_location(
    "step02b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02b_validate_breastdcedl.py"))
step02b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step02b)

STEP02_KEYS = ("k", "min_voxels", "min_ftv_ml", "meta")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
STEP02_CODE = ("ispy2pcr/data/idc_dicom.py", "ispy2pcr/data/precompute.py")
DICOM_MARKER = ".00c_dicom_tmp"
VALID_MIN = 0.99     # T0 validation: minimum Pearson r (every channel) and mask Dice; fixed a priori


RETRY_WAITS = (60, 300)     # seconds before downloading again the series still missing
MAX_BAD_BATCHES = 3         # consecutive batches without any finished patient -> stop (network, quota...)


# %%
class Log:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg=""):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def required_visits(manifest):
    """pid -> set of visits that have both a DCE and a mask series (the tensors we must build)."""
    ok = manifest.groupby(["PatientID", "visit"]).series_type.agg(lambda s: {"dce", "mask"} <= set(s))
    ok = ok[ok]
    req = {}
    for pid, visit in ok.index:
        req.setdefault(pid, set()).add(visit)
    return req


def done_visits(out, index):
    """pid -> set of visits with an `ok` index row AND the .npy on disk."""
    done = {}
    if index is None or not len(index):
        return done
    for r in index[index.status == "ok"].itertuples():
        if os.path.exists(os.path.join(out, f"{r.pid}_{r.visit}.npy")):
            done.setdefault(r.pid, set()).add(r.visit)
    return done


def read_index(out):
    p = os.path.join(out, "tensors_index.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def code_version():
    """md5 of the step-02 code (tensor-defining modules) and the git commit, if available."""
    h = hashlib.md5()
    for f in STEP02_CODE:
        h.update(open(os.path.join(SRC, f), "rb").read())
    try:
        commit = subprocess.run(["git", "-C", SRC, "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return h.hexdigest(), commit


def check_step02_config(out, args, log=print):
    """Store the step-02 settings and code hash with the tensors; refuse to mix tensors built with other
    settings or other step-02 code (unless --accept-code-change, which is logged and recorded)."""
    p = os.path.join(out, "stream_config.json")
    cur = {k: getattr(args, k) for k in STEP02_KEYS}
    cur["meta"] = os.path.basename(cur["meta"])
    cur["meta_md5"] = hashlib.md5(open(args.meta, "rb").read()).hexdigest()
    code_md5, commit = code_version()
    idx = read_index(out)
    # T0 rows of step 02c do not depend on these settings; any other tensor needs a known config
    if not os.path.exists(p) and idx is not None and not (
            "source" in idx and (idx.source == "breastdcedl").all()):
        raise SystemExit(f"{out} already has tensors without stream_config.json (settings unknown); "
                         "use another --out")
    if os.path.exists(p):
        old = json.load(open(p))
        diff = {k: (old.get(k), cur[k]) for k in cur if old.get(k) != cur[k]}
        if diff:
            raise SystemExit(f"step-02 settings differ from the tensors already in {out}: {diff}. "
                             "Use another --out or the same settings.")
        if old.get("code_md5") != code_md5:
            if not args.accept_code_change:
                raise SystemExit(f"step-02 code ({', '.join(STEP02_CODE)}) changed since the tensors in {out} "
                                 f"were started (commit {old.get('git_commit')} -> {commit}). Use another --out, "
                                 "or --accept-code-change if the change cannot alter tensors.")
            log(f"WARNING: step-02 code changed ({old.get('git_commit')} -> {commit}); accepted by flag")
            old.setdefault("code_changes", []).append(
                dict(code_md5=code_md5, git_commit=commit, run=args.run_name,
                     time=f"{datetime.now():%Y-%m-%d %H:%M:%S}"))
            old["code_md5"] = code_md5
            json.dump(old, open(p, "w"), indent=2)
    else:
        cur.update(code_md5=code_md5, git_commit=commit)
        json.dump(cur, open(p, "w"), indent=2)
    return commit


def check_dicom_dir(dicom_dir, protected):
    """--dicom-dir is emptied: it must not overlap any other folder and must be ours (marker file)."""
    d = os.path.realpath(dicom_dir)
    for p in protected:
        if os.path.commonpath([d, p]) in (d, p):
            raise SystemExit(f"--dicom-dir {dicom_dir} overlaps {p} (one contains the other); its contents "
                             "are deleted, so use a separate, dedicated folder (e.g. $DATA_ROOT/idc_tmp)")
    marker = os.path.join(d, DICOM_MARKER)
    if os.path.isdir(d) and os.listdir(d) and not os.path.exists(marker):
        raise SystemExit(f"--dicom-dir {dicom_dir} is not empty and was not created by this script "
                         f"(no {DICOM_MARKER}); use an empty or new folder")
    os.makedirs(d, exist_ok=True)
    open(marker, "a").close()


def fetch_local(manifest, source, dest):
    """Testing stand-in for the IDC download: copy the series folders from a local IDC-like tree."""
    for r in manifest.itertuples():
        src, dst = series_dir(source, r), series_dir(dest, r)
        if os.path.isdir(src) and not os.path.isdir(dst):
            shutil.copytree(src, dst)


def coverage_report(req, meta_csv, visits, run_dir, log):
    """Log (and save) the visits (DCE + mask) each metadata patient has in IDC, per split. Counts only:
    no outcome is read."""
    meta = pd.read_csv(meta_csv)
    meta = meta[meta.pid.str.contains("ISPY2|ACRIN", regex=True)]
    split = {0: "train", 2: "val", 1: "test"}
    cov = pd.DataFrame([dict(pid=r.pid, split=split.get(getattr(r, "test", None), "none"),
                             **{v: v in req.get(r.pid, ()) for v in visits}) for r in meta.itertuples()],
                       columns=["pid", "split", *visits])
    cov["missing_visits"] = [" ".join(v for v in visits if not row[v]) for _, row in cov.iterrows()]
    cov.to_csv(os.path.join(run_dir, "visit_coverage.csv"), index=False)
    for s in ("train", "val", "test", "none"):
        g = cov[cov.split == s]
        if len(g):
            log(f"  {s}: {len(g)} metadata patients, all visits {int(g[visits].all(axis=1).sum())} | missing "
                + ", ".join(f"{v} {int((~g[v].astype(bool)).sum())}" for v in visits))


def get_series(args, client, need, log):
    """Download the series of `need`, retrying the missing ones; returns the rows that are complete on disk.
    idc-index only logs a failed s5cmd (it does not raise), so completeness is checked on the files."""
    if args.local_source:
        fetch_local(need, args.local_source, args.dicom_dir)
        return need[downloaded_mask(need, args.dicom_dir)]
    for wait in (*RETRY_WAITS, None):
        ok = pd.Series(downloaded_mask(need, args.dicom_dir), index=need.index, dtype=bool)
        try:
            download(client, need[~ok], args.dicom_dir, progress=False)
        except Exception as e:
            log(f"  download error {type(e).__name__}: {e}")
        ok = pd.Series(downloaded_mask(need, args.dicom_dir), index=need.index, dtype=bool)
        if ok.all() or wait is None:
            return need[ok]
        log(f"  {int((~ok).sum())}/{len(need)} series not downloaded; retry in {wait} s")
        time.sleep(wait)


def validate_t0(args, client, phase_table, log):
    """Check that IDC and BreastDCEDL are the same images: download the IDC T0 of --validate-t0 random
    patients (seed --seed), build their tensors in <out>/validate_t0/ (never mixed with the study T0,
    which is BreastDCEDL, step 02c) and compare them with the crop (step 02b). Resumable."""
    out = os.path.join(args.out, "validate_t0")
    os.makedirs(os.path.join(out, "qc"), exist_ok=True)
    meta = pd.read_csv(args.meta).set_index("pid")
    crop = index_crop(args.crop)
    if args.local_source:
        m = pd.read_csv(os.path.join(args.local_source, "manifest.csv"))
        m = m[m.visit == "T0"]
    else:
        m = build_manifest(client, ["T0"])
    eligible = sorted(p for p in required_visits(m) if p in meta.index and p in crop)
    n = min(args.validate_t0, args.limit or args.validate_t0)       # quick tests stay quick
    sample = [str(p) for p in np.random.default_rng(args.seed).permutation(eligible)[:n]]
    paths = {k: os.path.join(out, f"{k}.csv") for k in ("correlations", "geometry")}     # geometry last = done
    old = {k: pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["pid"]) for k, p in paths.items()}
    todo = [p for p in sample if p not in set(old["geometry"].pid)]
    log(f"T0 validation IDC vs BreastDCEDL: {len(sample)} random patients of {len(eligible)} (seed {args.seed}), "
        f"{len(todo)} to do")
    idc_manifest = os.path.join(args.dicom_dir, "manifest.csv")     # read by step 02b
    for i in range(0, len(todo), args.batch_size):
        pids = todo[i:i + args.batch_size]
        need = m[m.PatientID.isin(pids)]
        try:
            have = get_series(args, client, need, log)
            have.to_csv(idc_manifest, index=False)
            idx = update_index(out, run_jobs(make_jobs(
                args.dicom_dir, have, out, phase_table, args.k, args.min_voxels, args.min_ftv_ml,
                not args.no_qc, overwrite=True), args.workers, progress_every=0))
            idx = idx.set_index(["pid", "visit"]) if len(idx) else idx
            for p in pids:
                try:
                    if (p, "T0") not in idx.index or idx.loc[(p, "T0"), "status"] != "ok":
                        raise RuntimeError("no IDC T0 tensor: " + (
                            str(idx.loc[(p, "T0"), "status"]) if (p, "T0") in idx.index else "not downloaded"))
                    geo, corr = step02b.compare(p, args.dicom_dir, out, idx, crop[p], meta.loc[p], args.k)
                except Exception as e:
                    log(f"  T0 validation ERROR {p}: {type(e).__name__}: {e} (retried on the next run)")
                    continue
                old["geometry"] = pd.concat([old["geometry"], pd.DataFrame([geo])])
                old["correlations"] = pd.concat([old["correlations"], pd.DataFrame(corr)])
            for k, p in paths.items():
                old[k].to_csv(p, index=False)
        except Exception as e:      # e.g. network error: the T1-T3 streaming goes on
            log(f"  T0 validation ERROR {type(e).__name__}: {e} (retried on the next run)")
        finally:
            if not args.keep_dicom:
                for p in pids:
                    safe_rmtree(args.dicom_dir, p)
                if os.path.exists(idc_manifest):
                    os.remove(idc_manifest)
    geo = old["geometry"][old["geometry"].pid.isin(sample)]
    res = dict(sampled=len(sample), compared=len(geo), equivalent=0, different=[])
    if len(geo):
        r_min = old["correlations"].groupby("pid").pearson_r.agg(lambda r: r.min(skipna=False))
        ok = (geo.mask_dice >= VALID_MIN).to_numpy() & (geo.pid.map(r_min) >= VALID_MIN).to_numpy()
        res.update(equivalent=int(ok.sum()), different=geo.pid[~ok].tolist(),
                   r_min=float(geo.pid.map(r_min).min()), dice_min=float(geo.mask_dice.min()))
        log(f"  T0 validation: {res['equivalent']}/{len(geo)} equivalent (r >= {VALID_MIN} in all channels and "
            f"mask Dice >= {VALID_MIN}) | min r {res['r_min']:.4f} | min Dice {res['dice_min']:.4f}")
    if res["different"]:
        log(f"  WARNING: IDC and BreastDCEDL T0 differ for {', '.join(res['different'])} (see {paths['geometry']})")
    if len(geo) < len(sample):
        log(f"  WARNING: {len(sample) - len(geo)} sampled patients not compared; re-run to retry")
    return res


def safe_rmtree(dicom_dir, pid):
    p = os.path.realpath(os.path.join(dicom_dir, pid))
    if os.path.dirname(p) != os.path.realpath(dicom_dir):        # never leave dicom_dir
        raise RuntimeError(f"refusing to delete {p}")
    shutil.rmtree(p, ignore_errors=True)


def du_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1024 ** 3


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="tensor folder (as --out of step 02)")
    ap.add_argument("--dicom-dir", required=True, help="temporary DICOM folder, emptied after each batch")
    ap.add_argument("--meta", required=True, help="BreastDCEDL metadata CSV (phases per patient)")
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--visits", nargs="+", default=["T1", "T2", "T3"],
                    help="visits from IDC (default T1 T2 T3; T0 comes from BreastDCEDL, step 02c)")
    ap.add_argument("--include-unlabelled", action="store_true",
                    help="also process IDC patients that are not in the metadata (no pCR/split, default phases)")
    ap.add_argument("--validate-t0", type=int, default=20, metavar="N",
                    help="compare the IDC T0 of N random patients with BreastDCEDL (step 02b); 0 = skip")
    ap.add_argument("--crop", help="unpacked BreastDCEDL I-SPY2 crop (e.g. $DATA_ROOT/zenodo), for --validate-t0")
    ap.add_argument("--patients", help="optional CSV with a 'pid' column to restrict patients")
    ap.add_argument("--limit", type=int, help="only the first N patients of the manifest (testing)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-voxels", type=int, default=50)
    ap.add_argument("--min-ftv-ml", type=float, default=MIN_FTV_ML,
                    help="0.5 ml fixed a priori (2026-12-13), do not tune on results")
    ap.add_argument("--workers", type=int, default=2, help="processes for step 02 (login node: keep low)")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="retry patients in stream_failed.csv")
    ap.add_argument("--accept-code-change", action="store_true",
                    help="resume although step-02 code changed (only for changes that cannot alter tensors)")
    ap.add_argument("--keep-dicom", action="store_true", help="do not delete DICOM (debugging only)")
    ap.add_argument("--local-source", help="testing: copy series from this IDC-like tree (with "
                                           "manifest.csv) instead of downloading from IDC")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="random sample of --validate-t0 (the rest is deterministic)")
    args = ap.parse_args(argv)

    if args.validate_t0 and not (args.crop and index_crop(args.crop)):
        raise SystemExit(f"--validate-t0 needs the BreastDCEDL crop and none was found (--crop {args.crop}); "
                         "run 00_download_zenodo.sh first, or use --validate-t0 0")
    protected = {os.path.realpath(p) for p in (args.out, args.results, args.local_source, args.meta, args.crop, SRC)
                 if p}
    check_dicom_dir(args.dicom_dir, protected)          # before anything is created or deleted
    os.makedirs(os.path.join(args.out, "qc"), exist_ok=True)

    locks = [lock(args.out, "--out"), lock(args.dicom_dir, "--dicom-dir")]
    run_dir = os.path.join(args.results, "00c_stream_idc", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log = Log(os.path.join(run_dir, "stream.log"))
    for _, w in locks:
        if w:
            log(w)
    commit = check_step02_config(args.out, args, log)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(vars(args), git_commit=commit, code_md5=code_version()[0]), f, indent=2)
    if not args.keep_dicom:         # leftovers of a killed run (finally does not run on SIGKILL)
        left = [d for d in os.listdir(args.dicom_dir) if os.path.isdir(os.path.join(args.dicom_dir, d))]
        for d in left:
            safe_rmtree(args.dicom_dir, d)
        if left:
            log(f"removed {len(left)} DICOM folders left by an interrupted run")

    # ---- manifest
    if args.local_source:
        manifest = pd.read_csv(os.path.join(args.local_source, "manifest.csv"))
        manifest = manifest[manifest.visit.isin(args.visits)]
        client = None
    else:
        client = get_client()
        pids = pd.read_csv(args.patients)["pid"].tolist() if args.patients else None
        manifest = build_manifest(client, args.visits, pids)
    if args.patients and args.local_source:
        manifest = manifest[manifest.PatientID.isin(pd.read_csv(args.patients)["pid"])]
    phase_table = load_phase_table(args.meta)
    coverage_report(required_visits(manifest), args.meta, args.visits, run_dir, log)
    unlabelled = set(manifest.PatientID) - set(pd.read_csv(args.meta).pid)
    if not args.include_unlabelled:
        manifest = manifest[~manifest.PatientID.isin(unlabelled)]
    log(f"IDC patients not in the metadata (no split/pCR) with these visits: {len(unlabelled)} "
        + ("(processed with default phases)" if args.include_unlabelled else "(excluded)"))
    if args.limit:
        manifest = manifest[manifest.PatientID.isin(manifest.PatientID.drop_duplicates().head(args.limit))]
    manifest.to_csv(os.path.join(args.out, "idc_manifest.csv"), index=False)
    req = required_visits(manifest)
    validation = validate_t0(args, client, phase_table, log) if args.validate_t0 else None

    failed_path = os.path.join(args.out, "stream_failed.csv")
    failed_old = pd.read_csv(failed_path) if os.path.exists(failed_path) else pd.DataFrame(columns=["pid"])
    skip_failed = set() if args.retry_failed else set(failed_old.pid)

    done = done_visits(args.out, read_index(args.out))
    complete = {p for p, v in req.items() if v <= done.get(p, set())}
    todo = [p for p in sorted(req) if p not in complete and p not in skip_failed]
    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    size = manifest.groupby("PatientID").series_size_MB.sum() / 1024
    log(f"manifest: {len(req)} patients, {sum(len(v) for v in req.values())} patient-visits, "
        f"{manifest.series_size_MB.sum() / 1024:.1f} GB | complete: {len(complete)} | "
        f"skipped as failed: {len(skip_failed & set(req) - complete)} | to do: {len(todo)} "
        f"in {len(batches)} batches of {args.batch_size}")
    log(f"step 02: k={args.k} min_voxels={args.min_voxels} min_ftv_ml={args.min_ftv_ml} "
        f"workers={args.workers} | dicom-dir {args.dicom_dir}")

    batch_rows, new_ok, new_failed, bad_batches = [], [], [], 0
    for b, pids in enumerate(batches, 1):
        t0 = time.time()
        # only the series of visits that still lack a tensor
        need = manifest[manifest.PatientID.isin(pids)]
        need = need[[v not in done.get(p, set()) for p, v in zip(need.PatientID, need.visit)]]
        log(f"batch {b}/{len(batches)}: {len(pids)} patients, {len(need)} series, "
            f"{need.series_size_MB.sum() / 1024:.1f} GB ({pids[0]} .. {pids[-1]})")
        reasons, transient = {}, set()
        try:
            have = get_series(args, client, need, log)
            t_dl = time.time() - t0
            for r in need[~need.SeriesInstanceUID.isin(have.SeriesInstanceUID)].itertuples():
                reasons.setdefault(r.PatientID, []).append(f"{r.visit} {r.series_type} not downloaded")
                transient.add(r.PatientID)
            dicom_gb = du_gb(args.dicom_dir)
            jobs = make_jobs(args.dicom_dir, have, args.out, phase_table, args.k, args.min_voxels,
                             args.min_ftv_ml, not args.no_qc, overwrite=True)
            rows = run_jobs(jobs, args.workers, progress_every=0)
            for r in rows:
                if r["status"] != "ok":
                    reasons.setdefault(r["pid"], []).append(f"{r['visit']} {r['status']}")
                    if r["status"].startswith("error: OSError"):        # disk full / quota exceeded
                        transient.add(r["pid"])
            index = update_index(args.out, rows)
            done = done_visits(args.out, index)
        except Exception as e:      # e.g. network error: log, clean up, the batch is retried next run
            log(f"batch {b} ERROR {type(e).__name__}: {e} (not marked failed; re-run to retry)")
            t_dl, dicom_gb = time.time() - t0, du_gb(args.dicom_dir)
            pids_ok, pids_bad, transient = [], [], set(pids)
        else:
            pids_ok = [p for p in pids if req[p] <= done.get(p, set())]
            transient -= set(pids_ok)
            pids_bad = [p for p in pids if p not in pids_ok and p not in transient]
            for p in sorted(transient):
                log(f"  PENDING {p}: {'; '.join(reasons[p])} (re-run to retry)")
            for p in pids_bad:
                missing = sorted(req[p] - done.get(p, set()))
                why = "; ".join(reasons.get(p, [])) or f"missing tensors {missing}"
                new_failed.append(dict(pid=p, missing_visits=" ".join(missing), reason=why,
                                       run=args.run_name, time=f"{datetime.now():%Y-%m-%d %H:%M:%S}"))
                log(f"  FAILED {p}: {why}")
            new_ok += pids_ok
        finally:
            if not args.keep_dicom:
                for p in pids:
                    safe_rmtree(args.dicom_dir, p)
        left = du_gb(args.dicom_dir)
        batch_rows.append(dict(batch=b, patients=len(pids), ok=len(pids_ok), failed=len(pids_bad),
                               pending=len(transient),
                               est_gb=round(float(size[pids].sum()), 2), dicom_gb_on_disk=round(dicom_gb, 2),
                               dicom_gb_after_delete=round(left, 2), download_s=round(t_dl),
                               total_s=round(time.time() - t0)))
        pd.DataFrame(batch_rows).to_csv(os.path.join(run_dir, "batches.csv"), index=False)
        if new_failed:
            keep = failed_old[~failed_old.pid.isin([r["pid"] for r in new_failed] + new_ok)]
            pd.concat([keep, pd.DataFrame(new_failed)]).drop_duplicates("pid", keep="last") \
                .to_csv(failed_path, index=False)
        elif new_ok and len(failed_old):
            failed_old[~failed_old.pid.isin(new_ok)].to_csv(failed_path, index=False)
        log(f"batch {b} done: ok {len(pids_ok)}, failed {len(pids_bad)}, pending {len(transient)} | "
            f"{time.time() - t0:.0f} s | DICOM left {left:.2f} GB")
        bad_batches = 0 if pids_ok else bad_batches + 1
        if bad_batches == MAX_BAD_BATCHES:
            log(f"STOP: {MAX_BAD_BATCHES} batches in a row without any finished patient (network? quota? see above)")
            break

    # ---- summary over everything in --out
    index = read_index(args.out)
    done = done_visits(args.out, index)
    complete = sorted(p for p, v in req.items() if v <= done.get(p, set()))
    failed_all = pd.read_csv(failed_path) if os.path.exists(failed_path) else pd.DataFrame(columns=["pid"])
    failed_all = failed_all[failed_all.pid.isin(req) & ~failed_all.pid.isin(complete)]
    counts = rule_counts(index) if index is not None else pd.DataFrame()
    summary = dict(patients_in_manifest=len(req), patients_complete=len(complete),
                   processed_this_run_ok=len(new_ok), failed_this_run=len(new_failed),
                   failed_total=len(failed_all), failed_pids=failed_all.pid.tolist(),
                   pending=len(req) - len(complete) - len(failed_all),
                   tensors_ok=int((index.status == "ok").sum()) if index is not None else 0,
                   slice_rule_counts={v: {k: int(n) for k, n in r.items()} for v, r in counts.iterrows()},
                   t0_validation=validation, tensors_gb=round(du_gb(args.out), 2))
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log("SUMMARY")
    for k in ("patients_in_manifest", "patients_complete", "processed_this_run_ok", "failed_this_run",
              "failed_total", "pending", "tensors_ok", "tensors_gb"):
        log(f"  {k}: {summary[k]}")
    if summary["failed_pids"]:
        log(f"  failed: {', '.join(summary['failed_pids'][:20])}"
            + (" ..." if len(summary["failed_pids"]) > 20 else "") + f" (details: {failed_path})")
    if summary["pending"]:
        log(f"  {summary['pending']} patients pending: run the same command again")
    if summary["failed_total"]:
        log("  failed patients are skipped from now on; to retry them add --retry-failed")
    if len(counts):
        log("  visits per slice_rule (status ok):\n" + counts.to_string())
    return summary


if __name__ == "__main__":
    s = main()
    sys.exit(1 if s["pending"] or s["failed_total"] else 0)
