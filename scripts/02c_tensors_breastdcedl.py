# %% [markdown]
# # Step 2c — T0 tensors of every I-SPY2 patient from the BreastDCEDL crop (the CBMS input)
#
# T0 comes from BreastDCEDL for all 982 patients, not from IDC (where 165 have no usable T0), so the
# 784/99/99 splits are complete and comparable with the CBMS paper. T1–T3 come from IDC (00c).
# - Centre slice = midpoint of the crop mask (CBMS rule, no FTV fallback), slices z-1, z, z+1.
# - Phases = the patient's 3 `aqc` files = metadata pre / post_early / post_late.
# - ftv_ml = metadata tum_vol (mm3) / 1000.
# Same .npy format, QC and tensors_index.csv as step 02 (src/ispy2pcr/data/precompute.py); the rows
# have source="breastdcedl" (IDC rows: "idc"). z columns are on the crop grid, not the IDC grid.
#
# Finished patients are skipped (--overwrite to rebuild). A T0 tensor built from IDC in the same --out
# is replaced. Cannot run at the same time as 00c on the same --out (shared lock): run it before.
#
# Usage:
#     python scripts/02c_tensors_breastdcedl.py --crop $DATA_ROOT/zenodo --out $DATA_ROOT/tensors \
#         --meta $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv --workers 2
# Outputs: <out>/<pid>_T0.npy, <out>/qc/<pid>_T0.png, rows in <out>/tensors_index.csv,
#          results/02c_tensors_breastdcedl/<run_name>/{config.json, summary.csv}
# Exit code 1 if any patient failed (its row in tensors_index.csv has the error).

# %%
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.breastdcedl import index_crop  # noqa: E402
from ispy2pcr.data.precompute import lock, process_crop, run_jobs, update_index  # noqa: E402


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True, help="folder with the unpacked crop (searched recursively)")
    ap.add_argument("--out", required=True, help="tensor folder (as --out of 02 / 00c)")
    ap.add_argument("--meta", required=True, help="BreastDCEDL metadata CSV")
    ap.add_argument("--dataset", choices=["spy2", "spy1"], default="spy2",
                    help="metadata dataset; spy1 = I-SPY1 external cohort (step 07): use its own --out folder")
    ap.add_argument("--pids", nargs="+", help="only these patients (testing)")
    ap.add_argument("--limit", type=int, help="only the first N patients (testing)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="rebuild finished patients")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)

    meta = pd.read_csv(args.meta)
    meta = meta[meta.dataset == args.dataset]
    if meta.pid.duplicated().any():
        raise SystemExit(f"duplicated pids in {args.meta}")
    if args.pids:
        unknown = set(args.pids) - set(meta.pid)
        if unknown:
            raise SystemExit(f"not {args.dataset} patients of the metadata: {sorted(unknown)}")
        meta = meta[meta.pid.isin(args.pids)]
    meta = meta.sort_values("pid").head(args.limit) if args.limit else meta.sort_values("pid")
    crop = index_crop(args.crop, dataset=args.dataset)
    if not set(meta.pid) & set(crop):
        raise SystemExit(f"no <pid>_spy[12]_vis1_*.nii.gz of these patients under {args.crop}")

    os.makedirs(os.path.join(args.out, "qc"), exist_ok=True)
    _lock, warn = lock(args.out, "--out")           # 00c also writes tensors_index.csv
    if warn:
        print(warn)
    run_dir = os.path.join(args.results, "02c_tensors_breastdcedl", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    idx_path = os.path.join(args.out, "tensors_index.csv")
    done = set()
    if os.path.exists(idx_path):
        allmeta = pd.read_csv(args.meta)
        foreign = set(pd.read_csv(idx_path).pid) & set(allmeta.pid[allmeta.dataset != args.dataset])
        if foreign:
            raise SystemExit(f"{idx_path} holds {len(foreign)} patients of another dataset: use a separate --out "
                             f"for --dataset {args.dataset}")
        t0 = pd.read_csv(idx_path).query("visit == 'T0' and status == 'ok'")
        ours = t0.source == "breastdcedl" if "source" in t0 else pd.Series(False, index=t0.index)
        other = set(t0[~ours].pid) & set(meta.pid)
        if other:
            print(f"{len(other)} T0 tensors from IDC will be replaced by BreastDCEDL")
        if not args.overwrite:
            done = {p for p in t0[ours].pid if os.path.exists(os.path.join(args.out, f"{p}_T0.npy"))}
    jobs = [(r["pid"], crop.get(r["pid"]), r, args.out, not args.no_qc)
            for r in meta.to_dict("records") if r["pid"] not in done]
    print(f"{len(meta)} patients: {len(meta) - len(jobs)} already done, {len(jobs)} to build "
          f"with {args.workers} workers", flush=True)
    index = update_index(args.out, [])
    for i in range(0, len(jobs), 100):          # index saved every 100 patients: an interrupted run resumes
        index = update_index(args.out, run_jobs(jobs[i:i + 100], args.workers, progress_every=0, func=process_crop))
        print(f"  {min(i + 100, len(jobs))}/{len(jobs)}", flush=True)

    res = meta[["pid", "test"]].merge(index[index.visit == "T0"], on="pid", how="left")
    res["split"] = res.test.map({0: "train", 2: "val", 1: "test"}) if args.dataset == "spy2" else "external"
    res["ok"] = (res.status == "ok") & (res.source == "breastdcedl")
    summary = res.groupby("split").ok.agg(tensors_ok="sum", patients="size").reset_index()
    summary.to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
    failed = res[~res.ok]
    for r in failed.itertuples():
        print(f"FAILED {r.pid}: {r.status}")
    return len(failed)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
