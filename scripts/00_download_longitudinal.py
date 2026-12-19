"""Step 0 — Download I-SPY2 longitudinal DCE-MRI (T0–T3) from NCI Imaging Data Commons (IDC).

Only the series needed are downloaded (~316 GB for T0–T3, ~222 GB for T1–T3), instead of the
full TCIA collections (~2.5 TB):
    - "ISPY2: VOLSER: uni-lateral cropped: original DCE"  (MR)
    - "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask" (SEG, FTV analysis mask)
from collections `ispy2` and `acrin_6698` (together = I-SPY2 Imaging Cohort 1).

No TCIA Data Retriever is needed: IDC data are public and downloaded with `idc-index` (s5cmd).
On an HPC run this on a login/transfer node with internet access, not on compute nodes.

Usage:
    pip install idc-index
    python scripts/00_download_longitudinal.py --out $DATA_ROOT/idc_ispy2 --visits T1 T2 T3 --dry-run
    python scripts/00_download_longitudinal.py --out $DATA_ROOT/idc_ispy2 --visits T1 T2 T3

Writes `manifest.csv` (one row per series: patient, visit, series type, UID, size) next to the data.
Re-running skips series already downloaded.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.idc_download import build_manifest, download, downloaded_mask, get_client  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--visits", nargs="+", default=["T0", "T1", "T2", "T3"])
    ap.add_argument("--patients", help="optional CSV with a 'pid' column to restrict patients")
    ap.add_argument("--limit", type=int, help="download only the first N patients (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="only write the manifest and print sizes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    client = get_client()
    pids = pd.read_csv(args.patients)["pid"].tolist() if args.patients else None
    m = build_manifest(client, args.visits, pids)
    if args.limit:
        keep = m["PatientID"].drop_duplicates().head(args.limit)
        m = m[m["PatientID"].isin(keep)]
    m.to_csv(os.path.join(args.out, "manifest.csv"), index=False)

    summary = m.groupby("visit").agg(patients=("PatientID", "nunique"),
                                     series=("SeriesInstanceUID", "count"),
                                     GB=("series_size_MB", lambda x: round(x.sum() / 1024, 1)))
    print(summary.to_string())
    print(f"TOTAL: {m['PatientID'].nunique()} patients, {m['series_size_MB'].sum() / 1024:.1f} GB")
    if args.dry_run:
        return

    download(client, m, args.out)
    # Verify: every series in the manifest must have a non-empty folder on disk.
    m["downloaded"] = downloaded_mask(m, args.out)
    m.to_csv(os.path.join(args.out, "manifest.csv"), index=False)
    missing = (~m["downloaded"]).sum()
    if missing:
        print(f"WARNING: {missing} of {len(m)} series missing — re-run the same command to resume.")
    else:
        print(f"OK: all {len(m)} series downloaded. Manifest: {os.path.join(args.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
