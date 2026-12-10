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

import pandas as pd
from idc_index import IDCClient

SERIES = {
    "ISPY2: VOLSER: uni-lateral cropped: original DCE": "dce",
    "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask": "mask",
}


def build_manifest(client, visits, pids=None):
    df = client.index
    s = df[df["collection_id"].isin(["ispy2", "acrin_6698"])
           & df["SeriesDescription"].isin(SERIES.keys())].copy()
    s["visit"] = s["StudyDescription"].str.extract(r"(T[0-3])$")[0]
    s["series_type"] = s["SeriesDescription"].map(SERIES)
    s = s[s["visit"].isin(visits)]
    if pids is not None:
        s = s[s["PatientID"].isin(pids)]
    cols = ["PatientID", "visit", "series_type", "collection_id", "StudyInstanceUID",
            "SeriesInstanceUID", "SeriesDescription", "instanceCount", "series_size_MB"]
    return s[cols].sort_values(["PatientID", "visit", "series_type"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--visits", nargs="+", default=["T0", "T1", "T2", "T3"])
    ap.add_argument("--patients", help="optional CSV with a 'pid' column to restrict patients")
    ap.add_argument("--limit", type=int, help="download only the first N patients (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="only write the manifest and print sizes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    client = IDCClient()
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

    # Layout: <out>/<PatientID>/<StudyInstanceUID>/<Modality>_<SeriesInstanceUID>/*.dcm
    # (IDC default hierarchy); the manifest maps each series to patient, visit and type.
    client.download_from_selection(
        seriesInstanceUID=m["SeriesInstanceUID"].tolist(),
        downloadDir=args.out,
        dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
    )
    # Verify: every series in the manifest must have a non-empty folder on disk.
    m["downloaded"] = [
        any(os.scandir(p)) if os.path.isdir(p) else False
        for p in (os.path.join(args.out, r.PatientID, r.StudyInstanceUID,
                               f"{'SEG' if r.series_type == 'mask' else 'MR'}_{r.SeriesInstanceUID}")
                  for r in m.itertuples())
    ]
    m.to_csv(os.path.join(args.out, "manifest.csv"), index=False)
    missing = (~m["downloaded"]).sum()
    if missing:
        print(f"WARNING: {missing} of {len(m)} series missing — re-run the same command to resume.")
    else:
        print(f"OK: all {len(m)} series downloaded. Manifest: {os.path.join(args.out, 'manifest.csv')}")


if __name__ == "__main__":
    main()
