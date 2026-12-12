"""Step 0b — Download ONE I-SPY2 patient (T0–T3, cropped DCE + mask) from IDC and print a short
text report of the DICOM structure (phases, timing, geometry, mask). Used once, locally, to
design the conversion step (02). Downloads ~0.3–0.5 GB.

Usage:
    pip install idc-index pydicom
    python scripts/00b_inspect_idc_patient.py --out ~/idc_test > idc_report.txt
    (then share idc_report.txt)
"""
import argparse
import collections
import os
import sys

import pydicom
from idc_index import IDCClient

SERIES = {"ISPY2: VOLSER: uni-lateral cropped: original DCE": "dce",
          "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask": "mask"}


def g(ds, name, default=None):
    return getattr(ds, name, default)


def describe_series(folder):
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder))
    print(f"    files: {len(files)}")
    hdrs = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    h = hdrs[0]
    print(f"    SOPClass: {g(h, 'SOPClassUID', '?').name if g(h, 'SOPClassUID') else '?'}")
    print(f"    Rows x Cols: {g(h, 'Rows')} x {g(h, 'Columns')} | NumberOfFrames: {g(h, 'NumberOfFrames', 1)}")
    print(f"    PixelSpacing: {g(h, 'PixelSpacing')} | SliceThickness: {g(h, 'SliceThickness')}")
    print(f"    ImageOrientationPatient: {g(h, 'ImageOrientationPatient')}")
    for tag in ["TemporalPositionIdentifier", "NumberOfTemporalPositions", "AcquisitionTime",
                "TriggerTime", "ContentTime", "SeriesTime"]:
        vals = collections.Counter(str(g(x, tag)) for x in hdrs)
        if len(vals) > 1 or list(vals)[0] != "None":
            print(f"    {tag}: {len(vals)} distinct -> {dict(list(sorted(vals.items()))[:8])}")
    zs = sorted({round(float(x.ImagePositionPatient[2]), 2) for x in hdrs if g(x, "ImagePositionPatient")})
    if zs:
        print(f"    distinct z positions: {len(zs)} (from {zs[0]} to {zs[-1]})")
    if g(h, "Modality") == "SEG":
        print(f"    SegmentationType: {g(h, 'SegmentationType')}")
        for s in g(h, "SegmentSequence", []):
            print(f"    Segment {s.SegmentNumber}: {g(s, 'SegmentLabel')} / {g(s, 'SegmentDescription')}")
        ref = g(h, "ReferencedSeriesSequence")
        if ref:
            print(f"    ReferencedSeries: {ref[0].SeriesInstanceUID}")
        pf = g(h, "PerFrameFunctionalGroupsSequence")
        if pf:
            print(f"    per-frame groups: {len(pf)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pid", help="PatientID (default: first patient with T0–T3)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    c = IDCClient()
    df = c.index
    s = df[df.collection_id.isin(["ispy2", "acrin_6698"]) & df.SeriesDescription.isin(SERIES)].copy()
    s["visit"] = s.StudyDescription.str.extract(r"(T[0-3])$")[0]
    if args.pid is None:
        full = s.groupby("PatientID").visit.nunique()
        args.pid = full[full == 4].index[0]
    s = s[s.PatientID == args.pid].sort_values(["visit", "SeriesDescription"])
    print(f"Patient: {args.pid} | series: {len(s)} | {s.series_size_MB.sum():.0f} MB", file=sys.stderr)

    c.download_from_selection(seriesInstanceUID=s.SeriesInstanceUID.tolist(), downloadDir=args.out,
                              dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID")

    print(f"PATIENT {args.pid}")
    for r in s.itertuples():
        folder = os.path.join(args.out, r.PatientID, r.StudyInstanceUID, f"{r.Modality}_{r.SeriesInstanceUID}")
        print(f"\n[{r.visit}] {SERIES[r.SeriesDescription]} ({r.Modality}, {r.series_size_MB:.0f} MB)")
        if not os.path.isdir(folder):
            print("    NOT DOWNLOADED")
            continue
        describe_series(folder)


if __name__ == "__main__":
    main()
