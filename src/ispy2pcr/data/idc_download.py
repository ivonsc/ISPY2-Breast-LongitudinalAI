"""Select and download the I-SPY2 longitudinal series from NCI Imaging Data Commons (IDC).

Shared by scripts/00_download_longitudinal.py (everything at once) and scripts/00c_stream_idc.py
(batches of patients). `idc_index` is imported lazily so the rest of the package works without it.

Series per visit (collections `ispy2` and `acrin_6698` = I-SPY2 Imaging Cohort 1):
    - "ISPY2: VOLSER: uni-lateral cropped: original DCE"  (MR)
    - "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask" (SEG)
Layout on disk: <out>/<PatientID>/<StudyInstanceUID>/<Modality>_<SeriesInstanceUID>/*.dcm
"""
import os

SERIES = {
    "ISPY2: VOLSER: uni-lateral cropped: original DCE": "dce",
    "ISPY2: VOLSER: uni-lateral cropped: Analysis Mask": "mask",
}
MANIFEST_COLS = ["PatientID", "visit", "series_type", "collection_id", "StudyInstanceUID",
                 "SeriesInstanceUID", "SeriesDescription", "instanceCount", "series_size_MB"]


def get_client():
    from idc_index import IDCClient
    return IDCClient()


def build_manifest(client, visits, pids=None):
    """One row per series (patient, visit T0-T3, dce/mask) from the IDC index."""
    df = client.index
    s = df[df["collection_id"].isin(["ispy2", "acrin_6698"])
           & df["SeriesDescription"].isin(SERIES.keys())].copy()
    s["visit"] = s["StudyDescription"].str.extract(r"(T[0-3])$")[0]
    s["series_type"] = s["SeriesDescription"].map(SERIES)
    s = s[s["visit"].isin(visits)]
    if pids is not None:
        s = s[s["PatientID"].isin(pids)]
    return s[MANIFEST_COLS].sort_values(["PatientID", "visit", "series_type"]).reset_index(drop=True)


def series_dir(root, r):
    """Folder of one manifest row (namedtuple or dict-like) under `root`."""
    get = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
    mod = "SEG" if get("series_type") == "mask" else "MR"
    return os.path.join(root, get("PatientID"), get("StudyInstanceUID"), f"{mod}_{get('SeriesInstanceUID')}")


def download(client, manifest, out, progress=True):
    """Download every series of `manifest` into `out` (IDC/s5cmd skips files already present).
    progress=False hides the tqdm bar (it floods tee'd logs when streaming hundreds of batches)."""
    client.download_from_selection(
        seriesInstanceUID=manifest["SeriesInstanceUID"].tolist(),
        downloadDir=out,
        dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID",
        show_progress_bar=progress,
    )


def downloaded_mask(manifest, out):
    """Boolean list: is each series of `manifest` complete under `out`? Complete = folder with as many
    files as `instanceCount` in the IDC index (non-empty folder if instanceCount is missing or 0)."""
    flags = []
    for r in manifest.itertuples():
        p = series_dir(out, r)
        n = sum(1 for e in os.scandir(p) if e.is_file()) if os.path.isdir(p) else 0
        expected = int(getattr(r, "instanceCount", 0) or 0)
        flags.append(n == expected if expected > 0 else n > 0)
    return flags
