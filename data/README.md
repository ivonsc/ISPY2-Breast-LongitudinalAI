# Data

Nothing in this folder is tracked by git except this file. Set `DATA_ROOT` to where the data live
(local disk or HPC scratch). Expected layout:

```text
$DATA_ROOT/
├── breastdcedl/
│   ├── metadata/BreastDCEDL_metadata_min_crop.csv   # splits, pCR, clinical variables
│   ├── spy2_crop_min/dce/      # I-SPY2 T0 DCE (from spy2_crop_min_dce.tar.gz)
│   ├── spy2_crop_min/mask/     # I-SPY2 T0 masks (from spy2_crop_min_mask.tar.gz)
│   └── spy1/                   # I-SPY1 T0 (from BreastDCEDL_spy1.zip) — external validation
├── tcia_ispy2/                 # I-SPY2 longitudinal visits T1–T3 (DICOM, only needed series)
└── weights/
    └── unimodal_mri_cnn.pth    # CBMS supervised CNN (ask Ivon-Teresa)
```

## Sources

| Data | Source | Size |
|---|---|---|
| I-SPY2 T0 + masks, metadata | Zenodo 17274053: `spy2_crop_min_dce.tar.gz`, `spy2_crop_min_mask.tar.gz` | ~12.4 GB |
| I-SPY1 T0 (external) | Zenodo 17274053: `BreastDCEDL_spy1.zip` | ~3 GB |
| I-SPY2 T1–T3 | TCIA, I-SPY2 Imaging Cohort 1 (ISPY2 + ACRIN-6698/ISPY2), via TCIA Data Retriever | full collection ~2.4 TB — **download only the cropped DCE series and the FTV SEG series** |
| I-SPY2 clinical (per visit) | TCIA clinical XLSX and multi-feature MRI XLSX (FTV per exam, 384 patients) | small |

Zenodo: https://zenodo.org/records/17274053
TCIA I-SPY2: https://www.cancerimagingarchive.net/collection/ispy2/

## Checksums

Record the md5 of every downloaded archive in `data/checksums.md5` (`md5sum *.tar.gz *.zip`).
