# Data

Nothing in this folder is tracked by git except this file. Set `DATA_ROOT` to where the data live
(local disk or HPC scratch). Expected layout:

```text
$DATA_ROOT/
├── breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv  # splits, pCR, clinical, phases per patient
├── zenodo/
│   ├── spy2_crop_min_{dce,mask}/  # I-SPY2 T0 crop = CBMS input (step 02c)
│   ├── BreastDCEDL_spy1/       # I-SPY1 T0 (from BreastDCEDL_spy1.zip): external validation
│   ├── archives/               # downloaded archives (can be deleted after unpacking)
│   └── md5sums.txt
├── tensors/                    # I-SPY2 2.5D tensors: T0 from BreastDCEDL (02c), T1–T3 from IDC (00c)
│   ├── <pid>_<visit>.npy, qc/*.png, tensors_index.csv   # column source = breastdcedl | idc
│   ├── validate_t0/            # IDC T0 of 20 random patients vs BreastDCEDL (02b)
│   └── idc_manifest.csv, stream_config.json, stream_failed.csv
├── idc_tmp/                    # DICOM of the batch being processed; empty between batches
├── weights/weights.pt          # CBMS CNN state_dict (copy from the CBMS repo)
└── logs/
```

## Download flow (rdlab, 100 GB quota)

- **T0**: from the BreastDCEDL crop, the CBMS input, for all 982 patients (784/99/99). IDC has no usable
  T0 for 165 of them. `scripts/02c_tensors_breastdcedl.py` builds the tensors.
- **T1–T3**: from IDC, ~221 GB (806 patients, 2225 patient-visits), **never stored at once**.
  `scripts/00c_stream_idc.py` downloads a batch of patients (default 30), builds their tensors with the
  step-02 code, checks every visit has its `.npy` and an `ok` index row, and deletes the batch DICOM
  before the next one. IDC patients without metadata (no pCR) are skipped: 117 over
  T0–T3, of which only 3 have T1–T3 (`--include-unlabelled` to add them).
- **Check that both sources are the same images**: before streaming, 00c downloads the IDC T0 of 20
  random patients (`--validate-t0 N`) and compares them with the crop (step 02b); results in
  `tensors/validate_t0/`.

On the rdlab **login node** (internet), inside tmux, from the repo root:

```bash
tmux new -s download
conda activate ispy2pcr                 # with idc-index
export DATA_ROOT=/path/to/ispy2pcr_data
META=$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv
mkdir -p $DATA_ROOT/breastdcedl/metadata $DATA_ROOT/weights
# copy from the CBMS repo: metadata/BreastDCEDL_metadata_min_crop.csv and weights.pt
bash scripts/00_download_all.sh --skip-idc --delete-archives         # 1. Zenodo
python scripts/02c_tensors_breastdcedl.py --crop $DATA_ROOT/zenodo --out $DATA_ROOT/tensors \
    --meta $META --workers 2 --run-name full                         # 2. T0 tensors
bash scripts/00_download_all.sh --skip-zenodo --limit 2 --run-name test2   # 3. quick check
bash scripts/00_download_all.sh --skip-zenodo                        # 4. T1–T3 (resumable)
```

Step 2 goes before step 4: both write `tensors_index.csv`, so they cannot run at the same time.
Re-running resumes: complete patients are skipped, and patients whose download failed (network, quota)
are tried again. Patients whose tensors could not be built are listed in `tensors/stream_failed.csv`
(retry with `--retry-failed`). The run stops after 3 batches in a row without any finished patient.

### Disk space

| Item | Size |
|---|---|
| Tensors (982 T0 + 2225 T1–T3, 2.36 MB each) + QC PNGs | ~7.6 GB + ~0.4 GB |
| One DICOM batch of 30 patients (deleted after the batch) | ~8 GB typical, 18 GB worst case |
| Zenodo: I-SPY2 T0 crop + I-SPY1 (`--delete-archives` keeps only the unpacked copy) | ~31 GB (~15 GB) |
| **Peak total with `--delete-archives`** | **~31 GB, ~41 GB worst case** |

Lower `--batch-size` if the quota is tight. Locally IDC downloaded at ~1–2 MB/s; at that speed T1–T3
take 1.5–3 days, so keep it in tmux and resume.

## Sources

| Data | Source | Size |
|---|---|---|
| I-SPY2 T1–T3 (cropped DCE + VOLSER Analysis Mask) | NCI IDC, collections `ispy2` + `acrin_6698`, via `idc-index` (streamed) | 221 GB in total, never on disk at once |
| I-SPY1 T0 (external) | Zenodo 17274053: `BreastDCEDL_spy1.zip` | 3.0 GB |
| I-SPY2 T0 (CBMS crop) | Zenodo 17274053: `spy2_crop_min_{dce,mask}.tar.gz` | 12.4 GB |
| Metadata (splits, pCR, clinical, phases) | CBMS repo `metadata/BreastDCEDL_metadata_min_crop.csv` (not on Zenodo) | small |
| CBMS CNN weights | CBMS repo `weights.pt` (state_dict) | 1.7 MB |

Zenodo: https://zenodo.org/records/17274053 · IDC: https://portal.imaging.datacommons.cancer.gov/

## Checksums

`00_download_zenodo.sh` checks the md5 of every Zenodo file against the values published in the record
and writes them to `$DATA_ROOT/zenodo/md5sums.txt`. IDC downloads are not md5-checked here: every
series must have all its files on disk (otherwise the patient stays pending) and be read without error
by step 02 (otherwise it goes to `stream_failed.csv`). The DICOM are deleted, so the tensors + `tensors_index.csv` + QC PNGs
are the record of what was used.
