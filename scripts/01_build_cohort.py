"""Step 1 — Build the cohort table: patients, splits, pCR, clinical variables, subtype and
which visits are available. Every later step reads results/cohort/<run>/cohort.csv.

Usage:
    python scripts/01_build_cohort.py --metadata $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv
"""
import argparse
import os

import pandas as pd

CLIN = ["age", "menopause", "tum_vol", "HR", "HER2", "TripleNeg"]
SPLITS = {0: "train", 2: "val", 1: "test"}


def subtype(row):
    if row["TripleNeg"] == 1:
        return "TripleNeg"
    if row["HER2"] == 1:
        return "HER2pos"
    if row["HR"] == 1:
        return "HRposHER2neg"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", default="results/cohort/default")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.metadata)
    df["cohort"] = df["dataset"].map({"spy2": "ISPY2", "spy1": "ISPY1", "duke": "DUKE"})
    df = df[df["cohort"].isin(["ISPY2", "ISPY1"])].dropna(subset=["pid", "pCR"]).copy()
    df["pCR"] = df["pCR"].astype(int)
    df["split"] = df["test"].map(SPLITS)
    df.loc[df["cohort"] == "ISPY1", "split"] = "external"
    df["complete_clinical"] = df[CLIN].notna().all(axis=1)
    df["subtype"] = df.apply(subtype, axis=1)
    for v in ["T0", "T1", "T2", "T3"]:          # filled in once T1–T3 are downloaded
        df[f"has_{v}"] = (v == "T0")

    cols = ["pid", "cohort", "split", "pCR", "subtype", "complete_clinical"] + CLIN + \
           ["mask_start", "mask_end"] + [f"has_{v}" for v in ["T0", "T1", "T2", "T3"]]
    df[cols].to_csv(f"{args.out}/cohort.csv", index=False)

    summary = (df.groupby(["cohort", "split"])
                 .agg(n=("pid", "count"), pcr=("pCR", "sum"),
                      complete_clinical=("complete_clinical", "sum"))
                 .reset_index())
    summary.to_csv(f"{args.out}/cohort_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("\nMissing clinical values by cohort:")
    print(df.groupby("cohort")[CLIN].apply(lambda d: d.isna().mean().round(3)).to_string())


if __name__ == "__main__":
    main()
