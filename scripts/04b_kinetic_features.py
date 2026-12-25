# %% [markdown]
# # Step 4b — Kinetic features inside the tumour mask, per visit (T0–T3), for the teacher v2
#
# Per patient and visit, on the centre slice of the 2.5D tensor (channels 3, 4, 5 = pre, early, late phase of the
# patient's metadata pre / post_early / post_late; T1–T3 take the T0 phases, `clamped` if a phase was replaced) and
# inside the centre-slice tumour mask (T0: 02d; T1–T3: 02e), with S0, S1, S2 = mean signal of pre, early, late:
#   PE   = (S1 - S0) / S0            peak (early) percent enhancement, as a fraction
#   LE   = (S2 - S0) / S0            late enhancement
#   SER  = (S1 - S0) / (S2 - S0)     signal enhancement ratio (NaN if |S2 - S0| < 1e-3 * S0)
# SER is clipped to [SER_MIN, SER_MAX] = [0, 3] (fixed a priori 2026-12-25, methods review, before any full_kin result:
# a denominator just above the NaN guard gives SER ~1e2-1e3, which would dominate a standardised LR; the clinical
# range sits around 0.9 / 1.1); dSER uses the clipped values. ser_nan_<v> = SER NaN although PE exists (|S2 - S0| tiny).
# Definitions fixed a priori (2026-12-24, before any result). Mean signals in the mask, not voxelwise ratios (robust
# to noisy voxels with S0 ~ 0). Changes vs T0: d<feat>_Tk = <feat>_Tk - <feat>_T0.
# Indicators per later visit: missing_Tk (no visit), voi_fallback_Tk (FTV < 0.5 ml: the slice came from the VOI box),
# clamped_Tk (a phase replaced), kin_nan_Tk (visit present but the centre-slice mask is empty -> features NaN).
# T0 from the BreastDCEDL crop, T1–T3 from IDC: the same images (02b: r = 1.000), so intensities are comparable.
# A visit with an ok tensor but no ok mask is NOT an absent visit: refused unless --allow-missing-masks.
#
# Usage:
#     python scripts/04b_kinetic_features.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --t0-masks $DATA_ROOT/t0_masks --visit-masks $DATA_ROOT/visit_masks
# Outputs (results/04b_kinetic_features/<run_name>/): kinetic_features.csv (pid + KIN columns), summary.csv,
#     config.json (md5 of the inputs)

# %%
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

VISITS = ["T0", "T1", "T2", "T3"]
LATER = VISITS[1:]
FEATS = ["PE", "LE", "SER"]
KIN = ([f"{f}_{v}" for v in VISITS for f in FEATS] + [f"d{f}_{v}" for v in LATER for f in FEATS])
FLAGS = (["kin_nan_T0", "ser_nan_T0"]
         + [f"{k}_{v}" for v in LATER for k in ("voi_fallback", "clamped", "kin_nan", "seg_excluded", "ser_nan")])
# seg_excluded_<v> (2026-12-24): the 02e SEG of the visit did not pass the transposed-SEG checks -> no mask, kinetics
# NaN (kin_nan = 1), counted as absent for kinetics only (missing_<v> stays the FTV / tensor presence)
SER_EPS = 1e-3
SER_MIN, SER_MAX = 0.0, 3.0


# %%
def kinetics(x, mask):
    """PE, LE, SER from the centre-slice channels (3, 4, 5) inside `mask`; NaN if the mask is empty."""
    m = mask.astype(bool)
    if not m.any():
        return dict(PE=np.nan, LE=np.nan, SER=np.nan)
    s0, s1, s2 = (float(x[c][m].mean()) for c in (3, 4, 5))
    if s0 <= 0:
        return dict(PE=np.nan, LE=np.nan, SER=np.nan)
    den = s2 - s0
    ser = float(np.clip((s1 - s0) / den, SER_MIN, SER_MAX)) if abs(den) >= SER_EPS * s0 else np.nan
    return dict(PE=(s1 - s0) / s0, LE=den / s0, SER=ser)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build(coh, index, vm, args, excluded=frozenset()):
    rows, problems = [], []
    idx = index.set_index(["pid", "visit"])
    for pid in coh.pid:
        r = {"pid": pid}
        x0 = np.load(os.path.join(args.tensors, f"{pid}_T0.npy"))
        m0 = np.load(os.path.join(args.t0_masks, f"{pid}_T0_mask.npy"))
        for f, v in kinetics(x0, m0).items():
            r[f"{f}_T0"] = v
        r["kin_nan_T0"] = int(np.isnan(r["PE_T0"]))         # e.g. empty central-slice T0 mask (02d roi_fallback)
        r["ser_nan_T0"] = int(np.isnan(r["SER_T0"]) and not np.isnan(r["PE_T0"]))
        for v in LATER:
            present = (pid, v) in idx.index
            r[f"missing_{v}"] = int(not present)
            r[f"voi_fallback_{v}"] = r[f"clamped_{v}"] = r[f"kin_nan_{v}"] = r[f"seg_excluded_{v}"] = 0
            k = dict(PE=np.nan, LE=np.nan, SER=np.nan)
            if present:
                if (pid, v) in excluded:
                    r[f"seg_excluded_{v}"] = r[f"kin_nan_{v}"] = 1
                elif (pid, v) not in vm.index:
                    problems.append((pid, v))
                    r[f"kin_nan_{v}"] = 1
                else:
                    mrow = vm.loc[(pid, v)]
                    x = np.load(os.path.join(args.tensors, f"{pid}_{v}.npy"))
                    m = np.load(os.path.join(args.visit_masks, f"{pid}_{v}_mask.npy"))
                    if m.shape != x.shape[1:] or int(mrow.z_center) != int(idx.loc[(pid, v)].z_center):
                        raise SystemExit(f"{pid} {v}: 02e mask (shape {m.shape}, z {mrow.z_center}) does not match "
                                         f"the tensor (shape {x.shape[1:]}, z {idx.loc[(pid, v)].z_center}): rerun 02e")
                    k = kinetics(x, m)
                    r[f"voi_fallback_{v}"] = int(mrow.voi_fallback)
                    r[f"clamped_{v}"] = int(mrow.clamped)
                    r[f"kin_nan_{v}"] = int(np.isnan(k["PE"]))
            r[f"ser_nan_{v}"] = int(np.isnan(k["SER"]) and not np.isnan(k["PE"]))
            for f in FEATS:
                r[f"{f}_{v}"] = k[f]
                r[f"d{f}_{v}"] = k[f] - r[f"{f}_T0"]
        rows.append(r)
    return pd.DataFrame(rows), problems


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True, help="tensor folder (tensors_index.csv, <pid>_<visit>.npy)")
    ap.add_argument("--t0-masks", required=True, help="02d folder (<pid>_T0_mask.npy, masks_index.csv)")
    ap.add_argument("--visit-masks", required=True, help="02e folder (<pid>_<visit>_mask.npy, visit_masks.csv)")
    ap.add_argument("--allow-missing-masks", action="store_true",
                    help="count visits whose 02e mask failed as kin_nan (default: refuse)")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic step); kept for uniformity")
    args = ap.parse_args(argv)

    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val", "test"])].reset_index(drop=True)
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    index = index[(index.status == "ok") & (((index.visit == "T0") & (index.source == "breastdcedl"))
                                            | ((index.visit != "T0") & (index.source == "idc")))]
    if index.duplicated(["pid", "visit"]).any():
        raise SystemExit("duplicated pid-visit rows in tensors_index.csv")
    miss0 = sorted(set(coh.pid) - set(index[index.visit == "T0"].pid))
    if miss0:
        raise SystemExit(f"{len(miss0)} patients without an ok T0 tensor, e.g. {miss0[:3]}")
    later = index[index.visit.isin(LATER) & index.pid.isin(coh.pid)]
    vm = pd.read_csv(os.path.join(args.visit_masks, "visit_masks.csv"))
    excluded = set(map(tuple, vm[vm.status.astype(str).str.startswith("excluded")][["pid", "visit"]].values))
    vm = vm[vm.status == "ok"].set_index(["pid", "visit"])
    df, problems = build(coh, later, vm, args, excluded)
    for p in sorted(excluded & set(zip(later.pid, later.visit))):
        print(f"WARNING: {p[0]} {p[1]}: 02e SEG excluded (transposed-SEG checks) -> kinetics NaN, seg_excluded = 1")
    if problems and not args.allow_missing_masks:
        raise SystemExit(f"{len(problems)} T1-T3 visits have a tensor but no ok 02e mask (not absent visits), e.g. "
                         f"{problems[:3]}: rerun 02e, or --allow-missing-masks")
    for p in problems:
        print(f"WARNING: {p[0]} {p[1]}: no 02e mask -> kin_nan")
    for p in df.pid[df.kin_nan_T0 == 1]:
        print(f"WARNING: {p}: T0 kinetics NaN (empty central-slice T0 mask): kin_nan_T0 = 1, imputed downstream")

    out = os.path.join(args.results, "04b_kinetic_features", args.run_name)
    os.makedirs(out, exist_ok=True)
    df = df[["pid"] + KIN + [f"missing_{v}" for v in LATER] + FLAGS]
    df.to_csv(os.path.join(out, "kinetic_features.csv"), index=False)
    s = pd.DataFrame([dict(visit=v, present=int((df[f"missing_{v}"] == 0).sum()) if v != "T0" else len(df),
                           kin_nan=int(df[f"PE_{v}"].isna().sum()),
                           voi_fallback=int(df[f"voi_fallback_{v}"].sum()) if v != "T0" else 0,
                           clamped=int(df[f"clamped_{v}"].sum()) if v != "T0" else 0,
                           PE_median=df[f"PE_{v}"].median(), SER_median=df[f"SER_{v}"].median()) for v in VISITS])
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    cfg = dict(vars(args), n=len(df), ser_eps=SER_EPS, ser_clip=[SER_MIN, SER_MAX], missing_masks=[list(p) for p in problems],
               md5=dict(cohort=md5(args.cohort), index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        t0_masks=md5(os.path.join(args.t0_masks, "masks_index.csv")),
                        visit_masks=md5(os.path.join(args.visit_masks, "visit_masks.csv"))))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(s.round(3).to_string(index=False))
    print(f"-> {out}/kinetic_features.csv")
    return df


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
