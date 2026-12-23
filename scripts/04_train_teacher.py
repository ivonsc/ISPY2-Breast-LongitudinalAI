# %% [markdown]
# # Step 4 — Teacher: clinical + T0 embedding + longitudinal FTV (privileged information)
#
# Logistic regression (class_weight="balanced") on:
#   clinical   age, menopause, tum_vol, HR, HER2, TripleNeg (as CBMS; tum_vol NOT corrected)
#   embedding  T0 CBMS CNN embedding (step 03) -> standardised -> PCA (--pca-components)
#   FTV        FTV_T0..T3 (ml), FTV_Tk / FTV_T0 (k = 1..3), indicators of absent visit T1..T3
# No T1–T3 embeddings (2026-12-19): FTV does not depend on the image geometry.
# FTV_T0 = tum_vol / 1000, corrected in the patients of ispy2pcr.data.spacing.SPACING_FIX;
# FTV_T1..T3 = ftv_ml of the IDC rows in tensors_index.csv.
#
# Protocol:
# - Imputation, scaling and PCA are inside the pipeline: fitted on train only (on the training folds in OOF).
# - C: best validation AUROC of the model fitted on the whole train split (ties -> smallest C).
# - Train probabilities are OUT-OF-FOLD (stratified --folds), the ones to distil from in step 05. Val and
#   test probabilities come from the model fitted on the whole train split.
# - The pCR of the test patients is discarded on reading; no test metric is computed (step 06 does it).
# Caveats: validation metrics are optimistic (C was chosen there). The T0 embedding comes from the CBMS
# CNN, which was trained with the train labels, so OOF removes the leak of the teacher, not that of the CNN.
# class_weight="balanced" shifts probabilities towards a 50 % prior.
#
# Usage:
#     python scripts/04_train_teacher.py --cohort results/cohort/default/cohort.csv \
#         --tensors $DATA_ROOT/tensors --run-name main      # --embeddings: default EMBEDDINGS (rdlab run emb_T0)
# On rdlab: slurm/04_train_teacher.sbatch.
# Outputs (results/04_train_teacher/<run_name>/):
#     targets_train.csv pid, fold, p_teacher: the ONLY file step 05 may read (train, out-of-fold). Val and test
#                       teacher probabilities use the T1–T3 of those patients: never for training, early
#                       stopping or lambda selection of the student. Reject runs with allow_incomplete=true.
#     predictions.csv   pid, split, fold (train), p_teacher, complete_visits (val and test for step 06)
#     c_grid.csv        validation AUROC per C
#     metrics.csv       train (OOF) and val: AUROC [95 % CI], Brier, SD of the
#                       probabilities (near 0 = useless as soft targets); val also at its Youden threshold
#     coefficients.csv  standardised coefficients of the final model
#     features.csv      FTV features per patient; ftv_t0_corrections.csv
#     teacher.joblib, config.json

# %%
import argparse
import hashlib
import json
import os
import random
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.spacing import SPACING_FIX, ftv_t0_ml  # noqa: E402
from ispy2pcr.eval.metrics import bootstrap_ci, threshold_metrics, youden_threshold  # noqa: E402

CLIN = ["age", "menopause", "tum_vol", "HR", "HER2", "TripleNeg"]
LATER = ["T1", "T2", "T3"]
FTV = ["FTV_T0"] + [f"FTV_{v}" for v in LATER] + [f"FTV_{v}_ratio" for v in LATER]
MISSING = [f"missing_{v}" for v in LATER]
MIN_SD = 0.05       # warning only
C_GRID = [float(c) for c in np.logspace(-4, 2, 13)]
EMBEDDINGS = "results/03_embeddings/emb_T0/embeddings_T0.csv"      # step 03 on rdlab, --visits T0, 982 patients


# %%
def check_stream_complete(tensors, index, pids, expected, allow):
    """A visit that IDC has but whose tensor is pending or failed is not an absent visit: refuse to treat it so.
    `expected` = patient-visits T1-T3 of the cohort in the full IDC manifest; 00c rewrites the manifest on every
    run, so after `--limit N` it is truncated and would hide pending visits. Returns (problems, n manifest)."""
    problems, n = [], None
    path = os.path.join(tensors, "idc_manifest.csv")
    if not os.path.exists(path):
        problems.append(f"{path} not found")
    else:
        m = pd.read_csv(path)
        m = m[m.PatientID.isin(pids) & m.visit.isin(LATER)]
        types = m.groupby(["PatientID", "visit"]).series_type.agg(set)
        want = {k for k, t in types.items() if {"dce", "mask"} <= t}        # the visits 00c builds
        n = len(want)
        if n != expected:
            problems.append(f"the manifest has {n} patient-visits, expected {expected} (--expected-visits): last "
                            "00c run with --limit/--patients/--visits?")
        left = sorted(want - set(zip(index.pid, index.visit)))
        if left:
            problems.append(f"{len(left)} patient-visits of IDC have no tensor yet (00c running, pending or failed), "
                            f"e.g. {left[:3]}")
    if problems and not allow:
        raise SystemExit("; ".join(problems) + ". Run 00c to the end (all patients), or use --allow-incomplete to "
                         "count them as absent visits.")
    for p in problems:
        print(f"WARNING: {p}; counted as absent visits")
    return problems, n


def ftv_features(cohort, index):
    """FTV_T0..T3 (ml), ratios to T0 and absent-visit indicators; NaN where the visit is absent."""
    f = pd.DataFrame({"pid": cohort.pid.to_numpy()})
    f["FTV_T0"] = [ftv_t0_ml(p, v) for p, v in zip(cohort.pid, cohort.tum_vol)]
    for v in LATER:
        ftv = index[index.visit == v].set_index("pid").ftv_ml
        f[f"FTV_{v}"] = f.pid.map(ftv)
        f[f"FTV_{v}_ratio"] = f[f"FTV_{v}"] / f.FTV_T0
        f[f"missing_{v}"] = f[f"FTV_{v}"].isna().astype(int)
    return f[["pid"] + FTV + MISSING]


def load_data(args):
    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val", "test"])].reset_index(drop=True)
    coh.loc[coh.split == "test", "pCR"] = np.nan            # test labels are never used here
    if coh.pid.duplicated().any() or coh.tum_vol.isna().any():
        raise SystemExit("duplicated pids or missing tum_vol in the cohort")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    index = index[(index.status == "ok") & (index.source == "idc") & index.visit.isin(LATER)]
    stream = check_stream_complete(args.tensors, index, set(coh.pid), args.expected_visits, args.allow_incomplete)
    emb = pd.read_csv(args.embeddings)
    if set(emb.visit) != {"T0"}:
        raise SystemExit(f"{args.embeddings} must have T0 embeddings only")
    emb_cols = [c for c in emb if c.startswith("img_")]
    absent = set(coh.pid) - set(emb.pid)
    if absent:
        raise SystemExit(f"{len(absent)} cohort patients without T0 embedding, e.g. {sorted(absent)[:3]}")
    ftv = ftv_features(coh, index)
    df = (coh[["pid", "split", "pCR"] + CLIN].merge(ftv, on="pid", validate="1:1")
          .merge(emb[["pid"] + emb_cols], on="pid", validate="1:1")).copy()      # copy: defragment
    df["complete_visits"] = df[MISSING].sum(axis=1) == 0
    if args.missing == "exclude":
        df = df[df.complete_visits].reset_index(drop=True)
    return df, emb_cols, stream


def make_model(emb_cols, n_pca, C=1.0, seed=0):
    def imp(strategy):      # keep_empty_features: a fold where nobody has a visit keeps its column
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    pre = ColumnTransformer([
        ("clin", imp("most_frequent"), ["menopause"]),
        ("num", imp("median"), [c for c in CLIN if c != "menopause"] + FTV),
        ("miss", "passthrough", MISSING),
        ("emb", make_pipeline(StandardScaler(), PCA(n_pca, svd_solver="full")), emb_cols),
    ], verbose_feature_names_out=False)
    return make_pipeline(pre, StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))


def choose_c(model, train, val, grid):
    """Validation AUROC for every C (fitted on the whole train split); ties -> smallest C."""
    rows = []
    for C in sorted(grid):
        m = clone(model).set_params(logisticregression__C=C).fit(train, train.pCR.astype(int))
        rows.append(dict(C=C, val_auroc=roc_auc_score(val.pCR.astype(int), m.predict_proba(val)[:, 1])))
    g = pd.DataFrame(rows)
    g["selected"] = g.index == g.val_auroc.idxmax()
    return float(g.C[g.selected].iloc[0]), g


def oof_probabilities(model, train, folds, seed):
    """Each train patient is predicted by a pipeline (imputer, scaler, PCA, LR) that never saw them."""
    y = train.pCR.astype(int).to_numpy()
    p, fold = np.full(len(train), np.nan), np.full(len(train), -1)
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, y)):
        p[b] = clone(model).fit(train.iloc[a], y[a]).predict_proba(train.iloc[b])[:, 1]
        fold[b] = k
    return p, fold


def metrics_row(name, y, p, seed):
    lo, hi = bootstrap_ci(y, p, seed=seed)
    return dict(split=name, n=len(y), n_pcr=int(y.sum()), auroc=roc_auc_score(y, p), auroc_ci_low=lo,
                auroc_ci_high=hi, brier=brier_score_loss(y, p), p_sd=float(np.std(p)))


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="cohort.csv of step 01")
    ap.add_argument("--embeddings", default=EMBEDDINGS, help="embeddings_T0.csv of step 03 (default %(default)s)")
    ap.add_argument("--tensors", required=True, help="folder with tensors_index.csv and idc_manifest.csv (00c)")
    ap.add_argument("--pca-components", type=int, default=10,
                    help="fixed a priori (~74%% of the embedding variance, no label used)")
    ap.add_argument("--c-grid", type=float, nargs="+", default=C_GRID)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--missing", choices=["indicator", "exclude"], default="indicator",
                    help="patients without some visit: indicators + train median (default), or leave them out")
    ap.add_argument("--expected-visits", type=int, default=2225,
                    help="T1-T3 patient-visits of the cohort in the full IDC manifest (2225 on 2026-12-19)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="count visits that 00c has not finished as absent (testing only)")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)

    df, emb_cols, (problems, n_manifest) = load_data(args)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"patients: train {len(train)}, val {len(val)}, test {len(test)} (no test metric is computed)")
    print("absent visits: " + ", ".join(f"{v} {int(df[f'missing_{v}'].sum())}" for v in LATER))

    model = make_model(emb_cols, args.pca_components, seed=args.seed)
    C, grid = choose_c(model, train, val, args.c_grid)
    if C in (min(args.c_grid), max(args.c_grid)) and len(args.c_grid) > 1:
        print(f"WARNING: selected C={C:g} is at the edge of the grid")
    model.set_params(logisticregression__C=C)
    p_oof, fold = oof_probabilities(model, train, args.folds, args.seed)
    model.fit(train, train.pCR.astype(int))
    p_val = model.predict_proba(val)[:, 1]
    pred = pd.concat([train.assign(p_teacher=p_oof, fold=fold), val.assign(p_teacher=p_val),
                      test.assign(p_teacher=model.predict_proba(test)[:, 1])])
    pred["fold"] = pred.fold.astype("Int64")

    y_tr, y_val = train.pCR.astype(int).to_numpy(), val.pCR.astype(int).to_numpy()
    rows = [metrics_row("train_oof", y_tr, p_oof, args.seed), metrics_row("val", y_val, p_val, args.seed)]
    rows[1].update(threshold_metrics(y_val, p_val, youden_threshold(y_val, p_val)))
    metrics = pd.DataFrame(rows)

    out = os.path.join(args.results, "04_train_teacher", args.run_name)
    os.makedirs(out, exist_ok=True)
    pred[["pid", "split", "fold", "p_teacher", "complete_visits"]].to_csv(
        os.path.join(out, "predictions.csv"), index=False)
    pred.loc[pred.split == "train", ["pid", "fold", "p_teacher"]].to_csv(
        os.path.join(out, "targets_train.csv"), index=False)
    grid.to_csv(os.path.join(out, "c_grid.csv"), index=False)
    metrics.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(dict(feature=model[:-1].get_feature_names_out(), coef=model[-1].coef_[0])).to_csv(
        os.path.join(out, "coefficients.csv"), index=False)
    df[["pid", "split"] + FTV + MISSING].to_csv(os.path.join(out, "features.csv"), index=False)
    fix = df[df.pid.isin(SPACING_FIX)]
    pd.DataFrame(dict(pid=fix.pid, split=fix.split, tum_vol_ml=fix.tum_vol / 1000,
                      factor=[SPACING_FIX[p][1] for p in fix.pid], FTV_T0=fix.FTV_T0)).to_csv(
        os.path.join(out, "ftv_t0_corrections.csv"), index=False)
    joblib.dump(model, os.path.join(out, "teacher.joblib"))
    pca = model[0].named_transformers_["emb"][-1]
    cfg = dict(vars(args), selected_C=C, pca_explained_variance=float(pca.explained_variance_ratio_.sum()),
               n=dict(train=len(train), val=len(val), test=len(test)), manifest_visits=n_manifest,
               stream_problems=problems,
               sklearn=sklearn.__version__, md5={k: md5(p) for k, p in dict(
                   cohort=args.cohort, embeddings=args.embeddings,
                   index=os.path.join(args.tensors, "tensors_index.csv")).items()})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"C = {C:g} | PCA {args.pca_components} components, {cfg['pca_explained_variance']:.0%} of the variance")
    print(metrics.round(3).to_string(index=False))
    if metrics.p_sd[0] < MIN_SD:
        print(f"WARNING: SD of the train p_teacher = {metrics.p_sd[0]:.3f}: almost constant, distilling it only pulls "
              "the student to 0.5 (C too small?)")
    print(f"-> {out}")
    return metrics


if __name__ == "__main__":
    main()
