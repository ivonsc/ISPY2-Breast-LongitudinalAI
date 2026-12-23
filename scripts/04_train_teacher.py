# %% [markdown]
# # Step 4 — Teacher: clinical + T0 embedding + longitudinal FTV (privileged information)
#
# Logistic regression (class_weight="balanced"). Feature sets (--feature-set; default: all four, same protocol):
#   clinical      age, menopause, tum_vol, HR, HER2, TripleNeg (as CBMS; tum_vol NOT corrected)
#   clinical_emb  clinical + T0 CBMS CNN embedding (step 03) -> standardised -> PCA (--pca-components)
#   clinical_ftv  clinical + FTV features
#   full          clinical + embedding + FTV features   (the teacher of step 05)
# FTV features (no T1–T3 embeddings, 2026-12-19: FTV does not depend on the image geometry):
#   FTV_T0..T3                     ml
#   FTV_Tk_logratio  (k = 1..3)    log(FTV_Tk + eps) - log(FTV_T0 + eps)     (eps = --ftv-eps, fixed a priori)
#   FTV_Tk_reduction (k = 1..3)    1 - FTV_Tk / FTV_T0
#   missing_Tk       (k = 1..3)    1 if the visit is absent (its FTV features are imputed with the train median)
# FTV_T0 = tum_vol / 1000, corrected in the 4 patients of ispy2pcr.data.spacing.SPACING_FIX.
# FTV_T1..T3 = ftv_ml of the IDC rows of tensors_index.csv: voxels of the whole tumour mask x voxel volume (step 02),
# independent of the slice rule; voi_fallback visits keep their real (small, possibly 0) FTV.
#
# Protocol (identical for every feature set):
# - Imputation, scaling and PCA are inside the pipeline: fitted on train only (on the training folds in OOF).
# - C: best validation AUROC of the model fitted on the whole train split (ties -> smallest C). A C at the edge
#   of the grid is reported (c_at_edge).
# - Train probabilities are OUT-OF-FOLD (stratified --folds, same folds for every set), the ones to distil from in
#   step 05. Val and test probabilities come from the model fitted on the whole train split.
# - The pCR of the test patients is discarded on reading; no test metric is computed (step 06 does it).
# Caveats: validation metrics are optimistic (C was chosen there). The T0 embedding comes from the CBMS
# CNN, which was trained with the train labels, so OOF removes the leak of the teacher, not that of the CNN.
# class_weight="balanced" shifts probabilities towards a 50 % prior. The univariate FTV AUROCs use train labels
# only and are descriptive (no feature selection is made from them).
#
# Usage:
#     python scripts/04_train_teacher.py --cohort results/cohort/default/cohort.csv \
#         --tensors $DATA_ROOT/tensors --run-name main      # --embeddings: default EMBEDDINGS (rdlab run emb_T0)
# On rdlab: slurm/04_train_teacher.sbatch.
# Outputs (results/04_train_teacher/<run_name>/):
#     comparison.csv          one row per feature set x split (train_oof, val): AUROC [95 % CI], Brier, SD, C,
#                             c_at_edge ("", "lower" or "upper")
#     An existing run folder is never reused (refused): every run writes a fresh <run_name>.
#     ftv_univariate.csv      train AUROC of every FTV feature (patients where it is present)
#     features.csv            FTV features per patient; ftv_t0_corrections.csv; config.json
#     <feature_set>/
#       targets_train.csv     pid, fold, p_teacher: the ONLY file step 05 may read (train, out-of-fold); step 05
#                             uses full/. Val and test teacher probabilities use the T1–T3 of those patients: never
#                             for training, early stopping or lambda selection of the student.
#                             Reject runs with allow_incomplete=true.
#       predictions.csv       pid, split, fold (train), p_teacher, complete_visits (val and test for step 06)
#       c_grid.csv            validation AUROC per C
#       metrics.csv           train (OOF) and val: AUROC [95 % CI], Brier, SD of the probabilities (near 0 = useless
#                             as soft targets); val also at its Youden threshold
#       coefficients.csv      standardised coefficients of the final model; teacher.joblib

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
FTV = (["FTV_T0"] + [f"FTV_{v}" for v in LATER] + [f"FTV_{v}_logratio" for v in LATER]
       + [f"FTV_{v}_reduction" for v in LATER])
MISSING = [f"missing_{v}" for v in LATER]
FEATURE_SETS = {"clinical": (False, False), "clinical_emb": (True, False),     # name -> (embedding, FTV)
                "clinical_ftv": (False, True), "full": (True, True)}
FTV_EPS = 0.01      # ml (~14 voxels of 0.6 x 0.6 x 2 mm), fixed a priori (2026-12-24) before seeing its effect
MIN_SD = 0.05       # warning only
C_GRID = [float(c) for c in np.logspace(-4, 4, 17)]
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


def ftv_features(cohort, index, eps=FTV_EPS):
    """FTV_T0..T3 (ml), log-ratio and relative reduction to T0, absent-visit indicators; NaN where absent."""
    f = pd.DataFrame({"pid": cohort.pid.to_numpy()})
    f["FTV_T0"] = [ftv_t0_ml(p, v) for p, v in zip(cohort.pid, cohort.tum_vol)]
    if not (f.FTV_T0 > 0).all():
        raise SystemExit(f"FTV_T0 <= 0 for {f.pid[f.FTV_T0 <= 0].tolist()[:3]}: the relative reduction is undefined")
    for v in LATER:
        ftv = index[index.visit == v].set_index("pid").ftv_ml
        f[f"FTV_{v}"] = f.pid.map(ftv)
        f[f"FTV_{v}_logratio"] = np.log(f[f"FTV_{v}"] + eps) - np.log(f.FTV_T0 + eps)
        f[f"FTV_{v}_reduction"] = 1 - f[f"FTV_{v}"] / f.FTV_T0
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
    bad = index[~(index.ftv_ml >= 0)]           # also NaN: an ok visit always has an FTV (0 if the mask is empty)
    if len(bad):
        raise SystemExit(f"{len(bad)} ok IDC visits without a valid ftv_ml, e.g. {bad[['pid', 'visit']].values[:3]}")
    if index.duplicated(["pid", "visit"]).any():
        raise SystemExit("duplicated pid-visit rows in tensors_index.csv")
    stream = check_stream_complete(args.tensors, index, set(coh.pid), args.expected_visits, args.allow_incomplete)
    emb = pd.read_csv(args.embeddings)
    if set(emb.visit) != {"T0"}:
        raise SystemExit(f"{args.embeddings} must have T0 embeddings only")
    emb_cols = [c for c in emb if c.startswith("img_")]
    absent = set(coh.pid) - set(emb.pid)
    if absent:
        raise SystemExit(f"{len(absent)} cohort patients without T0 embedding, e.g. {sorted(absent)[:3]}")
    ftv = ftv_features(coh, index, getattr(args, "ftv_eps", FTV_EPS))
    df = (coh[["pid", "split", "pCR"] + CLIN].merge(ftv, on="pid", validate="1:1")
          .merge(emb[["pid"] + emb_cols], on="pid", validate="1:1")).copy()      # copy: defragment
    df["complete_visits"] = df[MISSING].sum(axis=1) == 0
    if args.missing == "exclude":
        df = df[df.complete_visits].reset_index(drop=True)
    return df, emb_cols, stream


def make_model(emb_cols, n_pca, C=1.0, seed=0, feature_set="full"):
    use_emb, use_ftv = FEATURE_SETS[feature_set]

    def imp(strategy):      # keep_empty_features: a fold where nobody has a visit keeps its column
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    parts = [("clin", imp("most_frequent"), ["menopause"]),
             ("num", imp("median"), [c for c in CLIN if c != "menopause"] + (FTV if use_ftv else []))]
    if use_ftv:
        parts.append(("miss", "passthrough", MISSING))
    if use_emb:
        parts.append(("emb", make_pipeline(StandardScaler(), PCA(n_pca, svd_solver="full")), emb_cols))
    pre = ColumnTransformer(parts, verbose_feature_names_out=False)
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


def ftv_univariate(train):
    """Train AUROC of each FTV feature on the patients where it is present (> 0.5: higher value -> pCR)."""
    rows = []
    for c in FTV:
        ok = train[c].notna()
        y = train.pCR[ok].astype(int)
        rows.append(dict(feature=c, n=int(ok.sum()), n_pcr=int(y.sum()),
                         auroc_train=roc_auc_score(y, train[c][ok]) if y.nunique() == 2 else np.nan))
    return pd.DataFrame(rows)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def fit_feature_set(name, train, val, test, emb_cols, args, out):
    """Same protocol for every feature set; writes <out>/<name>/ and returns (comparison rows, config)."""
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    model = make_model(emb_cols, args.pca_components, seed=args.seed, feature_set=name)
    C, grid = choose_c(model, train, val, args.c_grid)
    edge = ("" if len(args.c_grid) < 2 else "lower" if C == min(args.c_grid)
            else "upper" if C == max(args.c_grid) else "")     # lower edge: often a flat val AUROC (ties -> smallest)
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

    pred[["pid", "split", "fold", "p_teacher", "complete_visits"]].to_csv(
        os.path.join(d, "predictions.csv"), index=False)
    pred.loc[pred.split == "train", ["pid", "fold", "p_teacher"]].to_csv(
        os.path.join(d, "targets_train.csv"), index=False)
    grid.to_csv(os.path.join(d, "c_grid.csv"), index=False)
    metrics.to_csv(os.path.join(d, "metrics.csv"), index=False)
    pd.DataFrame(dict(feature=model[:-1].get_feature_names_out(), coef=model[-1].coef_[0])).to_csv(
        os.path.join(d, "coefficients.csv"), index=False)
    joblib.dump(model, os.path.join(d, "teacher.joblib"))
    cfg = dict(selected_C=C, c_at_edge=edge, n_features=len(model[-1].coef_[0]))
    if FEATURE_SETS[name][0]:
        cfg["pca_explained_variance"] = float(
            model[0].named_transformers_["emb"][-1].explained_variance_ratio_.sum())
    comp = metrics[["split", "n", "n_pcr", "auroc", "auroc_ci_low", "auroc_ci_high", "brier", "p_sd"]].copy()
    comp.insert(0, "feature_set", name)
    comp["C"], comp["c_at_edge"], comp["n_features"] = C, edge, cfg["n_features"]
    return comp, cfg


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="cohort.csv of step 01")
    ap.add_argument("--embeddings", default=EMBEDDINGS, help="embeddings_T0.csv of step 03 (default %(default)s)")
    ap.add_argument("--tensors", required=True, help="folder with tensors_index.csv and idc_manifest.csv (00c)")
    ap.add_argument("--feature-set", choices=[*FEATURE_SETS, "all"], default="all",
                    help="one feature set, or all four with the same protocol (default)")
    ap.add_argument("--pca-components", type=int, default=10,
                    help="fixed a priori (no label used; 77%% of the embedding variance on rdlab)")
    ap.add_argument("--c-grid", type=float, nargs="+", default=C_GRID, help="default 1e-4 .. 1e4 (17 values)")
    ap.add_argument("--ftv-eps", type=float, default=FTV_EPS,
                    help="ml added inside the log of the FTV log-ratio (fixed a priori, do not tune)")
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
    sets = list(FEATURE_SETS) if args.feature_set == "all" else [args.feature_set]

    df, emb_cols, (problems, n_manifest) = load_data(args)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"patients: train {len(train)}, val {len(val)}, test {len(test)} (no test metric is computed)")
    print("absent visits: " + ", ".join(f"{v} {int(df[f'missing_{v}'].sum())}" for v in LATER))

    out = os.path.join(args.results, "04_train_teacher", args.run_name)
    stale = [f for f in ("targets_train.csv", "comparison.csv") if os.path.exists(os.path.join(out, f))]
    if stale:       # an older layout (targets at the top) or another run would be mixed with this one
        raise SystemExit(f"{out} already has {', '.join(stale)}: use another --run-name (RUN_NAME in the sbatch)")
    os.makedirs(out, exist_ok=True)
    uni = ftv_univariate(train)
    uni.to_csv(os.path.join(out, "ftv_univariate.csv"), index=False)
    print("train AUROC of each FTV feature (patients where present; > 0.5: higher -> pCR):")
    print(uni.round(3).to_string(index=False))

    comps, per_set = [], {}
    for name in sets:
        comp, per_set[name] = fit_feature_set(name, train, val, test, emb_cols, args, out)
        comps.append(comp)
    comparison = pd.concat(comps, ignore_index=True)
    comparison.to_csv(os.path.join(out, "comparison.csv"), index=False)

    df[["pid", "split"] + FTV + MISSING].to_csv(os.path.join(out, "features.csv"), index=False)
    fix = df[df.pid.isin(SPACING_FIX)]
    pd.DataFrame(dict(pid=fix.pid, split=fix.split, tum_vol_ml=fix.tum_vol / 1000,
                      factor=[SPACING_FIX[p][1] for p in fix.pid], FTV_T0=fix.FTV_T0)).to_csv(
        os.path.join(out, "ftv_t0_corrections.csv"), index=False)
    cfg = dict(vars(args), feature_sets=per_set, n=dict(train=len(train), val=len(val), test=len(test)),
               manifest_visits=n_manifest, stream_problems=problems,
               sklearn=sklearn.__version__, md5={k: md5(p) for k, p in dict(
                   cohort=args.cohort, embeddings=args.embeddings,
                   index=os.path.join(args.tensors, "tensors_index.csv")).items()})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\ncomparison (C chosen on val AUROC, grid {min(args.c_grid):g}..{max(args.c_grid):g}; "
          "val metrics are optimistic):")
    print(comparison.round(3).to_string(index=False))
    for name, c in per_set.items():
        if c["c_at_edge"]:
            print(f"WARNING: {name}: selected C={c['selected_C']:g} is at the {c['c_at_edge']} edge of the grid")
    low = comparison[(comparison.split == "train_oof") & (comparison.p_sd < MIN_SD)]
    for name, sd in zip(low.feature_set, low.p_sd):
        print(f"WARNING: {name}: SD of the train p_teacher = {sd:.3f}: almost constant, distilling it only pulls "
              "the student to 0.5 (C too small?)")
    print(f"-> {out}  (step 05 reads {os.path.join(out, 'full', 'targets_train.csv')})")
    return comparison


if __name__ == "__main__":
    main()
