# %% [markdown]
# # Step 4 — Teacher: clinical + T0 embedding + longitudinal FTV (privileged information)
#
# Logistic regression (class_weight="balanced"). Feature sets (--feature-set; default: all four, same protocol):
#   clinical      age, menopause, tum_vol, HR, HER2, TripleNeg (as CBMS; tum_vol NOT corrected)
#   clinical_emb  clinical + T0 CBMS CNN embedding (step 03) -> standardised -> PCA (--pca-components)
#   clinical_ftv  clinical + FTV features
#   full          clinical + embedding + FTV features   (the teacher of step 05)
#   full_kin      full + kinetic features of 04b (--kinetic; teacher-v2 branch): PE, LE (late enhancement), SER per
#                 visit T0-T3 and their changes vs T0 (dPE / dLE / dSER_Tk), + flags kin_nan_T0..T3, voi_fallback_Tk,
#                 clamped_Tk, seg_excluded_Tk, ser_nan_T0..T3 (0/1, passthrough); kinetic NaN -> train median (inside
#                 the pipeline); SER clipped to [0, 3] in 04b
#   full_kin_cnn  full_kin + the longitudinal CNN of 04c as one feature (--cnn-teacher, feature set longitudinal):
#                 cnn_logit = logit(p) (p clipped to [1e-6, 1 - 1e-6]; logit fixed a priori 2026-12-25: the scale of a
#                 stacked probability). Train: the 04c out-of-fold p. Val / test: mean of the 04c fold models
#                 (p_teacher_folds), i.e. models of the same kind as those behind the OOF values (fitted on 4/5 of
#                 train), not the 04c final model. The 04c outer folds must be the ones of this run (same --folds,
#                 --seed and train patients; checked, else refused).
#   Teacher rule (decided 2026-12-25 before any full_kin / full_kin_cnn result, rule (b)): full_kin replaces full as the
#   step-05 teacher only if the paired bootstrap 95 % CI (2000 resamples, --seed) of AUROC(full_kin) - AUROC(full) on
#   train_oof lies entirely above 0 (diff_ci_low > 0); otherwise full stays. full_kin_cnn is never the main teacher,
#   only an ablation (role "ablation"). The decision is printed and stored in config.json (teacher_rule); val is not
#   used for it. vs_full.csv compares every set with full on the same patients (train_oof and val).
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
# - Imputation, scaling and PCA are inside the pipeline, fitted only on the rows a model is trained on (train, a
#   training fold or an inner training fold). Every input of the LR is standardised by the final StandardScaler
#   (clinical, FTV, missing_Tk, PCA scores); the embedding is also standardised before the PCA.
# - C (2026-12-24): inner stratified --folds CV on TRAIN only, mean held-out log-loss (unweighted, as decided; the LR
#   is fitted at a balanced 50 % prior, so the score also carries a constant prior miscalibration), ties -> smallest
#   C. Validation is not used for any choice: it is a held-out set, reported only. A C at either edge of the grid is
#   flagged (c_at_edge "lower" / "upper").
# - Train probabilities are OUT-OF-FOLD and NESTED (stratified --folds, same outer folds for every set): each outer
#   fold chooses its own C by inner CV on its training part (oof_folds.csv), so no train probability comes from a C
#   chosen with that patient. These are the targets distilled in step 05. Val and test probabilities come from the
#   model fitted on the whole train split with the C chosen on the whole train split.
# - The pCR of the test patients is discarded on reading; no test metric is computed (step 06 does it).
# - "full" is the teacher of step 05 (fixed before results); clinical_ftv is reported as an ablation, clinical and
#   clinical_emb as baselines (column role).
# Caveat full_kin_cnn (stacking): the cnn_logit of a training row was produced by a 04c fold model that saw the labels
# of the other folds, including the held-out patients of the step-04 outer fold (second-order leak of plain stacking;
# avoiding it would need a 04c refit inside every outer fold). The held-out patient's own cnn_logit is out-of-fold.
# The same holds inside the inner CV that chooses C, which can push C towards trusting cnn_logit too much. So its
# train_oof AUROC is optimistic and NOT comparable with the other sets (vs_full.csv column comparable = False); val is
# an unbiased measurement (of a model that may over-weight cnn_logit).
# Caveats: val AUROC and Brier are unbiased (val chooses nothing), but the val threshold metrics use a Youden
# threshold chosen on val itself (optimistic). The T0 embedding comes from the CBMS
# CNN, which was trained with the train labels, so OOF removes the leak of the teacher, not that of the CNN.
# class_weight="balanced" shifts probabilities towards a 50 % prior. The univariate FTV AUROCs use train labels
# only and are descriptive (no feature selection is made from them).
#
# Usage:
#     python scripts/04_train_teacher.py --cohort results/cohort/default/cohort.csv \
#         --tensors $DATA_ROOT/tensors --run-name main      # --embeddings: default EMBEDDINGS (rdlab run emb_T0)
# On rdlab: slurm/04_train_teacher.sbatch.
# Outputs (results/04_train_teacher/<run_name>/):
#     comparison.csv          one row per feature set x split (train_oof, val): role, AUROC [95 % CI], Brier, SD,
#                             mean p, C, c_at_edge ("", "lower" or "upper"), oof_folds_at_edge (outer folds whose C is
#                             at an edge)
#     vs_full.csv             every set vs full, train_oof and val: AUROC difference, paired bootstrap 95 % CI, DeLong p
#                             (unadjusted; descriptive); comparable = False for full_kin_cnn train_oof (stacking leak)
#     An existing run folder is never reused (refused): every run writes a fresh <run_name>.
#     ftv_univariate.csv      train AUROC of every FTV feature (patients where it is present)
#     features.csv            FTV features per patient; ftv_t0_corrections.csv; config.json
#     <feature_set>/
#       targets_train.csv     pid, fold, p_teacher: the ONLY file step 05 may read (train, out-of-fold); step 05
#                             uses full/. Val and test teacher probabilities use the T1–T3 of those patients: never
#                             for training, early stopping or lambda selection of the student.
#                             Reject runs with allow_incomplete=true.
#       predictions.csv       pid, split, fold (train), p_teacher, complete_visits (val and test for step 06)
#       c_grid.csv            inner-CV log-loss (mean, SD) per C on the whole train split, selected flag
#       oof_folds.csv         per outer fold: C chosen by its own inner CV, c_at_edge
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.spacing import SPACING_FIX, ftv_t0_ml  # noqa: E402
from ispy2pcr.eval.metrics import (bootstrap_ci, bootstrap_diff_ci, delong_test, threshold_metrics,  # noqa: E402
                                   youden_threshold)

CLIN = ["age", "menopause", "tum_vol", "HR", "HER2", "TripleNeg"]
LATER = ["T1", "T2", "T3"]
FTV = (["FTV_T0"] + [f"FTV_{v}" for v in LATER] + [f"FTV_{v}_logratio" for v in LATER]
       + [f"FTV_{v}_reduction" for v in LATER])
MISSING = [f"missing_{v}" for v in LATER]
KIN_SET = "full_kin"    # teacher-v2 candidate (--kinetic, step 04b): full + kinetic features T0-T3 and flags
CNN_SET = "full_kin_cnn"    # full_kin + logit of the 04c longitudinal CNN (--cnn-teacher)
CNN_COL = "cnn_logit"
KIN_FLAGS = ("voi_fallback_", "clamped_", "kin_nan_", "seg_excluded_", "ser_nan_")
P_CLIP = 1e-6
FEATURE_SETS = {"clinical": (False, False), "clinical_emb": (True, False),     # name -> (embedding, FTV)
                "clinical_ftv": (False, True), "full": (True, True)}
ROLE = {"clinical": "baseline", "clinical_emb": "baseline", "clinical_ftv": "ablation",
        "full": "teacher", KIN_SET: "candidate", CNN_SET: "ablation"}       # "full" = the teacher of step 05, fixed 2026-12-19 before any result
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


def make_model(emb_cols, n_pca, C=1.0, seed=0, feature_set="full", kin_cols=None):
    use_cnn = feature_set == CNN_SET
    use_kin = feature_set in (KIN_SET, CNN_SET)
    use_emb, use_ftv = (True, True) if use_kin else FEATURE_SETS[feature_set]

    def imp(strategy):      # keep_empty_features: a fold where nobody has a visit keeps its column
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    parts = [("clin", imp("most_frequent"), ["menopause"]),
             ("num", imp("median"), [c for c in CLIN if c != "menopause"] + (FTV if use_ftv else []))]
    if use_ftv:
        parts.append(("miss", "passthrough", MISSING))
    if use_kin:
        num, flags = kin_cols
        parts.append(("kin", imp("median"), num))
        parts.append(("kinflags", "passthrough", flags))
    if use_cnn:
        parts.append(("cnn", "passthrough", [CNN_COL]))     # never NaN (checked on loading)
    if use_emb:
        parts.append(("emb", make_pipeline(StandardScaler(), PCA(n_pca, svd_solver="full")), emb_cols))
    pre = ColumnTransformer(parts, verbose_feature_names_out=False)
    return make_pipeline(pre, StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))


def c_edge(C, grid):
    """'lower' / 'upper' if C is (numerically) the smallest / largest value of the grid, else ''."""
    if len(grid) < 2:
        return ""
    return "lower" if np.isclose(C, min(grid), rtol=1e-9, atol=0) else (
        "upper" if np.isclose(C, max(grid), rtol=1e-9, atol=0) else "")


def choose_c(model, data, grid, folds, seed):
    """Inner stratified CV on `data` only (train, or the training part of an outer fold): mean held-out log-loss
    for every C, the whole pipeline refitted in each inner fold; smallest log-loss wins, ties -> smallest C."""
    y = data.pCR.astype(int).to_numpy()
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(data, y))
    rows = []
    for C in sorted(grid):
        m = clone(model).set_params(logisticregression__C=C)
        losses = [log_loss(y[b], m.fit(data.iloc[a], y[a]).predict_proba(data.iloc[b])[:, 1], labels=[0, 1])
                  for a, b in splits]
        rows.append(dict(C=C, cv_logloss=float(np.mean(losses)), cv_logloss_sd=float(np.std(losses))))
    g = pd.DataFrame(rows)
    g["selected"] = g.index == g.cv_logloss.idxmin()        # idxmin: first minimum = smallest C on ties
    return float(g.C[g.selected].iloc[0]), g


def oof_probabilities(model, train, grid, folds, seed):
    """Nested: each outer fold chooses its own C by inner CV on its training part, then predicts its held-out
    patients with a pipeline (imputer, scalers, PCA, LR) that never saw them. Returns (p, fold, per-fold table)."""
    y = train.pCR.astype(int).to_numpy()
    p, fold, rows = np.full(len(train), np.nan), np.full(len(train), -1), []
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, y)):
        C, _ = choose_c(model, train.iloc[a], grid, folds, seed + 1)
        p[b] = clone(model).set_params(logisticregression__C=C).fit(train.iloc[a], y[a]).predict_proba(
            train.iloc[b])[:, 1]
        fold[b] = k
        rows.append(dict(fold=k, n_fit=len(a), n_pred=len(b), C=C, c_at_edge=c_edge(C, grid)))
    return p, fold, pd.DataFrame(rows)


def metrics_row(name, y, p, seed):
    lo, hi = bootstrap_ci(y, p, seed=seed)
    return dict(split=name, n=len(y), n_pcr=int(y.sum()), auroc=roc_auc_score(y, p), auroc_ci_low=lo,
                auroc_ci_high=hi, brier=brier_score_loss(y, p), p_sd=float(np.std(p)))


def compare_with_full(preds, seed):
    """Every feature set vs full on the same patients: AUROC difference, paired bootstrap CI, DeLong p."""
    if "full" not in preds:
        return pd.DataFrame()
    rows = []
    for name, pr in preds.items():
        if name == "full":
            continue
        for split, s in (("train_oof", "train"), ("val", "val")):
            a = pr[pr.split == s].set_index("pid")
            b = preds["full"][preds["full"].split == s].set_index("pid").loc[a.index]
            y = a.pCR.astype(int).to_numpy()
            auc1, auc2, p = delong_test(y, a.p_teacher.to_numpy(), b.p_teacher.to_numpy())
            lo, hi = bootstrap_diff_ci(y, a.p_teacher.to_numpy(), b.p_teacher.to_numpy(), seed=seed)
            rows.append(dict(feature_set=name, split=split, n=len(y), auroc=auc1, auroc_full=auc2,
                             diff=auc1 - auc2, diff_ci_low=lo, diff_ci_high=hi, delong_p=p,
                             comparable=not (name == CNN_SET and split == "train_oof")))   # stacking leak
    return pd.DataFrame(rows)


def teacher_rule(vs_full):
    """Rule (b), fixed 2026-12-25: full_kin replaces full iff the train_oof paired bootstrap CI of the AUROC gain
    is entirely above 0. full_kin_cnn is never considered. None if full_kin or full is not in the run."""
    r = vs_full[(vs_full.feature_set == KIN_SET) & (vs_full.split == "train_oof")] if len(vs_full) else vs_full
    if not len(r):
        return None
    r = r.iloc[0]
    return dict(rule="full_kin replaces full iff train_oof bootstrap 95% CI of AUROC(full_kin) - AUROC(full) > 0 "
                     "(decided 2026-12-25 before results); full_kin_cnn ablation only",
                teacher=KIN_SET if r.diff_ci_low > 0 else "full", auroc_full_kin=float(r.auroc),
                auroc_full=float(r.auroc_full), diff=float(r["diff"]), diff_ci_low=float(r.diff_ci_low),
                diff_ci_high=float(r.diff_ci_high))


def load_cnn_teacher(path, fs, df, args):
    """cnn_logit per patient from a 04c run: train = OOF p, val / test = mean of the fold models. Refuses runs that
    are incomplete, of another cohort / tensor index, without fold-model val / test predictions, or whose outer folds
    differ from the ones of this run."""
    cfg_path, pred_path = os.path.join(path, "config.json"), os.path.join(path, fs, "predictions.csv")
    for f in (cfg_path, pred_path):
        if not os.path.exists(f):
            raise SystemExit(f"{f} not found: is {path} a step-04c run folder (results/04c_teacher_cnn/<run>)?")
    with open(cfg_path) as f:
        cfg = json.load(f)
    fcfg = cfg.get("feature_sets", {}).get(fs, {})
    if cfg.get("allow_incomplete") or cfg.get("stream_problems") or not fcfg.get("oof"):
        raise SystemExit(f"{path}: not a complete out-of-fold 04c run for feature set {fs}")
    pr = pd.read_csv(pred_path)
    if "p_teacher_folds" not in pr or not fcfg.get("fold_val_test"):
        raise SystemExit(f"{path}: no fold-model val / test predictions (p_teacher_folds): rerun 04c with this "
                         "version (e.g. --feature-sets longitudinal)")
    for k, here in (("cohort", args.cohort), ("index", os.path.join(args.tensors, "tensors_index.csv"))):
        if cfg.get("md5", {}).get(k) != md5(here):
            raise SystemExit(f"{path} read another {k} file (md5 differs from {here})")
    theirs_kin = cfg.get("md5", {}).get("kinetic")
    if theirs_kin != md5(args.kinetic):
        how = "without --kinetic" if not theirs_kin else "with another kinetic_features.csv"
        raise SystemExit(f"{path} was built {how} (not --kinetic {args.kinetic}): rerun 04c with the same 04b file")
    if pr.pid.duplicated().any() or set(pr.pid) != set(df.pid) or pr.p_teacher_folds.isna().any():
        raise SystemExit(f"{pred_path}: patients differ from this run's data or p_teacher_folds has NaN")
    if (pr.set_index("pid").split.reindex(df.pid).to_numpy() != df.split.to_numpy()).any():
        raise SystemExit(f"{pred_path}: splits differ from the cohort")
    train = df[df.split == "train"].reset_index(drop=True)
    y = train.pCR.astype(int).to_numpy()
    fold = np.full(len(train), -1)
    for k, (_, b) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(train, y)):
        fold[b] = k
    theirs = pr.set_index("pid").fold.reindex(train.pid).to_numpy()
    if not np.array_equal(theirs.astype(float), fold.astype(float)):
        raise SystemExit(f"{pred_path}: the 04c outer folds differ from this run's (same --folds / --seed and train "
                         "patients needed, so that each held-out cnn_logit is out-of-fold for the same fold)")
    p = pr.set_index("pid").p_teacher_folds.reindex(df.pid).clip(P_CLIP, 1 - P_CLIP).to_numpy()
    return np.log(p / (1 - p)), md5(pred_path), md5(cfg_path)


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
    """Same protocol for every feature set; writes <out>/<name>/ and returns (comparison rows, config, predictions)."""
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    model = make_model(emb_cols, args.pca_components, seed=args.seed, feature_set=name,
                       kin_cols=getattr(args, "kin_cols", None))
    C, grid = choose_c(model, train, args.c_grid, args.folds, args.seed + 1)    # inner folds != outer folds
    edge = c_edge(C, args.c_grid)
    p_oof, fold, oof_c = oof_probabilities(model, train, args.c_grid, args.folds, args.seed)
    model.set_params(logisticregression__C=C)
    model.fit(train, train.pCR.astype(int))
    p_val = model.predict_proba(val)[:, 1]
    pred = pd.concat([train.assign(p_teacher=p_oof, fold=fold), val.assign(p_teacher=p_val),
                      test.assign(p_teacher=model.predict_proba(test)[:, 1])])
    pred["fold"] = pred.fold.astype("Int64")

    y_tr, y_val = train.pCR.astype(int).to_numpy(), val.pCR.astype(int).to_numpy()
    rows = [metrics_row("train_oof", y_tr, p_oof, args.seed), metrics_row("val", y_val, p_val, args.seed)]
    rows[1].update(threshold_metrics(y_val, p_val, youden_threshold(y_val, p_val)))
    metrics = pd.DataFrame(rows)
    metrics["p_mean"] = [float(np.mean(p_oof)), float(np.mean(p_val))]

    pred[["pid", "split", "fold", "p_teacher", "complete_visits"]].to_csv(
        os.path.join(d, "predictions.csv"), index=False)
    pred.loc[pred.split == "train", ["pid", "fold", "p_teacher"]].to_csv(
        os.path.join(d, "targets_train.csv"), index=False)
    grid.to_csv(os.path.join(d, "c_grid.csv"), index=False)
    oof_c.to_csv(os.path.join(d, "oof_folds.csv"), index=False)
    metrics.to_csv(os.path.join(d, "metrics.csv"), index=False)
    pd.DataFrame(dict(feature=model[:-1].get_feature_names_out(), coef=model[-1].coef_[0])).to_csv(
        os.path.join(d, "coefficients.csv"), index=False)
    joblib.dump(model, os.path.join(d, "teacher.joblib"))
    cfg = dict(selected_C=C, c_at_edge=edge, n_features=len(model[-1].coef_[0]), role=ROLE[name],
               oof_fold_C=oof_c.C.tolist(), oof_fold_c_at_edge=oof_c.c_at_edge.tolist())
    if name in (KIN_SET, CNN_SET) or FEATURE_SETS[name][0]:
        cfg["pca_explained_variance"] = float(
            model[0].named_transformers_["emb"][-1].explained_variance_ratio_.sum())
    cfg["p_oof_mean"] = float(metrics.p_mean[0])
    comp = metrics[["split", "n", "n_pcr", "auroc", "auroc_ci_low", "auroc_ci_high", "brier", "p_sd", "p_mean"]].copy()
    comp.insert(0, "feature_set", name)
    comp.insert(1, "role", ROLE[name])
    comp["C"], comp["c_at_edge"], comp["n_features"] = C, edge, cfg["n_features"]
    comp["oof_folds_at_edge"] = int((oof_c.c_at_edge != "").sum())
    return comp, cfg, pred[["pid", "split", "pCR", "p_teacher"]]


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="cohort.csv of step 01")
    ap.add_argument("--embeddings", default=EMBEDDINGS, help="embeddings_T0.csv of step 03 (default %(default)s)")
    ap.add_argument("--tensors", required=True, help="folder with tensors_index.csv and idc_manifest.csv (00c)")
    ap.add_argument("--kinetic", help="kinetic_features.csv of step 04b: adds the feature set full_kin")
    ap.add_argument("--cnn-teacher", help="step-04c run folder (results/04c_teacher_cnn/<run>, saved with "
                    "p_teacher_folds): adds full_kin_cnn (needs --kinetic)")
    ap.add_argument("--cnn-feature-set", default="longitudinal", help="04c feature set (default %(default)s)")
    ap.add_argument("--feature-set", choices=[*FEATURE_SETS, KIN_SET, CNN_SET, "all"], default="all",
                    help="one feature set, or all with the same protocol (default: the four base sets, + full_kin "
                         "with --kinetic, + full_kin_cnn with --cnn-teacher)")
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
    if args.feature_set in (KIN_SET, CNN_SET) and not args.kinetic:
        raise SystemExit(f"--feature-set {args.feature_set} needs --kinetic")
    if (args.feature_set == CNN_SET or args.cnn_teacher) and not (args.cnn_teacher and args.kinetic):
        raise SystemExit(f"{CNN_SET} needs --cnn-teacher and --kinetic")
    if args.feature_set == "all":
        sets = list(FEATURE_SETS) + ([KIN_SET] if args.kinetic else []) + ([CNN_SET] if args.cnn_teacher else [])
    else:
        sets = [args.feature_set]

    df, emb_cols, (problems, n_manifest) = load_data(args)
    if args.kinetic:
        kin = pd.read_csv(args.kinetic)
        flags = [c for c in kin if c.startswith(KIN_FLAGS)]
        num = [c for c in kin if c != "pid" and c not in flags and not c.startswith("missing_")]
        mism = df.merge(kin[["pid"] + [f"missing_{v}" for v in LATER]], on="pid", suffixes=("", "_kin"))
        if len(mism) != len(df) or any((mism[f"missing_{v}"] != mism[f"missing_{v}_kin"]).any() for v in LATER):
            raise SystemExit(f"{args.kinetic}: patients or absent visits differ from this run's data")
        df = df.merge(kin[["pid"] + num + flags], on="pid", validate="1:1")
        args.kin_cols = (num, flags)
    cnn_md5 = {}
    if args.cnn_teacher:
        df[CNN_COL], cnn_md5["cnn_predictions"], cnn_md5["cnn_config"] = load_cnn_teacher(
            args.cnn_teacher, args.cnn_feature_set, df, args)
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

    comps, per_set, preds = [], {}, {}
    for name in sets:
        comp, per_set[name], preds[name] = fit_feature_set(name, train, val, test, emb_cols, args, out)
        comps.append(comp)
    comparison = pd.concat(comps, ignore_index=True)
    comparison.to_csv(os.path.join(out, "comparison.csv"), index=False)
    vs_full = compare_with_full(preds, args.seed)
    if len(vs_full):
        vs_full.to_csv(os.path.join(out, "vs_full.csv"), index=False)
    rule = teacher_rule(vs_full)

    df[["pid", "split"] + FTV + MISSING].to_csv(os.path.join(out, "features.csv"), index=False)
    fix = df[df.pid.isin(SPACING_FIX)]
    pd.DataFrame(dict(pid=fix.pid, split=fix.split, tum_vol_ml=fix.tum_vol / 1000,
                      factor=[SPACING_FIX[p][1] for p in fix.pid], FTV_T0=fix.FTV_T0)).to_csv(
        os.path.join(out, "ftv_t0_corrections.csv"), index=False)
    cfg = dict(vars(args), feature_sets=per_set, n=dict(train=len(train), val=len(val), test=len(test)),
               manifest_visits=n_manifest, stream_problems=problems, teacher_rule=rule,
               sklearn=sklearn.__version__, md5={**{k: md5(p) for k, p in dict(
                   cohort=args.cohort, embeddings=args.embeddings, **({"kinetic": args.kinetic} if args.kinetic else {}),
                   index=os.path.join(args.tensors, "tensors_index.csv")).items()}, **cnn_md5})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\ncomparison (C by inner {args.folds}-fold CV log-loss on train, grid "
          f"{min(args.c_grid):g}..{max(args.c_grid):g}; val is held out, not used for any choice):")
    print(comparison.round(3).to_string(index=False))
    for name, c in per_set.items():
        if c["c_at_edge"]:
            print(f"WARNING: {name}: selected C={c['selected_C']:g} is at the {c['c_at_edge']} edge of the grid")
        n_edge = sum(e != "" for e in c["oof_fold_c_at_edge"])
        if n_edge:
            print(f"WARNING: {name}: {n_edge}/{len(c['oof_fold_C'])} outer folds chose a C at an edge of the grid "
                  f"(fold C: {', '.join(f'{x:g}' for x in c['oof_fold_C'])})")
    if len(vs_full):
        print("\nvs full (paired, same patients; descriptive, unadjusted):")
        print(vs_full.round(3).to_string(index=False))
    if rule:
        print(f"\nTEACHER RULE (b, fixed 2026-12-25): train_oof AUROC full_kin {rule['auroc_full_kin']:.3f} vs full "
              f"{rule['auroc_full']:.3f}, difference {rule['diff']:+.3f} [95 % CI {rule['diff_ci_low']:+.3f}, "
              f"{rule['diff_ci_high']:+.3f}] -> step-05 teacher = {rule['teacher']} "
              f"({'CI above 0' if rule['teacher'] == KIN_SET else 'CI not above 0: full stays'}); "
              f"full_kin_cnn: ablation only. Step 05: --teacher-feature-set {rule['teacher']} (TEACHER_FS)")
    for name, c in per_set.items():
        if abs(c["p_oof_mean"] - 0.5) > 0.1:
            print(f"WARNING: {name}: mean train OOF p = {c['p_oof_mean']:.3f}, far from the balanced 0.5 assumed by "
                  "the step-05 prior shift")
    low = comparison[(comparison.split == "train_oof") & (comparison.p_sd < MIN_SD)]
    for name, sd in zip(low.feature_set, low.p_sd):
        print(f"WARNING: {name}: SD of the train p_teacher = {sd:.3f}: almost constant, distilling it only pulls "
              "the student to 0.5 (C too small?)")
    print(f"-> {out}  (step 05 reads {os.path.join(out, '<feature_set>', 'targets_train.csv')}, "
          "--teacher-feature-set; default full)")
    return comparison


if __name__ == "__main__":
    main()
