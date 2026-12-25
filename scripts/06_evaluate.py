# %% [markdown]
# # Step 6 — Final evaluation on test (run ONCE, with every model already chosen)
#
# Nothing is fitted or chosen on test. The models come from earlier steps:
#   step 04 run (nested_cv): clinical LR, clinical + T0 CBMS embedding (PCA 10), full teacher; C by inner CV on train
#   step 05 main run:        MULTIMODAL student (--student-inputs image_clinical, 2026-12-24: ResNet18 on the 128-px
#                            T0 tumour ROI + the 6 clinical variables before the head, 05c recipe), seed ensemble at
#                            the lambda selected on val, and at lambda = 0 (intermediate fusion without teacher)
#   step 05 control run:     multimodal student distilled from the clinical_emb teacher (no T1-T3), lambda on val
#   step 05 image run:       image-only ResNet18 student (--student-inputs image; e.g. r18_main), full teacher,
#                            lambda selected on val -> ablation d0 (late fusion with the clinical LR, as before)
#   CBMS CNN:                published weights (weights.pt), probabilities computed here on the whole 256-px T0
#                            tensors (the CBMS input), unchanged
#
# Models (test rows of main_table.csv):
#   a  clinical               clinical LR (step 04 "clinical")
#   b  clinical_emb           clinical + CBMS embedding, PCA 10 (step 04 "clinical_emb")
#   c  clinical+cnn_cbms      fusion of the clinical LR and the CBMS CNN
#   d  student                multimodal student at the selected lambda                 (proposed model)
#   e  student_l0             multimodal student at lambda = 0                          (ablation: no teacher)
#   f  student_ctrl           multimodal control student (clinical_emb teacher)          (control: no T1-T3)
#   d0 clinical+student_img   fusion of the clinical LR and the image-only student at its selected lambda
#                             (ablation: clinical variables late-fused instead of inside the network)
#   g  teacher_full           step-04 full teacher: uses T1-T3 at test time -> upper bound, not deployable
#   gs teacher_<main_fs>      only if the students' teacher is not (--teacher, full), e.g. full_kin of the step-04
#                             run kin_v2 (teacher rule b): that teacher, uses T1-T3 -> upper bound
#   g2 teacher_v2             only with --teacher-v2: 04c longitudinal CNN (not a teacher of the students, decided
#                             2026-12-25), final models, uses T1-T3 -> model during treatment / upper bound
#   h  late_fusion_cbms       CBMS late fusion re-evaluated: a * p_clin + (1 - a) * p_cnn_cbms, a in 0..1 (101
#                             values) by val AUROC (first maximum, as CBMS A2), p_clin = the clinical LR above.
#                             p_clin is at the balanced 50 % prior and p_cnn at the train prior, so this alpha is
#                             not comparable to the published CBMS alpha (it is a re-evaluation of the method)
# Late fusion (c, d0), main analysis, decided 2026-12-24 BEFORE any test result: parameter-free,
#   logit(p) = (logit(p_clin) + logit(p_cnn)) / 2 ; nothing fitted on val or test. d-f need no fusion (the clinical
#   variables are inside the student).
# Sensitivity (c_val, d0_val, fit="fitted on val"): second-level LR without penalty on [logit p_clin, logit p_cnn]
#   fitted on the 99 val patients (as the CBMS alpha). Its val metrics are in-sample.
# Supplementary (image only): cnn_cbms, student_img.
# Threshold: Youden on val for every model, applied unchanged to test (and to every subtype).
# Comparisons (comparisons.csv): paired DeLong + paired bootstrap CI of the AUROC difference for d vs c, e, f, d0
#   and e vs d0 (intermediate vs late fusion), d and e vs a (does the image branch add to the clinical LR? the
#   multimodal students start from a clinical LR fitted on train); p-values not adjusted for multiplicity.
# Subtypes (subtypes.csv): HRposHER2neg, HER2pos, TripleNeg from the cohort column `subtype` (step 01); descriptive,
#   small n; AUROC is NaN when a subtype has a single class.
# Calibration: calibration.csv (quantile bins) and, per model, the logistic recalibration slope and intercept
#   (logit(P(y=1)) = intercept + slope * logit(p)), mean predicted vs observed rate. The clinical LR and the
#   teachers were fitted with class_weight="balanced" (50 % prior), so their Brier / calibration reflect that
#   prior; AUROC and the val-chosen threshold do not depend on it.
#
# Guards: the step-04 run must be nested-CV; the main student must use the --main-fs teacher (default full) and the
# control the --control-fs teacher (default clinical_emb) of the SAME teacher run (--student-teacher, default
# --teacher; both multimodal; the image run image-only, same teacher and feature set as the main student, same
# recipe / ROI / lambdas / seeds / tensors / masks). Teacher rule (b) (2026-12-25): --main-fs must be the feature set
# the step-04 run selected (config teacher_rule: full, or full_kin if its train_oof CI vs full is above 0), and
# full_kin_cnn is refused as main teacher. whose targets must be unchanged since (md5), with the same cohort
# and tensors index (md5) and otherwise identical step-05 settings; every val/test patient must have every
# prediction and an ok T0 row. Test is
# evaluated once: an existing run folder is refused, and a second run under 06_evaluate needs
# --additional-run-reason (written to config.json).
#
# Usage:
#     python scripts/06_evaluate.py --cohort results/cohort/default/cohort.csv \
#         --teacher results/04_train_teacher/nested_cv --student results/05_train_student/main \
#         --control results/05_train_student/mm_ctrl --student-image results/05_train_student/r18_main \
#         --tensors $DATA_ROOT/tensors \
#         --weights $DATA_ROOT/weights/weights.pt --run-name final
# On rdlab: slurm/06_evaluate.sbatch.
# Outputs (results/06_evaluate/<run_name>/):
#     main_table.csv     per model: fit, val AUROC, test AUROC [95 % bootstrap CI], Brier, calibration, threshold
#                        (val Youden) and test recall / specificity / precision / F1
#     comparisons.csv    d vs c, e, f, d0; e vs d0: AUROCs, difference, bootstrap CI, DeLong p
#     subtypes.csv       per model x subtype (test)
#     calibration.csv    per model: quantile bins (test)
#     predictions.csv    pid, split, subtype, pCR, one column per model
#     cnn_check.csv      only with --cbms-emb-csv: our CBMS CNN probabilities vs the published head applied to the
#                        CBMS mri_embeddings_{val,test}.csv (same CNN). NOT df_img_*.csv: those come from the SSL
#                        model (ssl_results.py), not from A1
#     config.json

# %%
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.data.transformations import val_tf  # noqa: E402
from ispy2pcr.eval.metrics import (bootstrap_ci, bootstrap_diff_ci, calibration_table, delong_test,  # noqa: E402
                                   threshold_metrics, youden_threshold)

_spec = importlib.util.spec_from_file_location("step03", os.path.join(ROOT, "scripts", "03_extract_embeddings.py"))
step03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step03)

P_CLIP = 1e-6
SUBTYPES = ["HRposHER2neg", "HER2pos", "TripleNeg"]
MODELS = [  # id, name, fit, description
    ("a", "clinical", "train (C by inner CV)", "clinical LR"),
    ("b", "clinical_emb", "train (C by inner CV)", "clinical + CBMS embedding (PCA 10)"),
    ("c", "clinical+cnn_cbms", "parameter-free", "mean logit: clinical LR, CBMS CNN"),
    ("d", "student", "train (fixed schedule)", "multimodal student (T0 ROI + clinical), selected lambda"),
    ("e", "student_l0", "train (fixed schedule)", "multimodal student, lambda = 0 (intermediate fusion, no teacher)"),
    ("f", "student_ctrl", "train (fixed schedule)", "multimodal control student (clinical_emb teacher, no T1-T3)"),
    ("d0", "clinical+student_img", "parameter-free",
     "mean logit: clinical LR, image-only student at its selected lambda (ablation)"),
    ("g", "teacher_full", "train (C by inner CV)", "full teacher: uses T1-T3 at test (upper bound)"),
    ("h", "late_fusion_cbms", "alpha on val", "CBMS late fusion a*p_clin + (1-a)*p_cnn, alpha by val AUROC"),
    ("c_val", "clinical+cnn_cbms [val-fit]", "fitted on val", "2nd-level LR on val: clinical LR, CBMS CNN"),
    ("d0_val", "clinical+student_img [val-fit]", "fitted on val", "2nd-level LR on val: clinical LR, image student"),
    ("cnn_cbms", "cnn_cbms", "image only", "CBMS CNN alone (supplementary)"),
    ("student_img", "student_img", "image only", "image-only student alone, selected lambda (supplementary)"),
]
COMPARISONS = [("d", "c"), ("d", "e"), ("d", "f"), ("d", "d0"), ("e", "d0"), ("d", "a"), ("e", "a")]
G2 = ("g2", "teacher_v2", "train (fixed schedule)", "longitudinal CNN teacher (04c, not a teacher of the students): "
      "uses T1-T3 at test (model during treatment / upper bound)")
UPPER_BOUND = ("g", "gs", "g2")        # rows that use T1-T3 at test time
NEVER_MAIN = ("full_kin_cnn",)         # teacher rule (b), 2026-12-25: ablation only, never the students' main teacher


def gs_row(main_fs):
    """Row gs: the students' main teacher when it is not the step-04 full teacher of row g."""
    return ("gs", f"teacher_{main_fs}", "train (OOF teacher run)",
            f"the students' main teacher ({main_fs}): uses T1-T3 at test (upper bound)")


# %%
def logit(p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def unpenalised_lr():
    """LogisticRegression without penalty: alpha=0 in scikit-learn >= 1.10, penalty=None before."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=0.0, max_iter=1000)
    return LogisticRegression(penalty=None, max_iter=1000)


def mean_logit(p1, p2):
    """Parameter-free fusion: average of the two logits."""
    return sigmoid((logit(p1) + logit(p2)) / 2)


def fit_on_val(y_val, clin_val, cnn_val):
    """Sensitivity: unpenalised LR on [logit p_clin, logit p_cnn] fitted on val. Returns a predict function."""
    lr = unpenalised_lr().fit(np.c_[logit(clin_val), logit(cnn_val)], y_val)
    return lambda c, n: lr.predict_proba(np.c_[logit(c), logit(n)])[:, 1]


def best_alpha(y, p_clin, p_img, grid=np.linspace(0, 1, 101)):
    """CBMS A2 find_best_alpha: first alpha with the highest val AUROC of a*p_clin + (1-a)*p_img."""
    best_a, best_auc = 0.0, -1.0
    for a in grid:
        auc = roc_auc_score(y, a * p_clin + (1 - a) * p_img)
        if auc > best_auc:
            best_a, best_auc = float(a), auc
    return best_a, best_auc


def calibration_fit(y, p):
    """Logistic recalibration logit(P(y=1)) = intercept + slope * logit(p) (slope 1 / intercept 0 = calibrated)."""
    lr = unpenalised_lr().fit(logit(p)[:, None], y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def read_json(path):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    with open(path) as f:
        return json.load(f)


# %%
def load_teacher(run):
    cfg = read_json(os.path.join(run, "config.json"))
    out = {}
    for fs in ("clinical", "clinical_emb", "full"):
        if "oof_fold_C" not in cfg.get("feature_sets", {}).get(fs, {}):
            raise SystemExit(f"{run}: feature set {fs} missing or not nested-CV (rerun step 04)")
        p = pd.read_csv(os.path.join(run, fs, "predictions.csv"))
        out[fs] = p[p.split.isin(["val", "test"])].set_index("pid").p_teacher
    return out, cfg


def check_teacher_rule(run, main_fs):
    """Teacher rule (b), decided 2026-12-25 before any result: full_kin_cnn is never the main teacher; if the
    step-04 run stored teacher_rule, the students' main feature set must be the one it selected (full | full_kin)."""
    if main_fs in NEVER_MAIN:
        raise SystemExit(f"--main-fs {main_fs}: ablation only, never the students' main teacher (rule b, 2026-12-25)")
    rule = read_json(os.path.join(run, "config.json")).get("teacher_rule")
    if rule and main_fs != rule["teacher"]:
        raise SystemExit(f"{run}: teacher rule (b) selected '{rule['teacher']}' (train_oof CI of full_kin - full "
                         f"[{rule['diff_ci_low']:+.3f}, {rule['diff_ci_high']:+.3f}]), not --main-fs {main_fs}")


def read_teacher_preds(run, feature_set, cohort_md5):
    """Val / test p_teacher of a teacher run (step 04 or 04c) trained on this cohort (md5)."""
    cfg = read_json(os.path.join(run, "config.json"))
    if cfg.get("md5", {}).get("cohort") != cohort_md5:
        raise SystemExit(f"--cohort is not the cohort {run} was trained with (md5)")
    p = pd.read_csv(os.path.join(run, feature_set, "predictions.csv"))
    return p[p.split.isin(["val", "test"])].set_index("pid").p_teacher


SAME_SETTINGS = ["init", "seeds", "lambdas", "temperature", "teacher_prior", "lr", "batch_size", "max_epochs",
                 "patience", "lr_patience", "min_delta", "t0_source", "stop_metric", "min_epochs", "arch", "recipe",
                 "roi_size", "reg_epochs", "base_epochs", "resnet_weights", "masks", "recipe_params", "student_inputs",
                 "clinical_columns", "clin_init", "clin_lr", "clin_init_coef", "clin_init_intercept"]
SAME_MD5 = ["index", "masks_index", "recipes_script"]
# image-only run (d0) vs main: may differ only in the inputs (same seeds: img10, 2026-12-24); the recipes script md5
# / masks path only warn
IMG_FREE = ["student_inputs", "clinical_columns", "masks", "clin_init", "clin_lr", "clin_init_coef",
            "clin_init_intercept"]


def inputs_of(cfg):
    """Student inputs of a step-05 run (runs before 2026-12-24 were image only)."""
    return cfg.get("student_inputs", "image")


def load_student(run, teacher_run, feature_set, cohort_md5, inputs="image_clinical"):
    """Seed-ensemble probabilities (val, test) at the selected lambda and at lambda = 0. The student must have been
    distilled from THIS teacher run's current targets (md5), trained on this cohort (md5), with these inputs."""
    cfg = read_json(os.path.join(run, "config.json"))
    if "selected_lambda" not in cfg:
        raise SystemExit(f"{run} has no selected_lambda: step 05 did not finish")
    if inputs_of(cfg) != inputs:
        raise SystemExit(f"{run} is a '{inputs_of(cfg)}' student, expected '{inputs}'")
    if cfg.get("teacher_feature_set") != feature_set:
        raise SystemExit(f"{run} was distilled from '{cfg.get('teacher_feature_set')}', expected '{feature_set}'")
    if os.path.realpath(cfg["teacher"]) != os.path.realpath(teacher_run):
        raise SystemExit(f"{run} used the teacher run {cfg['teacher']}, not {teacher_run}")
    targets = os.path.join(teacher_run, feature_set, "targets_train.csv")
    if md5(targets) != cfg.get("md5", {}).get("teacher_targets"):
        raise SystemExit(f"{targets} changed after {run} was trained (md5): step 04 was rerun? rerun step 05")
    if cohort_md5 != cfg["md5"].get("cohort"):
        raise SystemExit(f"--cohort is not the cohort {run} was trained with (md5)")
    e = pd.read_csv(os.path.join(run, "predictions_ensemble.csv"))
    lam = float(cfg["selected_lambda"])
    get = {}
    for name, value in (("selected", lam), ("l0", 0.0)):
        g = e[np.isclose(e.lam, value)]
        if g.empty:
            raise SystemExit(f"{run}: no predictions for lambda = {value:g}")
        get[name] = g.set_index("pid").p_student
    return get, cfg


def cbms_cnn_probs(weights, tensors, pids, device):
    """Probabilities of the published CBMS CNN on the T0 tensors (val_tf, as CBMS evaluated val/test)."""
    model = step03.load_cbms_cnn(weights, device)
    out = []
    with torch.no_grad():
        for pid in pids:
            x = np.load(os.path.join(tensors, f"{pid}_T0.npy")).astype(np.float32)
            out.append(float(torch.sigmoid(model(val_tf(torch.from_numpy(x))[None].to(device))).item()))
    return pd.Series(out, index=pids)


def check_cbms(ours, csvs, weights):
    """Reference = sigmoid(head(embedding)) of the published CNN on the CBMS mri_embeddings_{val,test}.csv (computed
    by CBMS B1 with this CNN and val_tf). Expected max |diff| ~1e-4 (CBMS ran with GPU TF32)."""
    model = step03.load_cbms_cnn(weights, torch.device("cpu"))
    cols = [f"img_{i}" for i in range(256)]
    rows = []
    for path in csvs:
        e = pd.read_csv(path)
        with torch.no_grad():
            p = torch.sigmoid(model.head[1:](torch.tensor(e[cols].to_numpy(np.float32)))).view(-1).numpy()
        ref = pd.Series(p.astype(float), index=e.pid)
        common = ref.index.intersection(ours.index)
        d = (ours[common] - ref[common]).abs()
        rows.append(dict(reference=os.path.basename(path), n=len(common), max_abs_diff=float(d.max()),
                         r=float(np.corrcoef(ours[common], ref[common])[0, 1]) if len(common) > 1 else np.nan))
    return pd.DataFrame(rows)


# %%
LATE_FUSIONS = (("c", "cnn_cbms"), ("d0", "student_img"))       # (row, image model) late-fused with p_clin


def build_predictions(coh, teacher, student, control, image, cnn, y_val):
    """Every model's probabilities for val and test patients (DataFrame indexed by pid)."""
    pids = coh.pid.tolist()
    P = pd.DataFrame(index=pids)
    for name, s in (("clinical", teacher["clinical"]), ("clinical_emb", teacher["clinical_emb"]),
                    ("teacher_full", teacher["full"]), ("cnn_cbms", cnn), ("student", student["selected"]),
                    ("student_l0", student["l0"]), ("student_ctrl", control["selected"]),
                    ("student_img", image["selected"])):
        missing = set(pids) - set(s.index)
        if missing:
            raise SystemExit(f"{name}: no prediction for {len(missing)} val/test patients, e.g. {sorted(missing)[:3]}")
        P[name] = s.reindex(pids).to_numpy(float)
    val = (coh.split == "val").to_numpy()
    fits = {}
    for mid, img in LATE_FUSIONS:
        name = dict((m[0], m[1]) for m in MODELS)[mid]
        P[name] = mean_logit(P.clinical, P[img])
        f = fit_on_val(y_val, P.clinical[val], P[img][val])
        P[name + " [val-fit]"] = f(P.clinical, P[img])
    a, auc = best_alpha(y_val, P.clinical[val].to_numpy(), P.cnn_cbms[val].to_numpy())
    P["late_fusion_cbms"] = a * P.clinical + (1 - a) * P.cnn_cbms
    fits["late_fusion_alpha"], fits["late_fusion_val_auroc"] = a, auc
    return P, fits


def evaluate(P, coh, args, models=None):
    """Metrics on the `test` rows with thresholds from the `val` rows (step 07 passes I-SPY1 as `test`)."""
    models = MODELS if models is None else models
    val, test = (coh.split == "val").to_numpy(), (coh.split == "test").to_numpy()
    y = coh.pCR.astype(int).to_numpy()
    rows, cal, sub = [], [], []
    for mid, name, fit, desc in models:
        p = P[name].to_numpy()
        thr = youden_threshold(y[val], p[val])
        yt, pt = y[test], p[test]
        lo, hi = bootstrap_ci(yt, pt, n_boot=args.n_boot, seed=args.seed)
        ci, cs = calibration_fit(yt, pt)
        rows.append(dict(id=mid, model=name, fit=fit, description=desc, uses_T1_T3=mid in UPPER_BOUND,
                         val_auroc=roc_auc_score(y[val], p[val]), n_test=len(yt), n_pcr_test=int(yt.sum()),
                         auroc=roc_auc_score(yt, pt), auroc_ci_low=lo, auroc_ci_high=hi,
                         brier=brier_score_loss(yt, pt), calib_intercept=ci, calib_slope=cs,
                         mean_predicted=float(pt.mean()), observed_rate=float(yt.mean()),
                         **threshold_metrics(yt, pt, thr)))
        c = calibration_table(yt, pt, n_bins=args.calibration_bins)
        cal.append(c.assign(id=mid, model=name, bin=range(len(c))))
        for s in SUBTYPES:
            m = test & (coh.subtype == s).to_numpy()
            ys, ps = y[m], p[m]
            both = 0 < ys.sum() < len(ys)
            lo_s, hi_s = bootstrap_ci(ys, ps, n_boot=args.n_boot, seed=args.seed) if both else (np.nan, np.nan)
            sub.append(dict(id=mid, model=name, subtype=s, n=int(m.sum()), n_pcr=int(ys.sum()),
                            auroc=roc_auc_score(ys, ps) if both else np.nan, auroc_ci_low=lo_s, auroc_ci_high=hi_s,
                            brier=brier_score_loss(ys, ps) if len(ys) else np.nan,
                            **(threshold_metrics(ys, ps, thr) if len(ys) else {})))
    names = {m[0]: m[1] for m in models}
    comp = []
    for a, b in [c for c in COMPARISONS if c[0] in names and c[1] in names]:
        pa, pb = P[names[a]].to_numpy()[test], P[names[b]].to_numpy()[test]
        auc_a, auc_b, pval = delong_test(y[test], pa, pb)
        lo, hi = bootstrap_diff_ci(y[test], pa, pb, n_boot=args.n_boot, seed=args.seed)
        comp.append(dict(model_a=names[a], model_b=names[b], id_a=a, id_b=b, auroc_a=auc_a, auroc_b=auc_b,
                         diff=auc_a - auc_b, diff_ci_low=lo, diff_ci_high=hi, delong_p=pval))
    cal = pd.concat(cal, ignore_index=True)[["id", "model", "bin", "mean_predicted", "observed_rate"]]
    return pd.DataFrame(rows), pd.DataFrame(comp), pd.DataFrame(sub), cal


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="cohort.csv of step 01")
    ap.add_argument("--teacher", required=True, help="step-04 run folder (nested_cv)")
    ap.add_argument("--student", required=True, help="step-05 multimodal run distilled from the full teacher")
    ap.add_argument("--control", required=True, help="step-05 multimodal run distilled from clinical_emb (mm_ctrl)")
    ap.add_argument("--student-image", required=True,
                    help="step-05 image-only run distilled from the full teacher (r18_main): ablation d0")
    ap.add_argument("--tensors", required=True, help="folder with <pid>_T0.npy (02c)")
    ap.add_argument("--weights", required=True, help="CBMS CNN state_dict (weights.pt)")
    ap.add_argument("--cbms-emb-csv", nargs="*", default=[],
                    help="optional CBMS mri_embeddings_{val,test}.csv: check our CBMS CNN probabilities against the "
                         "published head applied to them (never df_img_*.csv: SSL model)")
    ap.add_argument("--expected-cbms-val-auroc", type=float, default=None,
                    help="stop (before any test metric) if the CBMS CNN val AUROC differs by > 0.002 (rdlab: 0.5592)")
    ap.add_argument("--l0-tol", type=float, default=1e-4, help="warning tolerance, main vs control at lambda = 0")
    ap.add_argument("--student-teacher", help="teacher run of the three students if not --teacher (e.g. the step-04 "
                    "run kin_v2); rows a, b, g and p_clin always come from --teacher")
    ap.add_argument("--main-fs", default="full", help="teacher feature set of --student and --student-image: full or "
                    "full_kin, as the step-04 teacher rule (b) selected (checked); never full_kin_cnn")
    ap.add_argument("--control-fs", default="clinical_emb", help="teacher feature set of --control (default %(default)s)")
    ap.add_argument("--teacher-v2", help="optional 04c run: adds row g2 (longitudinal CNN, uses T1-T3; not a teacher)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--calibration-bins", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--additional-run-reason", default="",
                    help="required if another step-06 run already exists (test is evaluated once)")
    ap.add_argument("--run-name", default="final")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = ap.parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = os.path.join(args.results, "06_evaluate")
    out = os.path.join(base, args.run_name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: test is evaluated once")
    others = sorted(os.listdir(base)) if os.path.isdir(base) else []
    if others and not args.additional_run_reason:
        raise SystemExit(f"step 06 already ran ({', '.join(others)}): test is evaluated once. If a new run is "
                         "unavoidable (e.g. a bug), give --additional-run-reason; it is recorded in config.json")

    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["val", "test"])].reset_index(drop=True)
    if coh.pid.duplicated().any() or coh.pCR.isna().any():
        raise SystemExit("duplicated pids or missing pCR among val/test patients")
    y_val = coh.pCR[coh.split == "val"].astype(int).to_numpy()

    teacher, tcfg = load_teacher(args.teacher)
    cohort_md5 = md5(args.cohort)
    st_teacher = args.student_teacher or args.teacher
    check_teacher_rule(st_teacher, args.main_fs)
    student, scfg = load_student(args.student, st_teacher, args.main_fs, cohort_md5)
    control, ccfg = load_student(args.control, st_teacher, args.control_fs, cohort_md5)
    # d0 is the image-only twin of d: same teacher run and feature set, only the inputs differ
    image, icfg = load_student(args.student_image, st_teacher, args.main_fs, cohort_md5, inputs="image")
    models = list(MODELS)
    extra_rows = {}
    if os.path.realpath(st_teacher) != os.path.realpath(args.teacher) or args.main_fs != "full":
        extra_rows["gs"] = read_teacher_preds(st_teacher, args.main_fs, cohort_md5)
        models.insert([m[0] for m in models].index("g") + 1, gs_row(args.main_fs))
    if args.teacher_v2:
        extra_rows["g2"] = read_teacher_preds(args.teacher_v2, "longitudinal", cohort_md5)
        models.insert([m[0] for m in models].index("h"), G2)
    diff = [k for k in SAME_SETTINGS if scfg.get(k) != ccfg.get(k)]
    diff += [f"md5 {k}" for k in SAME_MD5 if scfg["md5"].get(k) != ccfg["md5"].get(k)]
    if diff:
        raise SystemExit(f"main and control students differ in more than the teacher: {diff}")
    diff = [k for k in SAME_SETTINGS if k not in IMG_FREE and scfg.get(k) != icfg.get(k)]
    diff += [f"md5 {k}" for k in ("index", "masks_index") if scfg["md5"].get(k) != icfg["md5"].get(k)]
    if diff:
        raise SystemExit(f"image-only and multimodal students differ in more than the inputs: {diff}")
    for k in ("masks",):
        if scfg.get(k) != icfg.get(k):
            print(f"note: image-only run {k} = {icfg.get(k)} vs multimodal {scfg.get(k)}")
    if scfg["md5"].get("recipes_script") != icfg["md5"].get("recipes_script"):
        print("WARNING: the 05c recipes script changed between the image-only and the multimodal runs (md5)")
    t_md5 = tcfg.get("md5", {})
    if t_md5.get("cohort") != cohort_md5:
        raise SystemExit(f"--cohort is not the cohort the step-04 run {args.teacher} was fitted with (md5)")
    if t_md5.get("index") and t_md5["index"] != scfg["md5"].get("index"):
        print("WARNING: tensors_index.csv changed between step 04 and step 05 (md5; e.g. 00c retries): rows a, b, g "
              "and p_clin use the step-04 index, the students the step-05 one")
    l0 = (student["l0"] - control["l0"].reindex(student["l0"].index)).abs().max()
    print(f"lambda = 0 ensembles of main vs control (teacher unused, should match): max |diff| {l0:.2e}")
    if not l0 <= args.l0_tol:
        print(f"WARNING: main and control differ at lambda = 0 by more than {args.l0_tol:g}: not only the teacher "
              "differs between the runs (or GPU non-determinism)")
    index_path = os.path.join(args.tensors, "tensors_index.csv")
    if md5(index_path) != scfg["md5"].get("index"):
        raise SystemExit(f"{index_path} is not the index the students were trained with (md5)")
    index = pd.read_csv(index_path)
    ok = index[(index.visit == "T0") & (index.status == "ok")]
    if scfg.get("t0_source"):
        ok = ok[ok.source == scfg["t0_source"]]
    missing = sorted(set(coh.pid) - set(ok.pid))
    if missing:
        raise SystemExit(f"{len(missing)} val/test patients without an ok T0 row in the index, e.g. {missing[:3]}")
    if float(scfg["selected_lambda"]) == 0:
        print("WARNING: the selected lambda is 0: (d) equals (e), their comparison is empty (DeLong p = 1)")
    if float(ccfg["selected_lambda"]) == 0:
        print("WARNING: the control's selected lambda is 0: (f) equals (e)")
    cnn = cbms_cnn_probs(args.weights, args.tensors, coh.pid.tolist(), step03.resolve_device(args.device))
    # (c) must be the published CNN: checked on val (and on the CBMS CSVs) BEFORE any test metric
    cnn_val_auroc = roc_auc_score(y_val, cnn[coh.pid[coh.split == "val"]].to_numpy())
    print(f"CBMS CNN val AUROC on these tensors: {cnn_val_auroc:.4f} (published 0.5592)")
    if args.expected_cbms_val_auroc is not None and abs(cnn_val_auroc - args.expected_cbms_val_auroc) > 0.002:
        raise SystemExit(f"CBMS CNN val AUROC {cnn_val_auroc:.4f} != expected {args.expected_cbms_val_auroc}: (c) "
                         "would not be the published CNN; nothing written")
    chk = None
    if args.cbms_emb_csv:
        chk = check_cbms(cnn, args.cbms_emb_csv, args.weights)
        print("CBMS CNN probabilities vs CBMS CSVs:\n" + chk.to_string(index=False))
        if (chk.max_abs_diff > 1e-3).any() or chk.n.eq(0).any():
            raise SystemExit("our CBMS CNN probabilities do not match the CBMS CSVs: nothing written")
    P, fits = build_predictions(coh, teacher, student, control, image, cnn, y_val)
    names = {m[0]: m[1] for m in models}
    for mid, s_ in extra_rows.items():
        miss = set(coh.pid) - set(s_.index)
        if miss:
            raise SystemExit(f"{names[mid]}: no prediction for {len(miss)} val/test patients, e.g. {sorted(miss)[:3]}")
        P[names[mid]] = s_.reindex(coh.pid).to_numpy(float)
    main_t, comp, sub, cal = evaluate(P, coh, args, models=models)

    cfg = dict(vars(args), **fits, previous_runs=others, n=dict(val=int((coh.split == "val").sum()),
               test=int((coh.split == "test").sum())), cbms_cnn_val_auroc=cnn_val_auroc,
               lambda0_main_vs_control_max_abs_diff=float(l0),
               student_selected_lambda=scfg["selected_lambda"], control_selected_lambda=ccfg["selected_lambda"],
               image_selected_lambda=icfg["selected_lambda"], student_inputs=inputs_of(scfg),
               seeds=dict(student=scfg.get("seeds"), control=ccfg.get("seeds"), image=icfg.get("seeds")),
               student_arch=scfg.get("arch", "cbmscnn"), student_recipe=scfg.get("recipe"),
               student_roi_size=scfg.get("roi_size"), student_teacher=st_teacher, main_fs=args.main_fs,
               control_fs=args.control_fs, rows_added=list(extra_rows),
               teacher_C={fs: tcfg["feature_sets"][fs]["selected_C"] for fs in ("clinical", "clinical_emb", "full")},
               torch=torch.__version__, md5=dict(
                   cohort=cohort_md5, weights=md5(args.weights), index=md5(index_path),
                   **{f"teacher_{fs}": md5(os.path.join(args.teacher, fs, "predictions.csv"))
                      for fs in ("clinical", "clinical_emb", "full")},
                   **({"teacher_v2": md5(os.path.join(args.teacher_v2, "longitudinal", "predictions.csv"))}
                      if args.teacher_v2 else {}),
                   **({"teacher_main": md5(os.path.join(st_teacher, args.main_fs, "predictions.csv"))}
                      if "gs" in extra_rows else {}),
                   student=md5(os.path.join(args.student, "predictions_ensemble.csv")),
                   control=md5(os.path.join(args.control, "predictions_ensemble.csv")),
                   student_image=md5(os.path.join(args.student_image, "predictions_ensemble.csv"))))
    os.makedirs(out)
    main_t.to_csv(os.path.join(out, "main_table.csv"), index=False)
    comp.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    sub.to_csv(os.path.join(out, "subtypes.csv"), index=False)
    cal.to_csv(os.path.join(out, "calibration.csv"), index=False)
    pd.concat([coh[["pid", "split", "subtype", "pCR"]], P.reset_index(drop=True)], axis=1).to_csv(
        os.path.join(out, "predictions.csv"), index=False)
    if chk is not None:
        chk.to_csv(os.path.join(out, "cnn_check.csv"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    cols = ["id", "model", "fit", "val_auroc", "auroc", "auroc_ci_low", "auroc_ci_high", "brier", "calib_slope",
            "threshold", "recall_pcr", "specificity", "precision_pcr", "f1_pcr"]
    print(f"student: {scfg.get('arch', 'cbmscnn')} recipe {scfg.get('recipe')} ROI {scfg.get('roi_size')}")
    print(f"\ntest (n={len(coh[coh.split == 'test'])}); lambda student {scfg['selected_lambda']:g}, control "
          f"{ccfg['selected_lambda']:g}, image-only {icfg['selected_lambda']:g}; late-fusion alpha {fits['late_fusion_alpha']:.2f}")
    print(main_t[cols].round(3).to_string(index=False))
    print("\npaired comparisons (DeLong, unadjusted):\n" + comp.round(4).to_string(index=False))
    print(f"-> {out}")
    return main_t


if __name__ == "__main__":
    main()
