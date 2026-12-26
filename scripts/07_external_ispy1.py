# %% [markdown]
# # Step 7 — External validation on I-SPY1 (T0 only, models frozen from I-SPY2, run ONCE)
#
# Nothing is fitted, chosen or recalibrated on I-SPY1. Every model, threshold and fusion weight comes from I-SPY2:
#   clinical LR, clinical + CBMS embedding     step-04 teacher.joblib (fitted on I-SPY2 train, C by inner CV)
#   CBMS CNN                                    published weights.pt on the whole 256-px T0 tensor (CBMS trained on
#                                               I-SPY2/ACRIN only: A1 filters "ISPY2|ACRIN", no I-SPY1 pid in train)
#   students (selected lambda, lambda = 0,      step-05 weights (weights/lambda<l>_seed<s>.pt), seed ensemble, ResNet18
#   control, image-only)                        on the 128-px T0 ROI centred on the I-SPY1 mask (02d --dataset spy1);
#                                               multimodal students (d-f) also take the clinical vector through their
#                                               own clinical_preprocessor.joblib (imputer + scaler fitted on I-SPY2 train)
#   CBMS T0 embedding of (b)                    computed here with the frozen CBMS CNN (as step 03)
#   Youden thresholds, late-fusion alpha,       from the I-SPY2 val rows of the step-06 run (predictions.csv, config)
#   val-fitted 2nd-level LRs                    refitted on those I-SPY2 val rows (deterministic, as in step 06)
# Models: the rows of step 06 except (g) teacher_full, which needs T1-T3 (not available for I-SPY1 here).
# Main fusion: parameter-free mean of logits (decided 2026-12-24); val-fitted fusion = sensitivity ("fitted on val").
# Clinical variables: I-SPY1 has no menopause (100 % missing) -> imputed with the I-SPY2 TRAIN mode; the other
# variables with missing values are imputed with the I-SPY2 train median (as the step-04 pipeline imputers, whose
# fitted statistics, and those of the multimodal students' preprocessors, are checked to be equal). Imputation is
# written to imputation.csv and printed. Because menopause is constant in I-SPY1, its coefficient only shifts the
# clinical logit by a constant: no effect on the AUROC of (a), (b), of the multimodal students (d-f: linear head on
# [image embedding, clinical]) and of the logit-scale fusions (c, d0, mean logit or val-fitted), but it does affect (h)
# (a * p_clin + (1 - a) * p_cnn is not invariant to a logit shift), calibration and the thresholded metrics.
# Reproduction check (always): the frozen models are re-applied to the I-SPY2 val patients and must reproduce the
# step-06 val predictions (max |diff| <= --check-tol), so I-SPY1 sees exactly the models of step 06.
# Patients without an ok T0 tensor / mask are excluded and listed (excluded.csv). Subtypes from the cohort column.
# Run once: an existing run folder is refused; a second run under 07_external_ispy1 needs --additional-run-reason.
#
# Usage:
#     python scripts/07_external_ispy1.py --cohort results/cohort/default/cohort.csv \
#         --teacher results/04_train_teacher/nested_cv --student results/05_train_student/main \
#         --control results/05_train_student/mm_ctrl --student-image results/05_train_student/r18_main \
#         --eval06 results/06_evaluate/final \
#         --tensors $DATA_ROOT/tensors_ispy1 --masks $DATA_ROOT/t0_masks_ispy1 \
#         --ispy2-tensors $DATA_ROOT/tensors --ispy2-masks $DATA_ROOT/t0_masks --weights $DATA_ROOT/weights/weights.pt
# On rdlab: slurm/07_external_ispy1.sbatch (builds the I-SPY1 tensors and masks with 02c / 02d --dataset spy1 first).
# Outputs (results/07_external_ispy1/<run_name>/): main_table.csv (I-SPY1 metrics in the `auroc`... columns,
#     val_auroc = I-SPY2 val), comparisons.csv, subtypes.csv, calibration.csv, predictions.csv, imputation.csv,
#     val_check.csv, excluded.csv, config.json

# %%
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.models.resnet import ResNet18Clin, ResNet18In  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


step03 = _load("step03", "03_extract_embeddings.py")
step04 = _load("step04", "04_train_teacher.py")
step05c = _load("step05c", "05c_diagnose_recipe.py")
step06 = _load("step06", "06_evaluate.py")

CLIN = step04.CLIN
MODELS = [m for m in step06.MODELS if m[0] != "g"]       # (g) needs T1-T3
IMAGE = ["cnn_cbms", "student", "student_l0", "student_ctrl", "student_img"]     # reproduced on I-SPY2 val


# %%
def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def impute_clinical(ext, train):
    """I-SPY2 train mode (menopause) / median (others), as the step-04 imputers. Returns (imputed ext, table)."""
    ext, rows = ext.copy(), []
    for c in CLIN:
        miss = ext[c].isna()
        if c == "menopause":
            value, how = float(train[c].mode().iloc[0]), "I-SPY2 train mode"
        else:
            value, how = float(train[c].median()), "I-SPY2 train median"
        rows.append(dict(variable=c, n_missing=int(miss.sum()), frac_missing=float(miss.mean()), imputed_with=how,
                         value=value))
        ext.loc[miss, c] = value
    return ext, pd.DataFrame(rows)


def check_imputers(model, table):
    """The step-04 pipeline imputers must hold the same train statistics as the explicit imputation."""
    ct = model[0]
    stats = dict(zip(["menopause"], ct.named_transformers_["clin"].statistics_))
    num_cols = ct.transformers_[[t[0] for t in ct.transformers_].index("num")][2]
    stats.update(zip(num_cols, ct.named_transformers_["num"].statistics_))
    bad = [r.variable for r in table.itertuples() if r.variable in stats and not np.isclose(stats[r.variable], r.value)]
    if bad:
        raise SystemExit(f"explicit imputation differs from the step-04 imputer statistics for {bad}")


def roi_frame(pids, tensors, masks):
    """pid, path, cy, cx, roi_fallback for patients with an ok T0 tensor (BreastDCEDL) and a matching mask."""
    idx = pd.read_csv(os.path.join(tensors, "tensors_index.csv"))
    ok = set(idx[(idx.visit == "T0") & (idx.status == "ok") & (idx.source == "breastdcedl")].pid)
    path = os.path.join(masks, "masks_index.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run 02d --dataset ... --out {masks} (see the 02d section of the log)")
    mi = pd.read_csv(path)
    if "pid" not in mi or "status" not in mi or not (mi.status == "ok").any():
        raise SystemExit(f"{path} has no pid / status columns or no ok mask (columns {list(mi)}, {len(mi)} rows): 02d "
                         "processed no patient or all failed (see the 02d section of the log); rerun 02d")
    mi = mi.set_index("pid")
    if "roi_fallback" not in mi:
        raise SystemExit(f"{masks}/masks_index.csv predates the ROI fallback: rerun 02d")
    good = mi[(mi.status == "ok") & mi.tensor_match.astype("boolean").fillna(False)].index
    rows, excl = [], []
    for p in pids:
        if p not in ok:
            excl.append(dict(pid=p, reason="no ok BreastDCEDL T0 tensor"))
        elif p not in good:
            excl.append(dict(pid=p, reason="no ok / matching T0 mask"))
        else:
            rows.append(dict(pid=p, path=os.path.join(tensors, f"{p}_T0.npy"), cy=mi.cy[p], cx=mi.cx[p],
                             roi_fallback=int(mi.roi_fallback[p])))
    return pd.DataFrame(rows), pd.DataFrame(excl, columns=["pid", "reason"])


def student_probs(run, lams, frame, device, clin=None, imput=None):
    """Seed-ensemble probabilities of a step-05 ResNet18 run at each lambda in `lams` (dict name -> lambda).
    Multimodal runs (student_inputs image_clinical) also take `clin` (clinical rows aligned with frame) through the
    run's own clinical_preprocessor.joblib, whose imputer statistics must equal the explicit imputation `imput`."""
    cfg = read_json(os.path.join(run, "config.json"))
    if cfg.get("arch") != "resnet18":
        raise SystemExit(f"{run} is not a ResNet18 student run")
    X = np.stack([np.load(p).astype(np.float32) for p in frame.path])
    x = step05c.make_inputs(X, None, frame, cfg["roi_size"], False)
    c = None
    if cfg.get("student_inputs", "image") == "image_clinical":
        pre = joblib.load(os.path.join(run, "clinical_preprocessor.joblib"))
        if imput is not None:
            check_imputers(pre, imput)
        if list(clin.pid) != list(frame.pid):
            raise SystemExit("clinical rows not aligned with the image frame")
        c = torch.tensor(pre.transform(clin[cfg["clinical_columns"]]), dtype=torch.float32)
    out = {}
    for name, lam in lams.items():
        ps = []
        for seed in cfg["seeds"]:
            if c is None:
                m = ResNet18In(9, pretrained=False, dropout=cfg["recipe_params"]["dropout"])
            else:
                m = ResNet18Clin(9, c.shape[1], pretrained=False, dropout=cfg["recipe_params"]["dropout"])
            sd = torch.load(os.path.join(run, "weights", f"lambda{lam:g}_seed{seed}.pt"), map_location="cpu",
                            weights_only=True)
            m.load_state_dict(sd, strict=True)
            ps.append(predict(m.to(device), x, device, c))
        out[name] = pd.Series(np.mean(ps, axis=0), index=frame.pid.to_numpy())
    return out, cfg


@torch.no_grad()
def predict(model, x, device, clin=None, bs=64):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + bs].to(device)) if clin is None else
                                    model(x[i:i + bs].to(device), clin[i:i + bs].to(device))).view(-1).cpu()
                      for i in range(0, len(x), bs)]).numpy()


def all_probs(df, frame, args, device, teacher_models, lams, imput=None):
    """Image-only and clinical probabilities of the frozen models for the patients of `frame` (df: clinical rows)."""
    emb_model = step03.load_cbms_cnn(args.weights, device)
    E = step03.embed(emb_model, frame.path.tolist(), device)
    emb_cols = [f"img_{i}" for i in range(E.shape[1])]
    d = df.set_index("pid").loc[frame.pid].reset_index()
    d = pd.concat([d, pd.DataFrame(E, columns=emb_cols)], axis=1)
    P = pd.DataFrame(index=frame.pid.to_numpy())
    P["clinical"] = teacher_models["clinical"].predict_proba(d)[:, 1]
    P["clinical_emb"] = teacher_models["clinical_emb"].predict_proba(d)[:, 1]
    P["cnn_cbms"] = step06.cbms_cnn_probs(args.weights, os.path.dirname(frame.path.iloc[0]), frame.pid.tolist(),
                                          device).to_numpy()
    st, _ = student_probs(args.student, {"student": lams["student"], "student_l0": 0.0}, frame, device, d, imput)
    ct, _ = student_probs(args.control, {"student_ctrl": lams["control"]}, frame, device, d, imput)
    it, _ = student_probs(args.student_image, {"student_img": lams["image"]}, frame, device)
    for k, v in {**st, **ct, **it}.items():
        P[k] = v.reindex(P.index).to_numpy()
    return P


def fuse(P, val_P, y_val, alpha):
    """Fusion rows of step 06 (mean logit, val-fitted LR, late fusion) with every weight from I-SPY2 val."""
    names = {m[0]: m[1] for m in MODELS}
    for mid, img in step06.LATE_FUSIONS:
        P[names[mid]] = step06.mean_logit(P.clinical, P[img])
        f = step06.fit_on_val(y_val, val_P.clinical, val_P[img])
        P[names[mid] + " [val-fit]"] = f(P.clinical, P[img])
    P["late_fusion_cbms"] = alpha * P.clinical + (1 - alpha) * P.cnn_cbms
    return P


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--teacher", required=True, help="step-04 run (teacher.joblib of clinical, clinical_emb)")
    ap.add_argument("--student", required=True, help="step-05 main run (ResNet18)")
    ap.add_argument("--control", required=True, help="step-05 control run (clinical_emb teacher)")
    ap.add_argument("--student-image", required=True, help="step-05 image-only run (ablation d0)")
    ap.add_argument("--eval06", required=True, help="step-06 run folder (I-SPY2 val predictions, alpha)")
    ap.add_argument("--tensors", required=True, help="I-SPY1 T0 tensors (02c --dataset spy1)")
    ap.add_argument("--masks", required=True, help="I-SPY1 T0 masks (02d --dataset spy1)")
    ap.add_argument("--ispy2-tensors", required=True, help="I-SPY2 T0 tensors (reproduction check on val)")
    ap.add_argument("--ispy2-masks", required=True, help="I-SPY2 T0 masks (reproduction check on val)")
    ap.add_argument("--weights", required=True, help="CBMS CNN state_dict (weights.pt)")
    ap.add_argument("--check-tol", type=float, default=1e-4)
    ap.add_argument("--n-boot", type=int, default=None, help="default: as the step-06 run")
    ap.add_argument("--calibration-bins", type=int, default=None, help="default: as the step-06 run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--additional-run-reason", default="")
    ap.add_argument("--run-name", default="final")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=None, help="bootstrap seed (default: as the step-06 run)")
    args = ap.parse_args(argv)
    cfg06 = read_json(os.path.join(args.eval06, "config.json"))
    for k in ("n_boot", "calibration_bins", "seed"):        # same metrics as step 06 by construction
        if getattr(args, k) is None:
            setattr(args, k, cfg06[k])
        elif getattr(args, k) != cfg06[k]:
            raise SystemExit(f"--{k.replace('_', '-')} {getattr(args, k)} differs from the step-06 run ({cfg06[k]})")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = step03.resolve_device(args.device)

    base = os.path.join(args.results, "07_external_ispy1")
    out = os.path.join(base, args.run_name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: the external cohort is evaluated once")
    others = sorted(os.listdir(base)) if os.path.isdir(base) else []
    if others and not args.additional_run_reason:
        raise SystemExit(f"step 07 already ran ({', '.join(others)}): give --additional-run-reason")

    # frozen I-SPY2 artefacts
    for k, path in (("student", os.path.join(args.student, "predictions_ensemble.csv")),
                    ("control", os.path.join(args.control, "predictions_ensemble.csv")),
                    ("student_image", os.path.join(args.student_image, "predictions_ensemble.csv"))):
        if md5(path) != cfg06["md5"][k]:
            raise SystemExit(f"{path} is not the one step 06 evaluated (md5)")
    if os.path.realpath(cfg06["teacher"]) != os.path.realpath(args.teacher):
        raise SystemExit(f"step 06 used the teacher run {cfg06['teacher']}, not {args.teacher}")
    teacher_models = {fs: joblib.load(os.path.join(args.teacher, fs, "teacher.joblib"))
                      for fs in ("clinical", "clinical_emb")}
    lam_s, lam_c = float(cfg06["student_selected_lambda"]), float(cfg06["control_selected_lambda"])
    lams = dict(student=lam_s, control=lam_c, image=float(cfg06["image_selected_lambda"]))
    alpha = float(cfg06["late_fusion_alpha"])

    coh = pd.read_csv(args.cohort)
    train2 = coh[(coh.cohort == "ISPY2") & (coh.split == "train")]
    val2 = coh[(coh.cohort == "ISPY2") & (coh.split == "val")].reset_index(drop=True)
    ext = coh[(coh.cohort == "ISPY1") & coh.pCR.notna()].reset_index(drop=True)
    if ext.empty or ext.pid.duplicated().any():
        raise SystemExit("no / duplicated I-SPY1 patients with pCR in the cohort")
    ext, imput = impute_clinical(ext, train2)
    for m in teacher_models.values():
        check_imputers(m, imput)
    print("I-SPY1 clinical imputation (I-SPY2 train statistics, nothing estimated on I-SPY1):")
    print(imput.round(3).to_string(index=False))
    print(f"menopause: {imput.set_index('variable').frac_missing['menopause']:.0%} missing in I-SPY1 -> imputed with the "
          f"I-SPY2 train mode = {imput.set_index('variable').value['menopause']:g} (constant: shifts the clinical "
          "logit only; AUROC of a, b, c, d-f, d0 unaffected; h, calibration and thresholds can be)")

    # reproduction check on I-SPY2 val
    pred06 = pd.read_csv(os.path.join(args.eval06, "predictions.csv"))
    v06 = pred06[pred06.split == "val"].set_index("pid")
    f2, ex2 = roi_frame(val2.pid.tolist(), args.ispy2_tensors, args.ispy2_masks)
    if len(ex2):
        raise SystemExit(f"I-SPY2 val patients without tensor / mask: {ex2.pid.tolist()[:3]}")
    Pv = all_probs(val2, f2, args, device, teacher_models, lams)       # raw I-SPY2 val rows (own imputers)
    chk = pd.DataFrame([dict(model=c, n=len(Pv), max_abs_diff=float((Pv[c] - v06[c].reindex(Pv.index)).abs().max()))
                        for c in ["clinical", "clinical_emb", *IMAGE]])
    print("reproduction of the step-06 I-SPY2 val predictions:\n" + chk.to_string(index=False))
    if (chk.max_abs_diff > args.check_tol).any() or chk.max_abs_diff.isna().any():
        raise SystemExit("frozen models do not reproduce the step-06 val predictions: stop")

    # I-SPY1
    frame, excl = roi_frame(ext.pid.tolist(), args.tensors, args.masks)
    excl = excl.merge(ext[["pid", "pCR", "subtype"]], on="pid", how="left")
    for r in excl.itertuples():
        print(f"EXCLUDED {r.pid} (pCR {r.pCR}, {r.subtype}): {r.reason}")
    if len(excl):
        inc = ext[~ext.pid.isin(excl.pid)]
        print(f"pCR rate: included {inc.pCR.mean():.3f} (n={len(inc)}) vs excluded {excl.pCR.mean():.3f} "
              f"(n={len(excl)})")
    for r in frame[frame.roi_fallback == 1].itertuples():
        print(f"WARNING: {r.pid}: empty central-slice mask, ROI on the crop centre (roi_fallback=1)")
    ext = ext[ext.pid.isin(frame.pid)].reset_index(drop=True)
    P1 = all_probs(ext, frame, args, device, teacher_models, lams, imput)

    y_val = val2.set_index("pid").pCR.astype(int).reindex(v06.index).to_numpy()
    val_P = v06[["clinical", *IMAGE]]
    P1 = fuse(P1, val_P, y_val, alpha)
    Pv_all = v06[[m[1] for m in MODELS]]
    names = [m[1] for m in MODELS]
    P = pd.concat([Pv_all[names], P1[names]])
    both = pd.concat([val2.set_index("pid").reindex(v06.index).reset_index()[["pid", "subtype", "pCR"]].assign(split="val"),
                      ext[["pid", "subtype", "pCR"]].assign(split="test")], ignore_index=True)
    P.index = both.pid
    main_t, comp, sub, cal = step06.evaluate(P.reset_index(drop=True), both, args, models=MODELS)
    thr06 = pd.read_csv(os.path.join(args.eval06, "main_table.csv")).set_index("model").threshold
    d_thr = (main_t.set_index("model").threshold - thr06.reindex(main_t.model)).abs().max()
    if not d_thr <= 1e-9:
        raise SystemExit(f"Youden thresholds differ from step 06 (max diff {d_thr})")
    main_t.insert(0, "cohort", "ISPY1")
    main_t = main_t.rename(columns={"n_test": "n_external", "n_pcr_test": "n_pcr_external",
                                    "val_auroc": "ispy2_val_auroc"})

    os.makedirs(out)
    main_t.to_csv(os.path.join(out, "main_table.csv"), index=False)
    comp.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    sub.to_csv(os.path.join(out, "subtypes.csv"), index=False)
    cal.to_csv(os.path.join(out, "calibration.csv"), index=False)
    pd.concat([ext[["pid", "subtype", "pCR"]], P1[names].reset_index(drop=True)], axis=1).to_csv(
        os.path.join(out, "predictions.csv"), index=False)
    imput.to_csv(os.path.join(out, "imputation.csv"), index=False)
    chk.to_csv(os.path.join(out, "val_check.csv"), index=False)
    excl.to_csv(os.path.join(out, "excluded.csv"), index=False)
    cfg = dict(vars(args), previous_runs=others, n_external=len(ext), n_pcr_external=int(ext.pCR.sum()),
               n_excluded=len(excl), roi_fallback=int(frame.roi_fallback.sum()), student_selected_lambda=lam_s,
               control_selected_lambda=lam_c, image_selected_lambda=lams["image"], late_fusion_alpha=alpha, models_omitted=["g teacher_full (needs T1-T3)"],
               torch=torch.__version__,
               md5=dict(cohort=md5(args.cohort), weights=md5(args.weights),
                        index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        masks_index=md5(os.path.join(args.masks, "masks_index.csv")),
                        eval06_predictions=md5(os.path.join(args.eval06, "predictions.csv"))))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    cols = ["id", "model", "fit", "ispy2_val_auroc", "auroc", "auroc_ci_low", "auroc_ci_high", "brier",
            "calib_slope", "threshold", "recall_pcr", "specificity", "precision_pcr", "f1_pcr"]
    print(f"\nI-SPY1 external (n={len(ext)}, pCR {int(ext.pCR.sum())}; excluded {len(excl)}); frozen I-SPY2 models, "
          f"thresholds from I-SPY2 val")
    print(main_t[cols].round(3).to_string(index=False))
    print("\npaired comparisons (DeLong, unadjusted):\n" + comp.round(4).to_string(index=False))
    print(f"-> {out}")
    return main_t


if __name__ == "__main__":
    main()
