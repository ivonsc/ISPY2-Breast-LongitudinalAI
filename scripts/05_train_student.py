# %% [markdown]
# # Step 5 — Student CNN on T0, trained with pCR loss + distillation from the step-04 teacher
#
# Student (decided 2026-12-24 after the 05c diagnosis; the CBMS CNN does not learn even train): --arch resnet18
# (default) = torchvision ResNet18 with ImageNet weights (conv1 = mean of the RGB filters over the 9 channels), on a
# 128 x 128 ROI (--roi-size) centred on the central-slice tumour mask of T0 (02d; crop centre if that slice is empty,
# roi_fallback=1), per-channel min-max on the window. Fixed training schedule (no epoch chosen on val, no early
# stopping): the model of the LAST epoch is kept. --recipe = one of the 05c RECIPES (base, reg_short, reg_strong,
# reg_freeze, reg_smooth: epochs, AdamW weight decay, dropout before fc, ROI-centre jitter, intensity scaling,
# frozen early layers, label smoothing of the label term only); the recipe is chosen with lambda = 0 on val (05c,
# criterion: ensemble val AUROC at the last epoch) and applied unchanged to every lambda and both teachers.
# --arch cbmscnn keeps the original CBMS A1 recipe described below (early stopping on val AUROC).
#
# Student inputs (--student-inputs; decided 2026-12-24 after the image-only ResNet18 grid, val only: r18_main
# lambda = 0 0.577 ... 1 0.540 -> lambda 0; the full teacher leans on the clinical variables that an image-only
# student never sees, so distillation asked it to imitate what it cannot infer):
#   image_clinical (default) = MULTIMODAL student: everything available at the start of treatment. ResNet18 on the
#       128-px T0 ROI -> 512-d embedding, concatenated with the 6 clinical variables of the cohort (step-04 CLIN:
#       menopause imputed with the train mode, the others with the train median, then StandardScaler; fitted on
#       TRAIN only, saved as clinical_preprocessor.joblib) -> one linear head on [embedding, clinical] (ResNet18Clin;
#       recipe dropout, 0.5 in reg_short, on the image embedding only). Fixed a priori 2026-12-24, before any
#       multimodal result (methods review): with the recipe lr 1e-4 and ~600 Adam steps the clinical weights could
#       move by only ~0.05 from a random start, and once the image branch fits train their gradient vanishes, so the
#       student would stay image-only in practice. Hence (--clin-init lr, default) clin_fc starts from the
#       coefficients of a clinical LR fitted on TRAIN (same standardised inputs, L2 C=1, no class weights: train
#       prior), img_fc.bias from its intercept and img_fc.weight from zero (logit = clinical LR before the first
#       step; the image branch then adds to it), and clin_fc trains with its own learning rate --clin-lr 1e-3 (same cosine factor). lambda = 0 is intermediate fusion without teacher. The privileged information is now only
#       T1–T3 (+ the teacher's T0 CBMS embedding); the matching control is the clinical_emb teacher (no T1–T3).
#       The recipe (reg_short) was chosen with the image-only student and is applied unchanged (not re-tuned).
#   image = the T0 tensor only (as before; kept for compatibility and as the ablation d0 of step 06).
# The teacher's out-of-fold train probabilities (step 04, `full/targets_train.csv`: clinical + T0 embedding +
# longitudinal FTV T0–T3) carry the privileged information of T1–T3 into training. At test time the student needs
# T0 (+ the clinical variables) only. Seeds 0–9 by default (10-model ensemble per lambda, to stabilise it).
#
#   loss = (1 - lambda) * BCE(student_logit, pCR) + lambda * T^2 * BCE(sigmoid(student_logit / T), q_T)
#   q_T  = sigmoid((logit(p_teacher) - log(n_neg / n_pos)) / T)     (T = --temperature, 1 by default: no softening)
# lambda = 0 is the ablation (same CNN and recipe, no teacher); lambda = 1 uses no label at all.
# Prior correction (--teacher-prior shift, default, fixed a priori 2026-12-24): the teacher LR was fitted with
# class_weight="balanced", i.e. at a 50 % pCR prior, while the label term uses plain BCE at the train pCR rate (as
# CBMS). Without correction every lambda > 0 would also upweight pCR, mixing "privileged information" with "class
# reweighting" in the lambda > 0 vs lambda = 0 comparison. The shift log(n_neg / n_pos) of the train split is the
# intercept offset implied by the class weights (exact for a correctly specified model, approximate otherwise). Control for the privileged-information claim: rerun with
# --teacher-feature-set clinical_emb (no T1-T3): only full > clinical_emb supports it, since the full teacher also
# passes on the clinical variables the student never sees.
#
# Recipe = CBMS A1 (A1_mri_cnn.ipynb), fixed a priori, not tuned here: A1_MRI_CNN(in_ch=9, dropout 0.5) from a
# seeded random init (--init cbms fine-tunes the published weights instead; their CNN already saw the train labels
# with val early stopping, so it is not the main setting), Adam lr 1e-4, batch 8, train_tf augmentation (min-max,
# random H/V flips, rotation +-10 deg; per sample), plain BCE without pos_weight (what A1 trained with), at most
# 60 epochs, ReduceLROnPlateau(max, factor 0.5, patience 10) and early stopping (patience 5, min delta 1e-4), both
# on validation AUROC; the weights of the best validation epoch are kept.
#
# Diagnostic options (2026-12-24, rdlab: with the A1 recipe the val AUROC is flat ~0.56 and the best epoch is 0 for every
# lambda): --stop-metric loss (val BCE against the labels; never the val teacher probabilities), --min-epochs N (no
# early stopping before N epochs), larger --patience, --init cbms (fine-tune the published weights; lambda = 0 is then
# "CBMS fine-tuned without teacher"). Defaults stay the A1 recipe until a fix is chosen on val, before any test.
# Selection (validation only, as every step): epoch per run as above; lambda = best validation AUROC of the
# seed ensemble (mean probability over --seeds), ties -> smallest lambda (less distillation). Validation metrics are
# therefore optimistic. The final student of every lambda is the seed ensemble; per-seed predictions are kept so
# step 06 can report the seed spread. Test predictions are written for every lambda (no labels here), but step 06
# evaluates on test only the selected lambda and lambda = 0 (paired DeLong / bootstrap); any all-lambda test table is
# post hoc and supplementary. With patience 10 > early-stopping patience 5, ReduceLROnPlateau never fires: the LR
# stays at 1e-4, exactly as in CBMS A1 (kept for fidelity).
# Caveats: the soft targets are out-of-fold, but the T0 embedding inside the teacher comes from the CBMS CNN trained on
# the train labels, so they are more label-informed than on new patients (train only, not test leakage). GPU training
# uses torch deterministic algorithms (warn_only) and CUBLAS_WORKSPACE_CONFIG from the sbatch; residual GPU
# nondeterminism, if warned, gives small run-to-run differences between identical seeds. --seed seeds the bootstrap;
# the training seeds are --seeds (both in config.json).
# Leakage guards: the pCR of the test patients is discarded on reading and no test metric is computed (step 06).
# Only the teacher's TRAIN out-of-fold probabilities are read; its val/test probabilities (which use T1–T3) are
# never used for training, early stopping or lambda selection. A teacher run built with --allow-incomplete is
# refused.
#
# Usage:
#     python scripts/05_train_student.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --teacher results/04_train_teacher/nested_cv --device cuda --run-name main
# On rdlab: slurm/05_train_student.sbatch.
# Outputs (results/05_train_student/<run_name>/, an existing run folder is refused):
#     history.csv            lam, seed, epoch, lr, train_loss/bce/kd (augmented training batches), and in eval mode
#                            without augmentation: train_eval_bce, train_auroc, train_p_sd, val_bce, val_auroc, val_p_sd
#     reference.csv          only with --reference-weights: val AUROC / BCE / SD of the published CBMS CNN (inference)
#     runs.csv               lam, seed, best_epoch, best_val_auroc, epochs_run
#     lambda_summary.csv     per lam (lambda): val AUROC of the seed ensemble [95 % CI], Brier, mean/SD over seeds of the
#                            per-seed val AUROC, selected flag
#     predictions.csv        pid, split (val, test), lam, seed, p_student            (per seed; no pCR column)
#     predictions_ensemble.csv  pid, split, lam, p_student (mean over seeds)        (what step 06 evaluates)
#     metrics_selected.csv   val metrics of the selected ensemble, incl. its Youden threshold (chosen on val)
#     weights/lambda<l>_seed<s>.pt  state_dict of the best epoch (resnet18: the last epoch); config.json
#     clinical_preprocessor.joblib  only image_clinical: imputer + scaler fitted on train (reused by step 07)

# %%
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
_spec05c = importlib.util.spec_from_file_location(
    "step05c", os.path.join(os.path.dirname(os.path.abspath(__file__)), "05c_diagnose_recipe.py"))
step05c = importlib.util.module_from_spec(_spec05c)
_spec05c.loader.exec_module(step05c)        # ROI windows, augmentation, recipes, ResNet18: the same code as 05c
from ispy2pcr.data.transformations import train_tf, val_tf  # noqa: E402  (identical to CBMS transformations.py)
from ispy2pcr.eval.metrics import bootstrap_ci, threshold_metrics, youden_threshold  # noqa: E402
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402  (identical to CBMS mri_cnn_model.py)
from ispy2pcr.models.resnet import ResNet18Clin  # noqa: E402

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = list(range(10))     # 10 seeds (2026-12-24; image-only grid had 5)
CLIN = ["age", "menopause", "tum_vol", "HR", "HER2", "TripleNeg"]     # = step-04 CLIN (checked in tests)
TEACHER = "results/04_train_teacher/nested_cv"      # step 04 with C by inner CV on train (2026-12-24)
P_CLIP = 1e-6       # keeps logit(p_teacher) finite


# %%
def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(name)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_teacher_targets(teacher_dir, feature_set="full"):
    """Train out-of-fold p_teacher of step 04 (LR) or 04c (longitudinal CNN, teacher v2); refuses runs that counted
    unfinished visits as absent."""
    cfg_path = os.path.join(teacher_dir, "config.json")
    path = os.path.join(teacher_dir, feature_set, "targets_train.csv")
    for p in (cfg_path, path):
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found: is {teacher_dir} a step-04 run folder (results/04_train_teacher/<run>)?")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get("allow_incomplete") or cfg.get("stream_problems"):
        raise SystemExit(f"{teacher_dir} was built with --allow-incomplete or with stream problems: not a teacher")
    fs_cfg = cfg.get("feature_sets", {}).get(feature_set, {})
    if "oof_fold_C" not in fs_cfg and not fs_cfg.get("oof"):     # oof: step-04c CNN teacher (out-of-fold)
        raise SystemExit(f"{teacher_dir} predates the nested-CV step 04 (C chosen on val AUROC): rerun step 04")
    t = pd.read_csv(path)
    if list(t) != ["pid", "fold", "p_teacher"] or t.pid.duplicated().any() or not t.p_teacher.between(0, 1).all():
        raise SystemExit(f"{path}: expected unique pids with fold and p_teacher in [0, 1]")
    return t, cfg, path


def load_data(args):
    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val", "test"])].reset_index(drop=True)
    coh.loc[coh.split == "test", "pCR"] = np.nan            # test labels are never used here
    if coh.pid.duplicated().any() or coh.loc[coh.split != "test", "pCR"].isna().any():
        raise SystemExit("duplicated pids or missing train/val pCR in the cohort")
    t, tcfg, tpath = load_teacher_targets(args.teacher, args.teacher_feature_set)
    train_pids = set(coh.pid[coh.split == "train"])
    if set(t.pid) != train_pids:
        raise SystemExit(f"teacher targets cover {len(t)} pids, the train split has {len(train_pids)}: "
                         f"{len(set(t.pid) - train_pids)} extra, {len(train_pids - set(t.pid))} missing")
    df = coh[["pid", "split", "pCR"] + CLIN].merge(t[["pid", "p_teacher"]], on="pid", how="left", validate="1:1")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    ok = index[(index.visit == "T0") & (index.status == "ok")]
    if args.t0_source:
        ok = ok[ok.source == args.t0_source]
    if ok.pid.duplicated().any():
        raise SystemExit("duplicated T0 rows in tensors_index.csv")
    if "path" in ok:            # the index path, if step 02/02c wrote one, must be the file read here
        ip = ok.set_index("pid").path.reindex(df.pid)
        bad = [p for p, f in zip(df.pid, ip) if isinstance(f, str) and os.path.basename(f) != f"{p}_T0.npy"]
        if bad:
            raise SystemExit(f"tensors_index.csv path of {bad[:3]} is not <pid>_T0.npy")
    df["path"] = [os.path.join(args.tensors, f"{p}_T0.npy") for p in df.pid]
    missing = sorted(set(df.pid) - set(ok.pid)) + [p for p, f in zip(df.pid, df.path) if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"{len(missing)} cohort patients without an ok T0 tensor, e.g. {missing[:3]}")
    return df, tcfg, tpath


def clinical_preprocessor():
    """As the step-04 clinical pipeline: menopause -> train mode, others -> train median, then StandardScaler.
    Transformer names 'clin' / 'num' as in step 04 (step 07 checks the fitted statistics with the same code)."""
    def imp(strategy):
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    ct = ColumnTransformer([("clin", imp("most_frequent"), ["menopause"]),
                            ("num", imp("median"), [c for c in CLIN if c != "menopause"])],
                           verbose_feature_names_out=False)
    return make_pipeline(ct, StandardScaler())


def clinical_tensor(pre, df):
    return torch.tensor(pre.transform(df[CLIN]), dtype=torch.float32)


def load_tensors(paths):
    """(N, 9, H, W) float32, each tensor min-max normalised alone (val_tf = first step of train_tf)."""
    xs = []
    for p in paths:
        x = np.load(p).astype(np.float32)
        if x.ndim != 3 or x.shape[0] != 9:
            raise ValueError(f"{p}: expected (9, H, W), got {x.shape}")
        xs.append(val_tf(torch.from_numpy(x)))
    shapes = {tuple(x.shape) for x in xs}
    if len(shapes) > 1:
        raise SystemExit(f"T0 tensors have different shapes {sorted(shapes)[:3]}: CBMS batches need one size")
    return torch.stack(xs)


AUGMENT = train_tf.transforms[1:]       # train_tf without its min-max (already applied in load_tensors)


def augment(xb):
    """Random flips and rotation drawn per sample, as the CBMS Dataset applied train_tf item by item."""
    out = xb.clone()
    for i in range(len(out)):
        x = out[i]
        for t in AUGMENT:
            x = t(x)
        out[i] = x
    return out


def prior_shift(p, n_pos, n_neg):
    """Moves probabilities of a class_weight='balanced' model (50 % prior) to the prior n_pos / (n_pos + n_neg)."""
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p)) - np.log(n_neg / n_pos))))


def distill_loss(logit, y, p_teacher, lam, temperature=1.0):
    """(1 - lam) BCE(logit, y) + lam T^2 BCE(sigmoid(logit / T), sigmoid(logit(p_teacher) / T)); returns parts.
    p_teacher is the (prior-corrected) teacher probability."""
    bce = F.binary_cross_entropy_with_logits(logit, y) if lam < 1 else logit.new_zeros(())
    if lam > 0:
        q = torch.sigmoid(torch.logit(p_teacher.clamp(P_CLIP, 1 - P_CLIP)) / temperature)
        kd = temperature ** 2 * F.binary_cross_entropy_with_logits(logit / temperature, q)
    else:
        kd = logit.new_zeros(())
    return (1 - lam) * bce + lam * kd, bce, kd


@torch.no_grad()
def predict(model, x, device, batch_size=64, clin=None):
    """Probabilities; clin (N, n_clin) is passed to multimodal models (ResNet18Clin)."""
    model.eval()
    out = [torch.sigmoid(model(x[i:i + batch_size].to(device)) if clin is None else
                         model(x[i:i + batch_size].to(device), clin[i:i + batch_size].to(device))).view(-1).cpu()
           for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def bce_np(y, p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train_one(lam, seed, data, args, device):
    """One student; returns (model at its best epoch, history rows, best epoch, val AUROC at the best epoch).
    Best epoch / early stopping / LR plateau on --stop-metric (val AUROC, CBMS A1, or val BCE against the labels);
    stopping is allowed only after --min-epochs epochs. Each epoch logs, in eval mode without augmentation, the BCE,
    AUROC and SD of the predictions on train and on val (train_loss/bce/kd = the augmented training batches)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x_tr, y_tr, pt_tr, x_val, y_val = data
    model = A1_MRI_CNN(in_ch=9, dropout=0.5)
    if args.init == "cbms":
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_loss = getattr(args, "stop_metric", "auroc") == "loss"
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min" if use_loss else "max", factor=0.5,
                                                       patience=args.lr_patience)
    gen = torch.Generator().manual_seed(seed)
    best, best_score, best_epoch, best_auc, bad, rows = None, -np.inf, -1, np.nan, 0, []
    y_tr_np = y_tr.numpy()
    min_epochs = getattr(args, "min_epochs", 0)
    for epoch in range(args.max_epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=gen)
        tot = {"loss": 0.0, "bce": 0.0, "kd": 0.0}
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb = augment(x_tr[b]).to(device)
            logit = model(xb).view(-1)
            loss, bce, kd = distill_loss(logit, y_tr[b].to(device), pt_tr[b].to(device), lam, args.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in zip(tot, (loss, bce, kd)):
                tot[k] += v.item() * len(b)
        p_val, p_tr = predict(model, x_val, device), predict(model, x_tr, device)
        auc, val_bce = roc_auc_score(y_val, p_val), bce_np(y_val, p_val)
        rows.append(dict(lam=lam, seed=seed, epoch=epoch, lr=opt.param_groups[0]["lr"],
                         **{f"train_{k}": v / len(x_tr) for k, v in tot.items()},
                         train_eval_bce=bce_np(y_tr_np, p_tr), train_auroc=roc_auc_score(y_tr_np, p_tr),
                         train_p_sd=float(np.std(p_tr)), val_bce=val_bce, val_auroc=auc, val_p_sd=float(np.std(p_val))))
        score = -val_bce if use_loss else auc
        if score > best_score + args.min_delta:
            best, best_score, best_epoch, best_auc, bad = copy.deepcopy(model.state_dict()), score, epoch, auc, 0
        else:
            bad += 1
        sched.step(val_bce if use_loss else auc)
        if epoch + 1 >= min_epochs and bad >= args.patience:
            break
    model.load_state_dict(best)
    return model, rows, best_epoch, best_auc


def train_resnet(lam, seed, data, args, device):
    """ResNet18 student with the 05c recipe and a fixed schedule; returns (last-epoch model, rows, last epoch, val
    AUROC at the last epoch). Loss: distill_loss with the label term on smoothed labels (recipe smoothing)."""
    rc = step05c.RECIPES[args.recipe]
    epochs = args.base_epochs if rc["epochs"] is None else args.reg_epochs
    step05c.seed_all(seed)
    x_tr, y_tr, pt_tr, x_val, y_val, win, offs, c_tr, c_val = data
    pretrained = args.resnet_weights == "imagenet"
    if c_tr is None:
        model = step05c.make_model("resnet18", x_tr.shape[1], pretrained, rc["dropout"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=rc["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.01)
    else:
        model = ResNet18Clin(x_tr.shape[1], c_tr.shape[1], pretrained, rc["dropout"])
        if args.clin_init == "lr":
            with torch.no_grad():
                model.clin_fc.weight.copy_(torch.tensor([args.clin_init_coef], dtype=torch.float32))
                model.img_fc.bias.fill_(args.clin_init_intercept)
                model.img_fc.weight.zero_()
        model.to(device)
        clin = list(model.clin_fc.parameters())
        rest = [q for n, q in model.named_parameters() if not n.startswith("clin_fc.")]
        opt = torch.optim.AdamW([dict(params=rest, lr=args.lr), dict(params=clin, lr=args.clin_lr)],
                                weight_decay=rc["wd"])
        # same cosine to 1 % as CosineAnnealingLR, applied as a factor to both groups
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 0.01 + 0.99 * (1 + np.cos(np.pi * min(e, epochs) / epochs)) / 2)
    gen = torch.Generator().manual_seed(seed)
    y_lab = y_tr * (1 - rc["smoothing"]) + rc["smoothing"] / 2
    frozen, rows, y_np = step05c.frozen_modules(model), [], y_tr.numpy()
    bs = args.batch_size
    for epoch in range(epochs):
        freeze = epoch < rc["freeze_epochs"]
        for m in frozen:
            for prm in m.parameters():
                prm.requires_grad = not freeze
        model.train()
        if freeze:
            for m in frozen:
                m.eval()
        perm = torch.randperm(len(y_tr), generator=gen)
        tot = {"loss": 0.0, "bce": 0.0, "kd": 0.0}
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            xb = step05c.jitter_batch(win, offs, b, args.roi_size, rc["jitter"], rc["intensity"], False, gen)
            logit = (model(xb.to(device)) if c_tr is None else model(xb.to(device), c_tr[b].to(device))).view(-1)
            loss, bce, kd = distill_loss(logit, y_lab[b].to(device), pt_tr[b].to(device), lam, args.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in zip(tot, (loss, bce, kd)):
                tot[k] += v.item() * len(b)
        lr_now = opt.param_groups[0]["lr"]
        sched.step()
        p_val, p_tr = predict(model, x_val, device, clin=c_val), predict(model, x_tr, device, clin=c_tr)
        extra = {} if c_tr is None else dict(clin_w_norm=float(model.clin_fc.weight.norm()))
        rows.append(dict(lam=lam, seed=seed, epoch=epoch, lr=lr_now, frozen=freeze, **extra,
                         **{f"train_{k}": v / len(y_tr) for k, v in tot.items()},
                         train_eval_bce=bce_np(y_np, p_tr), train_auroc=roc_auc_score(y_np, p_tr),
                         train_p_sd=float(np.std(p_tr)), val_bce=bce_np(y_val, p_val),
                         val_auroc=roc_auc_score(y_val, p_val), val_p_sd=float(np.std(p_val))))
    for m in frozen:
        for prm in m.parameters():
            prm.requires_grad = True
    return model, rows, epochs - 1, rows[-1]["val_auroc"]


def roi_inputs(df, args):
    """ROI eval inputs (N, 9, S, S) of the patients of df (cy / cx from the 02d mask index)."""
    X = np.stack([np.load(p).astype(np.float32) for p in df.path])
    return X, step05c.make_inputs(X, None, df, args.roi_size, False)


def add_roi_centres(df, masks):
    mi = pd.read_csv(os.path.join(masks, "masks_index.csv")).set_index("pid")
    if "roi_fallback" not in mi:
        raise SystemExit(f"{masks}/masks_index.csv predates the ROI fallback: rerun 02d")
    bad = [p for p in df.pid if p not in mi.index or mi.status.get(p) != "ok" or not bool(mi.tensor_match.get(p))]
    if bad:
        raise SystemExit(f"{len(bad)} patients without a matching T0 mask in {masks}, e.g. {bad[:3]}")
    df = df.copy()
    df["cy"], df["cx"] = mi.cy.reindex(df.pid).to_numpy(), mi.cx.reindex(df.pid).to_numpy()
    df["roi_fallback"] = mi.roi_fallback.reindex(df.pid).to_numpy()
    return df


def summarise_lambdas(ens, runs, y_val, seed):
    rows = []
    for lam, g in ens[ens.split == "val"].groupby("lam"):
        p = g.set_index("pid").p_student.reindex(y_val.index).to_numpy()
        lo, hi = bootstrap_ci(y_val.to_numpy(), p, seed=seed)
        r = runs[runs.lam == lam].best_val_auroc
        rows.append(dict(lam=lam, val_auroc=roc_auc_score(y_val, p), val_auroc_ci_low=lo, val_auroc_ci_high=hi,
                         val_brier=brier_score_loss(y_val, p), p_sd=float(np.std(p)), n_seeds=len(r),
                         seed_auroc_mean=r.mean(), seed_auroc_sd=r.std(ddof=1) if len(r) > 1 else np.nan))
    s = pd.DataFrame(rows).sort_values("lam").reset_index(drop=True)
    s["selected"] = s.index == s.val_auroc.idxmax()         # idxmax: first max = smallest lambda on ties
    return s


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, help="cohort.csv of step 01")
    ap.add_argument("--tensors", required=True, help="folder with tensors_index.csv and <pid>_T0.npy (02c)")
    ap.add_argument("--teacher", default=TEACHER, help="step-04 run folder (default %(default)s)")
    ap.add_argument("--teacher-feature-set", default="full", help="sub-folder of the teacher run (default full)")
    ap.add_argument("--t0-source", default="breastdcedl", help="required source of the T0 rows ('' = any)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS, help="distillation weights (0 = ablation)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="one student per seed and lambda")
    ap.add_argument("--temperature", type=float, default=1.0, help="fixed a priori, do not tune")
    ap.add_argument("--teacher-prior", choices=["shift", "none"], default="shift",
                    help="shift: move the balanced teacher to the train pCR prior (default, fixed a priori)")
    ap.add_argument("--arch", choices=["resnet18", "cbmscnn"], default="resnet18",
                    help="student: ResNet18 on the tumour ROI (default) or the CBMS A1 CNN")
    ap.add_argument("--recipe", choices=list(step05c.RECIPES), help="05c recipe of the ResNet18 student (required)")
    ap.add_argument("--student-inputs", choices=["image_clinical", "image"], default=None,
                    help="image_clinical: ResNet18 ROI embedding + 6 clinical variables (default for resnet18, "
                         "2026-12-24); "
                         "image: T0 tensor only (previous student, ablation d0 of step 06)")
    ap.add_argument("--clin-init", choices=["lr", "random"], default="lr",
                    help="lr: clinical head weights start from a clinical LR fitted on train (fixed a priori)")
    ap.add_argument("--clin-lr", type=float, default=1e-3,
                    help="learning rate of the clinical weights of the multimodal head (fixed a priori)")
    ap.add_argument("--roi-size", type=int, default=128)
    ap.add_argument("--masks", help="02d folder (masks_index.csv) for the ROI centres (resnet18)")
    ap.add_argument("--reg-epochs", type=int, default=12, help="epochs of the reg_* recipes (as 05c)")
    ap.add_argument("--base-epochs", type=int, default=40, help="epochs of the base recipe (as 05c)")
    ap.add_argument("--resnet-weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--init", choices=["scratch", "cbms"], default="scratch")
    ap.add_argument("--weights", help="CBMS state_dict (weights.pt), only for --init cbms")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=None, help="default 16 (resnet18, as 05c) / 8 (cbmscnn, A1)")
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5, help="early stopping on val AUROC (CBMS: 5)")
    ap.add_argument("--lr-patience", type=int, default=10, help="ReduceLROnPlateau patience (CBMS: 10)")
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--stop-metric", choices=["auroc", "loss"], default="auroc",
                    help="best epoch / early stopping / LR plateau on val AUROC (CBMS A1) or val BCE")
    ap.add_argument("--min-epochs", type=int, default=0, help="no early stopping before this many epochs")
    ap.add_argument("--reference-weights",
                    help="diagnostic: CBMS weights.pt; logs the val AUROC of the published CNN on these tensors")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (training seeds: --seeds)")
    args = ap.parse_args(argv)
    if not all(0 <= lam <= 1 for lam in args.lambdas) or len(set(args.lambdas)) != len(args.lambdas):
        raise SystemExit("--lambdas must be distinct values in [0, 1]")
    if args.init == "cbms" and not args.weights:
        raise SystemExit("--init cbms needs --weights")
    if args.student_inputs is None:
        args.student_inputs = "image_clinical" if args.arch == "resnet18" else "image"
    if args.arch == "resnet18":
        if not args.recipe or not args.masks:
            raise SystemExit("--arch resnet18 needs --recipe and --masks (02d)")
        if args.init == "cbms" or args.reference_weights:
            raise SystemExit("--init cbms / --reference-weights are for --arch cbmscnn only")
        if args.batch_size is None:
            args.batch_size = 16          # as 05c
    else:
        if args.student_inputs != "image":
            raise SystemExit("--arch cbmscnn is image only: use --student-inputs image")
        if args.batch_size is None:
            args.batch_size = 8
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = resolve_device(args.device)

    out = os.path.join(args.results, "05_train_student", args.run_name)
    if os.path.exists(os.path.join(out, "runs.csv")):
        raise SystemExit(f"{out} already has a run: use another --run-name")
    os.makedirs(os.path.join(out, "weights"), exist_ok=True)

    df, tcfg, tpath = load_data(args)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"patients: train {len(train)}, val {len(val)}, test {len(test)} (no test metric is computed) | {device}")
    n_pos, n_neg = int(train.pCR.sum()), int((train.pCR == 0).sum())
    train["p_teacher_raw"] = train.p_teacher
    if args.teacher_prior == "shift":
        train["p_teacher"] = prior_shift(train.p_teacher_raw, n_pos, n_neg)
    if args.arch == "resnet18":
        train, val, test = (add_roi_centres(d, args.masks) for d in (train, val, test))
        for r in pd.concat([train, val, test]).query("roi_fallback == 1").itertuples():
            print(f"WARNING: {r.pid} ({r.split}): empty central-slice mask, ROI on the crop centre (roi_fallback=1)")
        X_tr, x_tr = roi_inputs(train, args)
        (_, x_val), (_, x_te) = roi_inputs(val, args), roi_inputs(test, args)
        win, offs = step05c.make_windows(X_tr, None, train, args.roi_size, False,
                                         step05c.RECIPES[args.recipe]["jitter"])
        del X_tr
    else:
        x_tr, x_val, x_te = (load_tensors(d.path) for d in (train, val, test))
    pre, c_tr, c_val, c_te = None, None, None, None
    if args.student_inputs == "image_clinical":
        pre = clinical_preprocessor().fit(train[CLIN])          # train only
        c_tr, c_val, c_te = (clinical_tensor(pre, d) for d in (train, val, test))
        joblib.dump(pre, os.path.join(out, "clinical_preprocessor.joblib"))
        from sklearn.linear_model import LogisticRegression
        lr0 = LogisticRegression(max_iter=5000).fit(c_tr.numpy(), train.pCR.astype(int))     # train only, train prior
        args.clin_init_coef = [float(v) for v in lr0.coef_[0]]
        args.clin_init_intercept = float(lr0.intercept_[0])
        print("clinical head init (LR on train, standardised): " + ", ".join(
            f"{k} {v:+.3f}" for k, v in zip(CLIN, args.clin_init_coef)) + f", intercept {args.clin_init_intercept:+.3f}")
        miss = pd.concat([train, val, test])[CLIN].isna().sum()
        print("clinical inputs (imputed with train mode / median, standardised on train): missing per variable "
              + ", ".join(f"{k} {v}" for k, v in miss.items()))
    print(f"student inputs {tuple(x_tr.shape[1:])} + {0 if c_tr is None else c_tr.shape[1]} clinical ({args.arch}); train pCR rate {train.pCR.mean():.3f}; p_teacher mean raw "
          f"{train.p_teacher_raw.mean():.3f} -> used {train.p_teacher.mean():.3f} (SD {train.p_teacher.std():.3f}, "
          f"--teacher-prior {args.teacher_prior})")
    if abs(train.p_teacher.mean() - train.pCR.mean()) > 0.05:
        print("WARNING: the mean soft target differs from the train pCR rate by > 0.05: lambda > 0 changes the "
              "effective class balance, not only the information")
    y_val = val.set_index("pid").pCR.astype(int)
    if args.reference_weights:          # inference only, val only
        ref = A1_MRI_CNN(in_ch=9)
        ref.load_state_dict(torch.load(args.reference_weights, map_location="cpu", weights_only=True), strict=True)
        p_ref = predict(ref.to(device), x_val, device)
        r = dict(model="cbms_published", val_auroc=roc_auc_score(y_val, p_ref), val_bce=bce_np(y_val.to_numpy(), p_ref),
                 val_p_sd=float(np.std(p_ref)), val_p_min=float(p_ref.min()), val_p_max=float(p_ref.max()))
        pd.DataFrame([r]).to_csv(os.path.join(out, "reference.csv"), index=False)
        print("published CBMS CNN on these val tensors: " + ", ".join(f"{k} {v:.4f}" for k, v in r.items()
                                                                       if k != "model"))
    data = (x_tr, torch.tensor(train.pCR.to_numpy(np.float32)), torch.tensor(train.p_teacher.to_numpy(np.float32)),
            x_val, y_val.to_numpy())
    if args.arch == "resnet18":
        data = data + (win, offs, c_tr, c_val)

    cfg = dict(vars(args), device_used=str(device), torch=torch.__version__,
               n=dict(train=len(train), val=len(val), test=len(test)), teacher_targets=tpath,
               train_pcr_rate=float(train.pCR.mean()), p_teacher_mean_raw=float(train.p_teacher_raw.mean()),
               p_teacher_mean_used=float(train.p_teacher.mean()), prior_shift_logit=float(np.log(n_neg / n_pos)),
               training_seeds=args.seeds, bootstrap_seed=args.seed,
               teacher_index_md5=tcfg.get("md5", {}).get("index"),
               teacher_selected_C=tcfg.get("feature_sets", {}).get(args.teacher_feature_set, {}).get("selected_C"),
               md5=dict(cohort=md5(args.cohort), teacher_targets=md5(tpath),
                        index=md5(os.path.join(args.tensors, "tensors_index.csv"))))
    if args.arch == "resnet18":
        import torchvision
        cfg["torchvision"] = torchvision.__version__
        cfg["recipe_params"] = step05c.RECIPES[args.recipe]
        if pre is not None:
            ct = pre[0]
            cfg["clinical_columns"] = CLIN
            cfg["clinical_imputer"] = dict(zip(["menopause"] + ct.transformers_[1][2],
                                               [float(v) for v in np.r_[ct.named_transformers_["clin"].statistics_,
                                                                        ct.named_transformers_["num"].statistics_]]))
            cfg["clinical_scaler"] = dict(mean=pre[1].mean_.tolist(), scale=pre[1].scale_.tolist())
            cfg["clinical_head_note"] = ("logit = img_fc(dropout(z)) + clin_fc(clinical); dropout on the image "
                                         "embedding only; clin_fc lr = clin_lr, rest lr = lr, same cosine factor")
            cfg["md5"]["clinical_preprocessor"] = md5(os.path.join(out, "clinical_preprocessor.joblib"))
            import sklearn
            cfg["sklearn"] = sklearn.__version__
        cfg["recipe_selected_with"] = "image-only student, lambda = 0, val (05c diag5)"
        cfg["md5"]["masks_index"] = md5(os.path.join(args.masks, "masks_index.csv"))
        cfg["md5"]["recipes_script"] = md5(_spec05c.origin)
        cfg["runs_columns_note"] = ("resnet18: fixed schedule, runs.csv best_epoch / best_val_auroc = LAST epoch; "
                                    "history train_bce = label term against the (smoothed) recipe labels, "
                                    "lr = backbone / image group (multimodal clin_fc: clin_lr x same factor), "
                                    "train_eval_bce = BCE against the true labels")
    if cfg["teacher_index_md5"] and cfg["teacher_index_md5"] != cfg["md5"]["index"]:
        print("WARNING: tensors_index.csv differs from the one the teacher run read (md5)")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    hist, runs, preds = [], [], []
    for lam in args.lambdas:
        for seed in args.seeds:
            t0 = time.time()
            fit = train_resnet if args.arch == "resnet18" else train_one
            model, rows, ep, auc = fit(lam, seed, data, args, device)
            hist += rows
            runs.append(dict(lam=lam, seed=seed, best_epoch=ep, best_val_auroc=auc, epochs_run=len(rows)))
            torch.save(model.state_dict(), os.path.join(out, "weights", f"lambda{lam:g}_seed{seed}.pt"))
            for d, x, c in (("val", x_val, c_val), ("test", x_te, c_te)):
                part = (val if d == "val" else test)[["pid", "split"]]
                preds.append(part.assign(lam=lam, seed=seed, p_student=predict(model, x, device, clin=c)))
            print(f"lambda {lam:g} seed {seed}: best epoch {ep} / {len(rows)}, val AUROC {auc:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)     # partial progress

    runs = pd.DataFrame(runs)
    preds = pd.concat(preds, ignore_index=True)
    ens = preds.groupby(["pid", "split", "lam"], as_index=False, sort=False).p_student.mean()
    summary = summarise_lambdas(ens, runs, y_val, args.seed)
    lam_sel = float(summary.lam[summary.selected].iloc[0])
    sel = ens[(ens.lam == lam_sel) & (ens.split == "val")].set_index("pid").p_student.reindex(y_val.index)
    thr = youden_threshold(y_val, sel)
    lo, hi = bootstrap_ci(y_val.to_numpy(), sel.to_numpy(), seed=args.seed)
    metrics = pd.DataFrame([dict(split="val", lam=lam_sel, n=len(y_val), n_pcr=int(y_val.sum()),
                                 auroc=roc_auc_score(y_val, sel), auroc_ci_low=lo, auroc_ci_high=hi,
                                 brier=brier_score_loss(y_val, sel), **threshold_metrics(y_val, sel, thr))])

    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    summary.to_csv(os.path.join(out, "lambda_summary.csv"), index=False)
    preds.to_csv(os.path.join(out, "predictions.csv"), index=False)
    ens.to_csv(os.path.join(out, "predictions_ensemble.csv"), index=False)
    metrics.to_csv(os.path.join(out, "metrics_selected.csv"), index=False)
    cfg["selected_lambda"] = lam_sel
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print("\nval AUROC of the seed ensemble per lambda (lambda chosen on val: optimistic"
          + ("; fixed schedule, last epoch)" if args.arch == "resnet18" else "; epochs chosen on val)") + ":")
    print(summary.round(3).to_string(index=False))
    print(f"selected lambda = {lam_sel:g} -> {out}")
    if lam_sel == max(args.lambdas) and len(args.lambdas) > 1:
        print("WARNING: the selected lambda is the largest of the grid")
    return summary


if __name__ == "__main__":
    main()
