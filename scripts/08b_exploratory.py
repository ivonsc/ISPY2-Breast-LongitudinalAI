# %% [markdown]
# # Step 8b — Exploratory strategies in the step-08 framework (repeated CV on the 982 I-SPY2 patients)
#
# EXPLORATORY. Decided 2026-12-26 before any result of it (user). The main analysis stays the predefined split (steps
# 04-06; the step-06 test is not touched again); nothing from here feeds back into it. Same 15 outer folds as step 08
# (5 folds stratified by pCR x partition seeds 0, 1, 2; checked against the step-08 partition.csv, --cv08 required).
# Using ONLY the training part of each outer fold:
#   E1 clinical_kin0  balanced LR on the 6 clinical variables + the T0 kinetic features of step 04b inside the T0
#                     mask (PE_T0, LE_T0 = late enhancement, SER_T0 clipped [0, 3]; median imputation) + indicators
#                     kin_nan_T0, ser_nan_T0; step-04 preprocessing, C by inner 5-fold CV log-loss (step04.choose_c).
#                     Uses T0 only -> deployable.
#   E2 student_aux    multimodal student of step 08 (ResNet18Clin, reg_short, 12 epochs, last epoch, clinical head
#                     initialised from a clinical LR, 5 seeds, full teacher with nested inner OOF targets + prior shift,
#                     lambda = 0.75) with an auxiliary regression head (linear, on the same dropped-out image
#                     embedding as the pCR head) predicting the relative FTV reduction
#                         r = 1 - FTV_last / FTV_T0, FTV_last = FTV at T3, else at the last available visit (T2, T1),
#                     masked (no loss) if no later visit; r clipped to [-1, 1] (fixed a priori: growth beyond 2x FTV_T0
#                     counts as -1; keeps a few large growths from dominating the MSE).
#                     loss = (1 - lambda) BCE + lambda T^2 BCE(teacher) + mu * MSE(r), mu = 0.5 (fixed). T1-T3 are
#                     used only as training targets (privileged information); at test time T0 + clinical only.
#                     With mu = 0 it reproduces the step-08 row d exactly (tested).
# Comparisons (comparisons.csv): E1 - a, E1 - d, E2 - a, E2 - d on the 15 outer-fold AUROC differences, rows a and d
#   read from the step-08 fold predictions; Nadeau-Bengio corrected resampled t-test; Holm correction over these FOUR
#   comparisons as one family (p_holm), fixed a priori. Descriptive, outside the family and unadjusted: E2 - e
#   (teacher + auxiliary task vs neither). E2 - d isolates the auxiliary task (same student, same teacher, same seeds).
# E5 (subtypes_fold.csv, subtypes_summary.csv): AUROC per subtype (HRposHER2neg, HER2pos = HR+/HER2+ and HR-/HER2+,
#   TripleNeg; cohort column `subtype`) of a, d, e, f, g (step 08) and E1, E2: per outer fold (NaN if one class) mean /
#   SD, and per repeat with the 5 folds pooled, mean / SD over repeats. Descriptive, no test. The subtype AUROC on the
#   step-06 test already exists (results/06_evaluate/<run>/subtypes.csv, every model, bootstrap CI): not recomputed.
# GPU noise floor: "mu = 0 reproduces d" is bitwise on CPU (tested); on GPU some cuDNN backward kernels are not
#   deterministic, so E2 - d also carries run-to-run noise. Measure it with a mu = 0 run of one fold (RUN_NAME=mu0,
#   EXTRA="--mu 0 --max-new-folds 1") and compare with step-08 rep 0 fold 0 row d.
# E5 caveats: patients with subtype "unknown" (none among the 982: HR / HER2 complete) are left out; the
#   repeat-level AUROC pools 5 differently fitted fold models; fold-level groups are small (NaN folds dropped,
#   n_defined reported). The FTV-reduction target mixes visits (config aux_last_visit_counts): patients without T3
#   are not missing at random (off study / progression); an ok visit with an empty mask has FTV 0 -> r = 1.
# Caveats (Methods): exploratory, after the main test results existed; the test labels of the predefined split are
#   pooled (step-08 exception); lambda / recipe come from the main analysis; teacher targets carry the CBMS-CNN
#   embedding leak for original-train patients (as 08); E1 kinetics use the 02d T0 masks (2 patients with an empty
#   central slice -> kin_nan_T0 = 1).
#
# Usage:
#     python scripts/08b_exploratory.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --masks $DATA_ROOT/t0_masks --kinetic results/04b_kinetic_features/v2clip/kinetic_features.csv \
#         --cv08 results/08_repeated_cv/main --device cuda --run-name main
# On rdlab: slurm/08b_exploratory.sbatch (resubmit the same RUN_NAME until "15/15 outer folds done"; the comparisons
#   need step 08 finished too).
# Outputs (results/08b_exploratory/<run_name>/): config.json, partition check, folds/rep<r>_fold<k>.csv (+ .json,
#   _seeds.csv), predictions.csv, fold_metrics.csv, summary.csv, comparisons.csv, subtypes_fold.csv,
#   subtypes_summary.csv

# %%
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.eval.metrics import corrected_resampled_ttest  # noqa: E402
from ispy2pcr.models.resnet import GRAY_MEAN, GRAY_STD, ResNet18Clin  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step08 = _load("step08", "08_repeated_cv.py")
step04, step05 = step08.step04, step08.step05
step05c = step05.step05c
CLIN = step04.CLIN
KIN0 = ["PE_T0", "LE_T0", "SER_T0"]
KIN0_FLAGS = ["kin_nan_T0", "ser_nan_T0"]
RED_CLIP = (-1.0, 1.0)
SUBTYPES = ["HRposHER2neg", "HER2pos", "TripleNeg"]
NEW = [("E1", "clinical_kin0"), ("E2", "student_aux")]
FROM08 = [("a", "clinical"), ("d", "student"), ("e", "student_l0"), ("f", "student_ctrl"), ("g", "teacher_full")]
FAMILY = [("E1", "a"), ("E1", "d"), ("E2", "a"), ("E2", "d")]      # Holm family (fixed a priori)
DESCRIPTIVE = [("E2", "e")]
CODE = ["08b_exploratory.py"] + step08.CODE
SAME = ["cohort", "tensors", "masks", "embeddings", "kinetic", "lambda_full", "mu", "partition_seeds", "folds",
        "inner_folds", "seeds", "recipe", "reg_epochs", "roi_size", "resnet_weights", "lr", "clin_lr", "batch_size",
        "c_grid", "pca_components", "ftv_eps", "temperature", "seed", "expected_visits", "allow_incomplete"]


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def holm(p):
    """Holm step-down adjusted p-values (same order as p)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


# %% [markdown]
# ## Data: step-08 table + T0 kinetics + FTV reduction target + subtype

# %%
def last_visit(df):
    """'T3', else 'T2', else 'T1' (latest visit with an FTV), '' if none."""
    last = pd.Series("", index=df.index)
    for v in ("T1", "T2", "T3"):            # later visits overwrite earlier ones
        last = last.where(df[f"FTV_{v}"].isna(), v)
    return last


def ftv_reduction_target(df):
    """r = 1 - FTV_last / FTV_T0 (last = T3, else T2, else T1), clipped to RED_CLIP; NaN if no later visit.
    An ok visit with an empty mask has FTV 0 -> r = 1."""
    last = pd.Series(np.nan, index=df.index)
    for v in ("T1", "T2", "T3"):
        last = last.where(df[f"FTV_{v}"].isna(), df[f"FTV_{v}"])
    return (1 - last / df.FTV_T0).clip(*RED_CLIP)


def load(args):
    df, emb_cols, problems = step08.load_all(args)
    kin = pd.read_csv(args.kinetic)
    need = ["pid"] + KIN0 + KIN0_FLAGS
    if set(need) - set(kin) or kin.pid.duplicated().any() or set(df.pid) - set(kin.pid):
        raise SystemExit(f"{args.kinetic}: needs {need}, one row per patient, every cohort patient (step 04b)")
    df = df.merge(kin[need], on="pid", validate="1:1")
    coh = pd.read_csv(args.cohort).set_index("pid")
    df["subtype"] = coh.subtype.reindex(df.pid).to_numpy()
    df["ftv_reduction"] = ftv_reduction_target(df)
    df["aux_last_visit"] = last_visit(df)
    return df, emb_cols, problems


# %% [markdown]
# ## E1: clinical + T0 kinetics LR

# %%
def kin0_model(seed):
    def imp(strategy):
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    pre = ColumnTransformer([("clin", imp("most_frequent"), ["menopause"]),
                             ("num", imp("median"), [c for c in CLIN if c != "menopause"]),
                             ("kin", imp("median"), KIN0), ("kinflags", "passthrough", KIN0_FLAGS)],
                            verbose_feature_names_out=False)
    return make_pipeline(pre, StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed))


# %% [markdown]
# ## E2: multimodal student with the auxiliary FTV-reduction head

# %%
class AuxStudent(nn.Module):
    """ResNet18Clin + aux_fc on the same dropped-out embedding. forward() = the pCR logit (step05.predict works);
    forward_aux() = (logit, predicted reduction). The aux head is created under a forked RNG so that, with mu = 0,
    training is bit-identical to step 05 / 08 (same initialisation, same dropout masks)."""

    def __init__(self, in_ch, n_clin, pretrained, dropout):
        super().__init__()
        self.base = ResNet18Clin(in_ch, n_clin, pretrained, dropout)
        self.net = self.base.net            # for step05c.frozen_modules
        with torch.random.fork_rng(devices=[]):
            self.aux_fc = nn.Linear(self.base.img_fc.in_features, 1)

    def forward_aux(self, x, clin):
        b = self.base
        h = b.drop(b.net((x - GRAY_MEAN) / GRAY_STD))
        return b.img_fc(h) + b.clin_fc(clin.to(h.dtype)), self.aux_fc(h)

    def forward(self, x, clin):
        return self.forward_aux(x, clin)[0]


def train_aux(lam, mu, seed, data, args, device):
    """step05.train_resnet (multimodal branch, recipe args.recipe, fixed schedule, last epoch) + mu * masked MSE.
    data = (x_tr, y_tr, pt_tr, win, offs, c_tr, r_tr) with r_tr NaN where masked. Returns (model, info)."""
    rc = step05c.RECIPES[args.recipe]
    epochs = args.base_epochs if rc["epochs"] is None else args.reg_epochs
    step05c.seed_all(seed)
    x_tr, y_tr, pt_tr, win, offs, c_tr, r_tr = data
    model = AuxStudent(x_tr.shape[1], c_tr.shape[1], args.resnet_weights == "imagenet", rc["dropout"])
    with torch.no_grad():
        model.base.clin_fc.weight.copy_(torch.tensor([args.clin_init_coef], dtype=torch.float32))
        model.base.img_fc.bias.fill_(args.clin_init_intercept)
        model.base.img_fc.weight.zero_()
    model.to(device)
    clin = list(model.base.clin_fc.parameters())
    rest = [q for n, q in model.named_parameters() if not n.startswith("base.clin_fc.")]
    opt = torch.optim.AdamW([dict(params=rest, lr=args.lr), dict(params=clin, lr=args.clin_lr)],
                            weight_decay=rc["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 0.01 + 0.99 * (1 + np.cos(np.pi * min(e, epochs) / epochs)) / 2)
    gen = torch.Generator().manual_seed(seed)
    y_lab = y_tr * (1 - rc["smoothing"]) + rc["smoothing"] / 2
    mask = ~torch.isnan(r_tr)
    r0 = torch.nan_to_num(r_tr, nan=0.0)
    frozen, bs, aux_sum, aux_n = step05c.frozen_modules(model), args.batch_size, 0.0, 0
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
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            xb = step05c.jitter_batch(win, offs, b, args.roi_size, rc["jitter"], rc["intensity"], False, gen)
            logit, aux = model.forward_aux(xb.to(device), c_tr[b].to(device))
            loss, _, _ = step05.distill_loss(logit.view(-1), y_lab[b].to(device), pt_tr[b].to(device), lam,
                                             args.temperature)
            if mu > 0:
                mb = mask[b].to(device)
                if mb.any():
                    mse = F.mse_loss(aux.view(-1)[mb], r0[b].to(device)[mb])
                    loss = loss + mu * mse
                    if epoch == epochs - 1:
                        aux_sum, aux_n = aux_sum + mse.item() * int(mb.sum()), aux_n + int(mb.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    for m in frozen:
        for prm in m.parameters():
            prm.requires_grad = True
    return model, dict(aux_train_mse_last_epoch=aux_sum / aux_n if aux_n else np.nan)


@torch.no_grad()
def predict_aux(model, x, clin, device, bs=64):
    model.eval()
    out = [model.forward_aux(x[i:i + bs].to(device), clin[i:i + bs].to(device))[1].view(-1).cpu()
           for i in range(0, len(x), bs)]
    return torch.cat(out).numpy()


# %%
def run_fold(df, tr_idx, te_idx, rep, k, emb_cols, arrays, args, device):
    t_start = time.time()
    tr, te = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = tr.pCR.astype(int).to_numpy(), te.pCR.astype(int).to_numpy()
    info = dict(rep=rep, fold=k, n_train=len(tr), n_test=len(te), n_pcr_train=int(y_tr.sum()),
                n_aux_train=int(tr.ftv_reduction.notna().sum()),
                aux_last_visit_train={v or "none": int(n) for v, n in tr.aux_last_visit.value_counts().items()})
    pred = te[["pid", "pCR", "subtype"]].assign(rep=rep, fold=k)
    # E1
    m = kin0_model(args.seed)
    C, _ = step04.choose_c(m, tr, args.c_grid, args.inner_folds, args.seed + 1)
    m.set_params(logisticregression__C=C).fit(tr, y_tr)
    pred["clinical_kin0"] = m.predict_proba(te)[:, 1]
    info.update(C_clinical_kin0=C, train_auroc_clinical_kin0=auc(y_tr, m.predict_proba(tr)[:, 1]),
                coef_clinical_kin0=dict(zip(m[:-1].get_feature_names_out(), m[-1].coef_[0].tolist())))
    # E2: full-teacher targets exactly as step 08
    p, cs = step08.teacher_targets("full", tr, emb_cols, args)
    target = step05.prior_shift(p, int(y_tr.sum()), int((y_tr == 0).sum()))
    info.update(inner_oof_auroc_full=auc(y_tr, p), inner_oof_C_full=cs)
    win, offs, x_all = arrays
    pre = step05.clinical_preprocessor().fit(tr[CLIN])
    c_tr, c_te = step05.clinical_tensor(pre, tr), step05.clinical_tensor(pre, te)
    lr0 = LogisticRegression(max_iter=5000).fit(c_tr.numpy(), y_tr)
    sargs = step08.student_args(args, [float(v) for v in lr0.coef_[0]], float(lr0.intercept_[0]))
    data = (x_all[tr_idx], torch.tensor(y_tr, dtype=torch.float32), torch.tensor(target, dtype=torch.float32),
            win[tr_idx], offs[tr_idx], c_tr, torch.tensor(tr.ftv_reduction.to_numpy(), dtype=torch.float32))
    ps, rs, seeds_rows = [], [], []
    r_te = te.ftv_reduction.to_numpy()
    ok = ~np.isnan(r_te)
    for s in args.seeds:
        model, extra = train_aux(args.lambda_full, args.mu, s, data, sargs, device)
        ps.append(step05.predict(model, x_all[te_idx], device, clin=c_te))
        rs.append(predict_aux(model, x_all[te_idx], c_te, device))
        p_tr = step05.predict(model, x_all[tr_idx], device, clin=c_tr)
        seeds_rows.append(dict(rep=rep, fold=k, seed=s, train_auroc=auc(y_tr, p_tr), test_auroc=auc(y_te, ps[-1]),
                               **extra))
    pred["student_aux"] = np.mean(ps, axis=0)
    pred["aux_reduction_pred"] = np.mean(rs, axis=0)
    r_hat = pred.aux_reduction_pred.to_numpy()
    info.update(n_aux_test=int(ok.sum()),
                aux_test_mse=float(np.mean((r_hat[ok] - r_te[ok]) ** 2)) if ok.any() else np.nan,
                aux_test_spearman=float(stats.spearmanr(r_hat[ok], r_te[ok])[0]) if ok.sum() > 2 else np.nan,
                t_total_s=time.time() - t_start)
    return pred, info, pd.DataFrame(seeds_rows)


# %%
BALANCED = ("a", "g", "E1")        # class_weight="balanced" LRs (50 % prior)


def summarise(P, n_tr, n_te, prior):
    """P: one row per patient x repeat with the columns of FROM08 + NEW. Fold / repeat metrics, comparisons, E5.
    prior[(rep, fold)] = (n_pcr_train, n_neg_train): brier_shifted of the balanced LRs (as step 08)."""
    models = FROM08 + NEW
    fm, sub = [], []
    for (rep, k), g in P.groupby(["rep", "fold"]):
        for mid, name in models:
            ps = step05.prior_shift(g[name], *prior[(rep, k)]) if mid in BALANCED else g[name]
            fm.append(dict(rep=rep, fold=k, id=mid, model=name, n=len(g), auroc=auc(g.pCR, g[name]),
                           brier=brier_score_loss(g.pCR, g[name]), brier_shifted=brier_score_loss(g.pCR, ps)))
            for s in SUBTYPES:
                h = g[g.subtype == s]
                sub.append(dict(level="fold", rep=rep, fold=k, id=mid, model=name, subtype=s, n=len(h),
                                n_pcr=int(h.pCR.sum()), auroc=auc(h.pCR, h[name]) if len(h) else np.nan))
    for rep, g in P.groupby("rep"):
        for mid, name in models:
            for s in SUBTYPES:
                h = g[g.subtype == s]
                sub.append(dict(level="repeat", rep=rep, fold=-1, id=mid, model=name, subtype=s, n=len(h),
                                n_pcr=int(h.pCR.sum()), auroc=auc(h.pCR, h[name]) if len(h) else np.nan))
    fm, sub = pd.DataFrame(fm), pd.DataFrame(sub)
    summ = fm.groupby(["id", "model"], sort=False).agg(
        n_folds=("fold", "size"), auroc_fold_mean=("auroc", "mean"), auroc_fold_sd=("auroc", "std"),
        brier_fold_mean=("brier", "mean"), brier_shifted_fold_mean=("brier_shifted", "mean")).reset_index()
    subs = sub.groupby(["level", "id", "model", "subtype"], sort=False).agg(
        n_units=("auroc", "size"), n_defined=("auroc", "count"), n_mean=("n", "mean"), n_pcr_mean=("n_pcr", "mean"),
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std")).reset_index()
    comp = []
    for family, pairs in (("holm", FAMILY), ("descriptive", DESCRIPTIVE)):
        for a, b in pairs:
            wa = fm[fm.id == a].set_index(["rep", "fold"]).auroc
            wb = fm[fm.id == b].set_index(["rep", "fold"]).auroc.reindex(wa.index)
            t = corrected_resampled_ttest((wa - wb).to_numpy(), n_tr, n_te)
            comp.append(dict(id_a=a, id_b=b, model_a=dict(models)[a], model_b=dict(models)[b], family=family,
                             auroc_a=wa.mean(), auroc_b=wb.mean(), diff_mean=t["mean"], diff_sd=t["sd"], t=t["t"],
                             df=t["J"] - 1, p=t["p"], ci_low=t["ci_low"], ci_high=t["ci_high"], n_folds=t["J"],
                             folds_a_better=int(((wa - wb) > 0).sum())))
    comp = pd.DataFrame(comp)
    fam = comp.family == "holm"
    comp["p_holm"] = np.nan
    comp.loc[fam, "p_holm"] = holm(comp.p[fam].to_numpy())
    return fm, summ, comp, sub, subs


def read08(cv08, plan):
    """Step-08 fold predictions of a, d, e, f, g (None while step 08 is unfinished)."""
    files = [os.path.join(cv08, "folds", f"rep{r}_fold{k}.csv") for r, k, _, _ in plan]
    if not all(os.path.exists(f) for f in files):
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--kinetic", required=True, help="step-04b kinetic_features.csv (E1: T0 columns)")
    ap.add_argument("--cv08", required=True, help="step-08 run: partition.csv (must match) and fold predictions")
    ap.add_argument("--embeddings", default=step04.EMBEDDINGS)
    ap.add_argument("--lambda-full", type=float, default=0.75, help="as the main analysis / step 08 (fixed)")
    ap.add_argument("--mu", type=float, default=0.5, help="weight of the auxiliary MSE (fixed a priori)")
    ap.add_argument("--partition-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--recipe", choices=["reg_short"], default="reg_short")
    ap.add_argument("--reg-epochs", type=int, default=12)
    ap.add_argument("--roi-size", type=int, default=128)
    ap.add_argument("--resnet-weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clin-lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--c-grid", type=float, nargs="+", default=step04.C_GRID)
    ap.add_argument("--pca-components", type=int, default=10)
    ap.add_argument("--ftv-eps", type=float, default=step04.FTV_EPS)
    ap.add_argument("--expected-visits", type=int, default=2225)
    ap.add_argument("--allow-incomplete", action="store_true", help="testing only")
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--max-new-folds", type=int, default=None, help="testing")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    t_job = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = step05.resolve_device(args.device)

    out = os.path.join(args.results, "08b_exploratory", args.run_name)
    folds_dir = os.path.join(out, "folds")
    df, emb_cols, problems = load(args)
    cfg08 = os.path.join(args.cv08, "config.json")
    if not os.path.exists(cfg08):
        raise SystemExit(f"{cfg08} missing: start step 08 first (same partitions)")
    with open(cfg08) as f:
        c08 = json.load(f)
    # every shared setting (paths are compared through their md5 below) must equal step 08's
    for key in [k for k in step08.SAME if hasattr(args, k) and k not in ("cohort", "tensors", "masks", "embeddings")]:
        if json.dumps(c08.get(key)) != json.dumps(getattr(args, key)):
            raise SystemExit(f"--{key.replace('_', '-')} differs from step 08 ({c08.get(key)}): same framework needed")
    cfg = dict({k: getattr(args, k) for k in SAME}, n=len(df), stream_problems=problems,
               n_aux_targets=int(df.ftv_reduction.notna().sum()), red_clip=list(RED_CLIP),
               aux_last_visit_counts={v or "none": int(n) for v, n in df.aux_last_visit.value_counts().items()},
               md5=dict(cohort=md5(args.cohort), index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        masks_index=md5(os.path.join(args.masks, "masks_index.csv")),
                        embeddings=md5(args.embeddings), kinetic=md5(args.kinetic),
                        **{f"code_{f}": md5(os.path.join(ROOT, "scripts", f)) for f in CODE}),
               holm_family=[f"{a}-{b}" for a, b in FAMILY],
               decided="2026-12-26, before any result (exploratory; main analysis untouched)")
    shared = [k for k in cfg["md5"] if k in c08.get("md5", {})]       # inputs + code of 08 / 04 / 05 / 05c
    bad = [k for k in shared if c08["md5"][k] != cfg["md5"][k]]
    if bad or not {"cohort", "index", "masks_index", "embeddings"} <= set(shared):
        raise SystemExit(f"inputs or code differ from the step-08 run (md5: {bad or 'missing entries'}): rows a / d of "
                         "step 08 would not be comparable")
    cfg_path = os.path.join(out, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        diff = [k for k in list(SAME) + ["md5"] if json.dumps(old.get(k)) != json.dumps(cfg.get(k))]
        if diff:
            raise SystemExit(f"{out} was started with other settings or inputs ({diff}): use another --run-name")
        print(f"resuming {out}")
    else:
        os.makedirs(folds_dir, exist_ok=True)
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

    plan = step08_plan(df, args)
    part08 = pd.read_csv(os.path.join(args.cv08, "partition.csv"))
    for r, k, _, b in plan:
        if set(part08[(part08.rep == r) & (part08.fold == k)].pid) != set(df.pid.iloc[b]):
            raise SystemExit(f"rep {r} fold {k} differs from {args.cv08}/partition.csv")
    todo = [p for p in plan if not os.path.exists(os.path.join(folds_dir, f"rep{p[0]}_fold{p[1]}.csv"))]
    print(f"{len(df)} patients, {cfg['n_aux_targets']} with an FTV-reduction target | {len(plan)} outer folds "
          f"(= step 08, checked), {len(plan) - len(todo)} already done | {device}", flush=True)
    lv = cfg["aux_last_visit_counts"]
    print("FTV-reduction target, last visit used: " + ", ".join(f"{v} {lv.get(v, 0)}" for v in ("T3", "T2", "T1"))
          + f", none (masked) {lv.get('none', 0)}; r clipped to [{RED_CLIP[0]:g}, {RED_CLIP[1]:g}]: "
          f"{int((df.ftv_reduction <= RED_CLIP[0]).sum())} at the lower bound, "
          f"{int((df.ftv_reduction >= RED_CLIP[1]).sum())} at 1 (FTV 0 at the last visit)", flush=True)
    arrays = step08.roi_arrays(df, args.roi_size) if todo else None
    durations = []
    for n_new, (r, k, a, b) in enumerate(todo):
        if args.max_new_folds is not None and n_new >= args.max_new_folds:
            break
        if args.time_budget_h and durations and (time.time() - t_job + max(durations)) / 3600 > args.time_budget_h:
            print(f"time budget: stopping before rep {r} fold {k}; resubmit with the same --run-name")
            break
        t0 = time.time()
        pred, info, seeds = run_fold(df, a, b, r, k, emb_cols, arrays, args, device)
        step08.save_fold(folds_dir, r, k, pred, info, seeds)
        durations.append(time.time() - t0)
        print(f"rep {r} fold {k}: E1 {auc(pred.pCR, pred.clinical_kin0):.3f}, E2 {auc(pred.pCR, pred.student_aux):.3f}"
              f", aux Spearman {info['aux_test_spearman']:.3f} ({durations[-1]:.0f} s)", flush=True)

    done = [p for p in plan if os.path.exists(os.path.join(folds_dir, f"rep{p[0]}_fold{p[1]}.csv"))]
    print(f"{len(done)}/{len(plan)} outer folds done")
    if len(done) < len(plan):
        return None
    P = pd.concat([pd.read_csv(os.path.join(folds_dir, f"rep{r}_fold{k}.csv")) for r, k, _, _ in plan],
                  ignore_index=True)
    P08 = read08(args.cv08, plan)
    if P08 is None:
        print(f"step 08 ({args.cv08}) not finished: comparisons and E5 wait for it (rerun this step afterwards)")
        return None
    P = P.merge(P08[["pid", "rep", "fold"] + [n for _, n in FROM08]], on=["pid", "rep", "fold"], validate="1:1")
    for r, g in P.groupby("rep"):
        if len(g) != len(df) or set(g.pid) != set(df.pid):
            raise SystemExit(f"repeat {r}: predictions do not cover every patient exactly once")
    infos = [json.load(open(os.path.join(folds_dir, f"rep{r}_fold{k}.json"))) for r, k, _, _ in plan]
    n_tr, n_te = float(np.mean([i["n_train"] for i in infos])), float(np.mean([i["n_test"] for i in infos]))
    prior = {(i["rep"], i["fold"]): (i["n_pcr_train"], i["n_train"] - i["n_pcr_train"]) for i in infos}
    fm, summ, comp, sub, subs = summarise(P, n_tr, n_te, prior)
    aux = pd.DataFrame(infos)[["rep", "fold", "n_aux_train", "n_aux_test", "aux_test_mse", "aux_test_spearman"]]
    P.to_csv(os.path.join(out, "predictions.csv"), index=False)
    fm.to_csv(os.path.join(out, "fold_metrics.csv"), index=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    comp.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    sub.to_csv(os.path.join(out, "subtypes_fold.csv"), index=False)
    subs.to_csv(os.path.join(out, "subtypes_summary.csv"), index=False)
    aux.to_csv(os.path.join(out, "aux_task.csv"), index=False)
    print("\nAUROC mean +/- SD over the 15 outer folds:")
    print(summ.round(3).to_string(index=False))
    print("\ncomparisons (Nadeau-Bengio; p_holm over E1-a, E1-d, E2-a, E2-d):")
    print(comp[["model_a", "model_b", "family", "diff_mean", "ci_low", "ci_high", "p", "p_holm", "folds_a_better"]]
          .round(4).to_string(index=False))
    print("\nE5, AUROC per subtype (repeat level, 5 folds pooled; mean over repeats):")
    print(subs[subs.level == "repeat"].pivot(index="model", columns="subtype", values="auroc_mean")
          .round(3).to_string())
    print(f"\nauxiliary task: test Spearman mean {aux.aux_test_spearman.mean():.3f} -> {out}")
    return summ, comp, subs


def step08_plan(df, args):
    from sklearn.model_selection import StratifiedKFold
    y = df.pCR.astype(int).to_numpy()
    return [(r, k, a, b) for r in args.partition_seeds
            for k, (a, b) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=r).split(df, y))]


if __name__ == "__main__":
    main()
