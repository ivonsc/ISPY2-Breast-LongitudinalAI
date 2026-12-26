# %% [markdown]
# # Step 9 — Bias / variance diagnosis (diagnosis only: no model of the main analysis changes)
#
# Decided 2026-12-26, before any result of it, and before the exploratory analysis. Three parts (--parts):
# (1) table: train AUROC (in-sample, and out-of-fold where it exists) vs val AUROC vs the step-08 mean, for
#     a clinical LR, b clinical_emb LR, g full teacher (step-04 run: OOF = its predictions.csv train rows, in-sample =
#     its teacher.joblib applied to the train patients, val = its predictions.csv val rows, checked to be reproduced),
#     d / e / f multimodal students and img the image-only student (step-05 runs: train in-sample = history.csv, last
#     epoch, eval mode, per seed -> mean / SD over seeds; there is no saved train prediction of the seed ensemble and
#     no OOF; val = predictions_ensemble.csv, the seed ensemble) and cnn the published CBMS CNN (in-sample train and
#     val computed here from weights.pt on the 256-px T0 tensors, as step 06; val must be 0.5592 +/- 0.002). Columns of
#     step 08 (results/08_repeated_cv/<run>): outer-test AUROC mean / SD over the 15 folds, train in-sample of the
#     students (cv08_train_insample_seed_mean: per-seed last-epoch train AUROC) and inner-OOF AUROC of the teachers
#     (b, g). Gaps: gap_train_insample_val for the LRs; for the students gap_seed = per-seed train - per-seed val
#     (history.csv), never per-seed train - ensemble val. curve100_*: repeat 0 at 100 % (ensemble, part 2). NO TEST
#     prediction or label of the predefined split is read (test rows are dropped on reading).
# (2) curves: learning curves in the step-08 framework, repeat 0 only (partition seed 0, the same 5 outer folds as
#     08, checked against its partition.csv when --cv08 is given): each outer-train part is subsampled to 25 / 50 /
#     75 / 100 % (stratified by pCR, nested subsets, fixed seed --subsample-seed per fold) and a (clinical LR), e
#     (multimodal student, lambda 0), d (multimodal student, full teacher refitted on the subsample with nested inner
#     OOF targets + prior shift, lambda 0.75) and img (image-only student, lambda --lambda-image, default 0) are
#     trained exactly as in step 08 (reg_short, 12 epochs, last epoch, --seeds ensemble). Reported: train AUROC
#     (in-sample on the subsample, seed ensemble, eval mode, no augmentation) and outer-test AUROC of the fold.
#     Resumable unit by unit (fold x fraction, atomic files); figure learning_curves.png.
# (3) capacity: clinical-model capacity sweep on the 15 step-08 outer folds (3 repeats): lr (= 08 row a: step-04
#     clinical pipeline, C by inner CV log-loss), lr_pairs (same preprocessing + all pairwise products of the 6
#     standardised clinical variables, standardised again, balanced LR, same C grid by inner CV) and hgb
#     (HistGradientBoostingClassifier on the raw 6 variables with native NaN handling, class_weight balanced, no early
#     stopping, learning rate 0.05, min_samples_leaf 20, grid max_depth {2, 3} x max_iter {50, 100, 200} by inner
#     5-fold CV log-loss). Train in-sample and outer-test AUROC / Brier per fold, mean / SD, Nadeau-Bengio corrected
#     t-test of lr_pairs - lr and hgb - lr (descriptive, unadjusted).
# Caveats: parts 2 and 3 pool the 982 patients as step 08 (test labels of the predefined split used: the step-08
#     exception; nothing here feeds back into the main analysis). Part 1 train in-sample of the students is per seed,
#     not of the ensemble (ensemble in-sample AUROC would be >= the seed mean). The rows b, g and the teacher targets
#     carry the CBMS-CNN embedding leak for the original-train patients (as in 08).
#
# Usage:
#     python scripts/09_bias_variance.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --masks $DATA_ROOT/t0_masks --teacher results/04_train_teacher/nested_cv \
#         --student results/05_train_student/mm_full --control results/05_train_student/mm_ctrl \
#         --student-image results/05_train_student/img10 --weights $DATA_ROOT/weights/weights.pt \
#         --cv08 results/08_repeated_cv/main --device cuda --run-name main
# On rdlab: slurm/09_bias_variance.sbatch (resubmit the same RUN_NAME until "20/20 learning-curve units done").
# Outputs (results/09_bias_variance/<run_name>/):
#     table.csv; capacity_fold_metrics.csv, capacity_summary.csv, capacity_comparisons.csv;
#     curves/fold<k>_frac<pct>.csv (+ _seeds.csv), learning_curves.csv (model x fold x fraction),
#     learning_curves_summary.csv (mean / SD over folds), learning_curves.png; config.json

# %%
import argparse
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
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.data.transformations import val_tf  # noqa: E402
from ispy2pcr.eval.metrics import corrected_resampled_ttest  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step08 = _load("step08", "08_repeated_cv.py")
step04, step05 = step08.step04, step08.step05
step03 = _load("step03", "03_extract_embeddings.py")
CLIN = step04.CLIN
PARTS = ["table", "capacity", "curves"]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
CURVE_MODELS = [("a", "clinical"), ("e", "student_l0"), ("d", "student"), ("img", "student_img")]
CAPACITY = ["lr", "lr_pairs", "hgb"]
HGB_GRID = [dict(max_depth=d, max_iter=n) for d in (2, 3) for n in (50, 100, 200)]
CBMS_VAL_AUROC = 0.5592
CODE = ["09_bias_variance.py"] + step08.CODE
SAME = ["cohort", "tensors", "masks", "embeddings", "lambda_full", "lambda_image", "fractions", "subsample_seed",
        "partition_seeds",
        "folds", "inner_folds", "seeds", "recipe", "reg_epochs", "roi_size", "resnet_weights", "lr", "clin_lr",
        "batch_size", "c_grid", "pca_components", "ftv_eps", "temperature", "seed", "expected_visits",
        "allow_incomplete"]


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def read_json(path):
    with open(path) as f:
        return json.load(f)


# %% [markdown]
# ## (1) Train vs val vs step 08

# %%
def teacher_rows(run, df):
    """a / b / g from the step-04 run: OOF and val from predictions.csv, in-sample from teacher.joblib."""
    rows = []
    labels = df.set_index("pid").pCR
    for mid, fs, name in (("a", "clinical", "clinical"), ("b", "clinical_emb", "clinical_emb"),
                          ("g", "full", "teacher_full")):
        d = os.path.join(run, fs)
        pr = pd.read_csv(os.path.join(d, "predictions.csv"))
        pr = pr[pr.split.isin(["train", "val"])]            # test rows never read further
        tr, va = pr[pr.split == "train"], pr[pr.split == "val"]
        model = joblib.load(os.path.join(d, "teacher.joblib"))
        X = df.set_index("pid")
        p_va = model.predict_proba(X.loc[va.pid].reset_index())[:, 1]
        if np.abs(p_va - va.p_teacher.to_numpy()).max() > 1e-6:
            raise SystemExit(f"{d}/teacher.joblib does not reproduce its val predictions: other cohort / features?")
        p_in = model.predict_proba(X.loc[tr.pid].reset_index())[:, 1]
        y_tr, y_va = labels[tr.pid].astype(int).to_numpy(), labels[va.pid].astype(int).to_numpy()
        rows.append(dict(id=mid, model=name, source=d, train_insample=auc(y_tr, p_in), train_insample_seed_sd=np.nan,
                         train_oof=auc(y_tr, tr.p_teacher), val=auc(y_va, va.p_teacher), val_seed_mean=np.nan,
                         n_seeds=np.nan, lam=np.nan))
    return rows


def student_row(mid, name, run, lam_key, labels):
    """Per-seed last-epoch train AUROC (history.csv, in-sample, eval mode) and the val AUROC of the seed ensemble."""
    cfg = read_json(os.path.join(run, "config.json"))
    if "selected_lambda" not in cfg:
        raise SystemExit(f"{run} has no selected_lambda: step 05 did not finish")
    lam = float(cfg["selected_lambda"]) if lam_key == "selected" else 0.0
    h = pd.read_csv(os.path.join(run, "history.csv"))
    h = h[np.isclose(h.lam, lam)]
    last = h.loc[h.groupby("seed").epoch.idxmax()]
    e = pd.read_csv(os.path.join(run, "predictions_ensemble.csv"))
    e = e[(e.split == "val") & np.isclose(e.lam, lam)]
    if h.empty or e.empty:
        raise SystemExit(f"{run}: no history / val ensemble predictions for lambda = {lam:g}")
    return dict(id=mid, model=name, source=run, train_insample=float(last.train_auroc.mean()),
                train_insample_seed_sd=float(last.train_auroc.std(ddof=1)) if len(last) > 1 else np.nan,
                train_oof=np.nan, val=auc(labels[e.pid].astype(int), e.p_student),
                val_seed_mean=float(last.val_auroc.mean()), n_seeds=len(last), lam=lam)


def cbms_row(weights, tensors, df, device):
    model = step03.load_cbms_cnn(weights, device)
    out = {}
    with torch.no_grad():
        for split in ("train", "val"):
            g = df[df.split == split]
            p = [float(torch.sigmoid(model(val_tf(torch.from_numpy(
                np.load(os.path.join(tensors, f"{pid}_T0.npy")).astype(np.float32)))[None].to(device))).item())
                 for pid in g.pid]
            out[split] = auc(g.pCR.astype(int), p)
    return dict(id="cnn", model="cnn_cbms", source=weights, train_insample=out["train"], train_insample_seed_sd=np.nan,
                train_oof=np.nan, val=out["val"], val_seed_mean=np.nan, n_seeds=np.nan, lam=np.nan,
                note=f"published val AUROC {CBMS_VAL_AUROC}" + (
                    "" if abs(out["val"] - CBMS_VAL_AUROC) <= 0.002 else " NOT REPRODUCED"))


def cv08_columns(run):
    """Per model of step 08: outer-test AUROC mean / SD over folds, student train in-sample, teacher inner OOF."""
    if not run or not os.path.exists(os.path.join(run, "summary.csv")):
        return {}
    s = pd.read_csv(os.path.join(run, "summary.csv")).set_index("id")
    cols = {mid: dict(cv08_test_mean=r.auroc_fold_mean, cv08_test_sd=r.auroc_fold_sd, cv08_n_folds=r.n_folds)
            for mid, r in s.iterrows()}
    fdir = os.path.join(run, "folds")
    seeds = [pd.read_csv(os.path.join(fdir, f)) for f in sorted(os.listdir(fdir)) if f.endswith("_seeds.csv")]
    if seeds:
        sd = pd.concat(seeds)
        for mid, name in step08.MODELS:
            g = sd[sd.model == name]
            if len(g):
                cols[mid]["cv08_train_insample_seed_mean"] = float(g.drop_duplicates(["rep", "fold", "seed"])
                                                         .train_auroc_last.mean())
    infos = [read_json(os.path.join(fdir, f)) for f in sorted(os.listdir(fdir)) if f.endswith(".json")]
    for mid, fs in (("b", "clinical_emb"), ("g", "full")):
        if infos and mid in cols:
            cols[mid]["cv08_train_oof"] = float(np.mean([i[f"inner_oof_auroc_{fs}"] for i in infos]))
    return cols


def build_table(df, args, device, curves_summary=None):
    labels = df.set_index("pid").pCR
    rows = []
    if args.teacher:
        rows += teacher_rows(args.teacher, df)
    if args.student:
        rows += [student_row("d", "student", args.student, "selected", labels),
                 student_row("e", "student_l0", args.student, "l0", labels)]
    if args.control:
        rows.append(student_row("f", "student_ctrl", args.control, "selected", labels))
    if args.student_image:
        rows.append(student_row("img", "student_img", args.student_image, "selected", labels))
    if args.weights:
        rows.append(cbms_row(args.weights, args.tensors, df[df.split.isin(["train", "val"])], device))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    cv = cv08_columns(args.cv08)
    for c in ("cv08_test_mean", "cv08_test_sd", "cv08_n_folds", "cv08_train_insample_seed_mean", "cv08_train_oof"):
        t[c] = [cv.get(m, {}).get(c, np.nan) for m in t.id]
    if curves_summary is not None:          # repeat 0 at 100 %: the only step-08-framework value of img
        full = curves_summary[np.isclose(curves_summary.fraction, 1.0)].set_index("id")
        t["curve100_rep0_test_mean"] = [full.test_auroc_mean.get(m, np.nan) for m in t.id]
        t["curve100_rep0_train_insample_ensemble"] = [full.train_auroc_mean.get(m, np.nan) for m in t.id]
    # students: train_insample is the per-seed mean (history.csv) -> compare it with the per-seed val mean (gap_seed);
    # gap_train_insample_val mixes per-seed train with the ensemble val (understates the gap): LRs only
    t["gap_train_insample_val"] = np.where(t.n_seeds.isna(), t.train_insample - t.val, np.nan)
    t["gap_seed"] = t.train_insample - t.val_seed_mean
    t["gap_train_oof_val"] = t.train_oof - t.val
    return t


# %% [markdown]
# ## (2) Learning curves (step-08 framework, repeat 0)

# %%
def stratified_subsample(y, frac, seed):
    """Indices (sorted) of a stratified subsample: the first round(frac * n_c) of a fixed permutation per class, so
    the subsets are nested across fractions."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        keep.append(idx[:int(round(frac * len(idx)))])
    return np.sort(np.concatenate(keep))


def train_students(specs, tr, te, tr_idx, te_idx, arrays, args, device, info, tag):
    """specs: (id, name, lam, targets or None, multimodal); seed ensembles exactly as step 08 run_fold."""
    win, offs, x_all = arrays
    y_tr, y_te = tr.pCR.astype(int).to_numpy(), te.pCR.astype(int).to_numpy()
    pre = step05.clinical_preprocessor().fit(tr[CLIN])
    c_tr, c_te = step05.clinical_tensor(pre, tr), step05.clinical_tensor(pre, te)
    lr0 = LogisticRegression(max_iter=5000).fit(c_tr.numpy(), y_tr)
    sargs = step08.student_args(args, [float(v) for v in lr0.coef_[0]], float(lr0.intercept_[0]))
    x_tr, x_te = x_all[tr_idx], x_all[te_idx]
    out, seeds_rows = {}, []
    for mid, name, lam, targets, multimodal in specs:
        pt = torch.tensor(targets if targets is not None else np.full(len(tr), 0.5), dtype=torch.float32)
        ctr, cte = (c_tr, c_te) if multimodal else (None, None)
        data = (x_tr, torch.tensor(y_tr, dtype=torch.float32), pt, x_te, y_te, win[tr_idx], offs[tr_idx], ctr, cte)
        p_te, p_tr = [], []
        for s in args.seeds:
            model, rows, _, _ = step05.train_resnet(lam, s, data, sargs, device)
            p_te.append(step05.predict(model, x_te, device, clin=cte))
            p_tr.append(step05.predict(model, x_tr, device, clin=ctr))
            seeds_rows.append(dict(**tag, id=mid, model=name, lam=lam, seed=s, train_auroc=auc(y_tr, p_tr[-1]),
                                   test_auroc=auc(y_te, p_te[-1])))
        out[mid] = (np.mean(p_tr, axis=0), np.mean(p_te, axis=0), lam)
    return out, seeds_rows


def curve_unit(df, tr_idx, te_idx, k, frac, emb_cols, arrays, args, device):
    y = df.pCR.astype(int).to_numpy()
    sub = tr_idx[stratified_subsample(y[tr_idx], frac, [args.subsample_seed, k])]
    tr, te = df.iloc[sub].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y[sub], y[te_idx]
    tag = dict(rep=0, fold=k, fraction=frac)
    base = dict(**tag, n_train=len(sub), n_pcr_train=int(y_tr.sum()), n_test=len(te_idx))
    rows = []
    model = step04.make_model(emb_cols, args.pca_components, seed=args.seed, feature_set="clinical")
    C, _ = step04.choose_c(model, tr, args.c_grid, args.inner_folds, args.seed + 1)
    model.set_params(logisticregression__C=C).fit(tr, y_tr)
    rows.append(dict(**base, id="a", model="clinical", lam=np.nan, C=C,
                     train_auroc=auc(y_tr, model.predict_proba(tr)[:, 1]),
                     test_auroc=auc(y_te, model.predict_proba(te)[:, 1])))
    p, _ = step08.teacher_targets("full", tr, emb_cols, args)
    target = step05.prior_shift(p, int(y_tr.sum()), int((y_tr == 0).sum()))
    specs = [("e", "student_l0", 0.0, None, True), ("d", "student", args.lambda_full, target, True),
             ("img", "student_img", args.lambda_image, target if args.lambda_image > 0 else None, False)]
    out, seeds_rows = train_students(specs, tr, te, sub, te_idx, arrays, args, device, None, tag)
    for mid, name, *_ in specs:
        p_tr, p_te, lam = out[mid]
        rows.append(dict(**base, id=mid, model=name, lam=lam, C=np.nan, train_auroc=auc(y_tr, p_tr),
                         test_auroc=auc(y_te, p_te),
                         **({"teacher_inner_oof_auroc": auc(y_tr, p)} if mid == "d" else {})))
    return pd.DataFrame(rows), pd.DataFrame(seeds_rows)


def atomic_csv(frame, path):
    tmp = path + ".tmp"
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def summarise_curves(L):
    g = L.groupby(["id", "model", "fraction"], sort=False)
    s = g.agg(n_folds=("fold", "size"), n_train_mean=("n_train", "mean"), train_auroc_mean=("train_auroc", "mean"),
              train_auroc_sd=("train_auroc", "std"), test_auroc_mean=("test_auroc", "mean"),
              test_auroc_sd=("test_auroc", "std")).reset_index()
    s["gap_mean"] = s.train_auroc_mean - s.test_auroc_mean
    return s


def plot_curves(s, path):
    """Small multiples (one panel per model), train vs fold-test AUROC, mean +/- SD over the 5 folds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"train": "#257de0", "test": "#f47230"}          # dataviz default categorical slots 1-2 (validated)
    ink, ink2 = "#191919", "#666666"
    ids = [m for m, _ in CURVE_MODELS if m in set(s.id)]
    titles = dict(a="(a) clinical LR", e="(e) multimodal student, λ = 0", d="(d) multimodal student, full teacher",
                  img="image-only student")
    fig, axes = plt.subplots(1, len(ids), figsize=(3.4 * len(ids), 3.4), sharey=True, squeeze=False)
    for ax, mid in zip(axes[0], ids):
        g = s[s.id == mid].sort_values("fraction")
        x = 100 * g.fraction.to_numpy()
        for kind, label in (("train", "train (in-sample)"), ("test", "outer-test fold")):
            m, sd = g[f"{kind}_auroc_mean"].to_numpy(), g[f"{kind}_auroc_sd"].fillna(0).to_numpy()
            ax.fill_between(x, m - sd, m + sd, color=colours[kind], alpha=0.15, linewidth=0)
            ax.plot(x, m, color=colours[kind], linewidth=2, marker="o", markersize=5, label=label)
            ax.annotate(f"{m[-1]:.2f}", (x[-1], m[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=ink)
        ax.axhline(0.5, color=ink2, linewidth=0.8, linestyle=":")
        ax.set_title(titles.get(mid, mid), fontsize=9, color=ink)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlim(18, 112)
        ax.set_xlabel("% of the outer-train part", fontsize=8, color=ink2)
        ax.tick_params(labelsize=8, colors=ink2)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("AUROC (mean ± SD, 5 folds)", fontsize=8, color=ink2)
    axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Learning curves, step-08 repeat 0", fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# %% [markdown]
# ## (3) Clinical-model capacity

# %%
def pairs_model(seed):
    """Step-04 clinical preprocessing, then all pairwise products of the standardised variables, balanced LR."""
    base = step04.make_model([], 0, seed=seed, feature_set="clinical")
    return make_pipeline(base[0], StandardScaler(),
                         PolynomialFeatures(2, interaction_only=True, include_bias=False), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed))


def choose_params(est, grid, data, folds, seed):
    """Inner stratified CV log-loss on `data` (as step04.choose_c), first minimum of the grid order."""
    y = data.pCR.astype(int).to_numpy()
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(data, y))
    best, best_loss = None, np.inf
    for params in grid:
        m = clone(est).set_params(**params)
        loss = np.mean([log_loss(y[b], m.fit(data[CLIN].iloc[a], y[a]).predict_proba(data[CLIN].iloc[b])[:, 1],
                                 labels=[0, 1]) for a, b in splits])
        if loss < best_loss - 1e-12:
            best, best_loss = params, loss
    return best


def capacity_fold(tr, te, args):
    y_tr, y_te = tr.pCR.astype(int).to_numpy(), te.pCR.astype(int).to_numpy()
    out = []
    lr = step04.make_model([], 0, seed=args.seed, feature_set="clinical")
    C, _ = step04.choose_c(lr, tr, args.c_grid, args.inner_folds, args.seed + 1)
    pr = pairs_model(args.seed)
    Cp, _ = step04.choose_c(pr, tr, args.c_grid, args.inner_folds, args.seed + 1)
    hgb = HistGradientBoostingClassifier(learning_rate=0.05, min_samples_leaf=20, early_stopping=False,
                                         class_weight="balanced", random_state=args.seed)
    hp = choose_params(hgb, HGB_GRID, tr, args.inner_folds, args.seed + 1)
    for name, m, X, params in (("lr", lr.set_params(logisticregression__C=C), None, dict(C=C)),
                               ("lr_pairs", pr.set_params(logisticregression__C=Cp), None, dict(C=Cp)),
                               ("hgb", hgb.set_params(**hp), CLIN, hp)):
        Xtr, Xte = (tr, te) if X is None else (tr[X], te[X])
        m.fit(Xtr, y_tr)
        p_tr, p_te = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]
        out.append(dict(model=name, params=json.dumps(params), train_auroc=auc(y_tr, p_tr), test_auroc=auc(y_te, p_te),
                        test_brier=brier_score_loss(y_te, p_te)))
    return out


def run_capacity(df, plan, args):
    rows = []
    for r, k, a, b in plan:
        tr, te = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
        for row in capacity_fold(tr, te, args):
            rows.append(dict(rep=r, fold=k, n_train=len(a), n_test=len(b), **row))
    fm = pd.DataFrame(rows)
    summ = fm.groupby("model", sort=False).agg(
        n_folds=("fold", "size"), train_auroc_mean=("train_auroc", "mean"), train_auroc_sd=("train_auroc", "std"),
        test_auroc_mean=("test_auroc", "mean"), test_auroc_sd=("test_auroc", "std"),
        test_brier_mean=("test_brier", "mean")).reset_index()
    summ["gap_mean"] = summ.train_auroc_mean - summ.test_auroc_mean
    n_tr, n_te = float(fm.n_train.mean()), float(fm.n_test.mean())
    base = fm[fm.model == "lr"].set_index(["rep", "fold"]).test_auroc
    comp = []
    for name in ("lr_pairs", "hgb"):
        w = fm[fm.model == name].set_index(["rep", "fold"]).test_auroc.reindex(base.index)
        t = corrected_resampled_ttest((w - base).to_numpy(), n_tr, n_te)
        comp.append(dict(model_a=name, model_b="lr", diff_mean=t["mean"], diff_sd=t["sd"], t=t["t"], df=t["J"] - 1,
                         p=t["p"], ci_low=t["ci_low"], ci_high=t["ci_high"], n_folds=t["J"],
                         folds_a_better=int(((w - base) > 0).sum())))
    return fm, summ, pd.DataFrame(comp)


# %%
def make_plan(df, seeds, folds):
    y = df.pCR.astype(int).to_numpy()
    return [(r, k, a, b) for r in seeds
            for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=r).split(df, y))]


def check_partition(df, plan, cv08):
    """The pid -> fold assignment must equal the one step 08 stored (same code, same data order)."""
    path = os.path.join(cv08, "partition.csv") if cv08 else None
    if not path or not os.path.exists(path):
        return False
    old = pd.read_csv(path)
    for r, k, _, b in plan:
        o = old[(old.rep == r) & (old.fold == k)].pid
        if set(o) != set(df.pid.iloc[b]):
            raise SystemExit(f"{path}: rep {r} fold {k} differs from this partition (other data or scikit-learn?)")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--embeddings", default=step04.EMBEDDINGS)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    ap.add_argument("--teacher", help="step-04 nested-CV run (rows a, b, g of the table)")
    ap.add_argument("--student", help="step-05 multimodal run, full teacher (rows d, e)")
    ap.add_argument("--control", help="step-05 multimodal run, clinical_emb teacher (row f)")
    ap.add_argument("--student-image", help="step-05 image-only run (row img)")
    ap.add_argument("--weights", help="CBMS CNN state_dict weights.pt (row cnn)")
    ap.add_argument("--cv08", help="step-08 run (its columns of the table; partition check)")
    ap.add_argument("--lambda-full", type=float, default=0.75, help="as step 08 (do not tune)")
    ap.add_argument("--lambda-image", type=float, default=0.0, help="image-only student of the curves")
    ap.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS)
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--partition-seeds", type=int, nargs="+", default=[0, 1, 2], help="capacity part (as 08)")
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
    ap.add_argument("--max-new-units", type=int, default=None, help="testing")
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
    out = os.path.join(args.results, "09_bias_variance", args.run_name)
    cdir = os.path.join(out, "curves")
    os.makedirs(cdir, exist_ok=True)
    df, emb_cols, _ = step08.load_all(args)

    cfg = dict({k: getattr(args, k) for k in SAME},
               md5=dict(cohort=md5(args.cohort), index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        masks_index=md5(os.path.join(args.masks, "masks_index.csv")), embeddings=md5(args.embeddings),
                        **{f"code_{f}": md5(os.path.join(ROOT, "scripts", f)) for f in CODE}),
               decided="2026-12-26, before any result: diagnosis only, no model of the main analysis changes")
    cfg_path = os.path.join(out, "config.json")
    if os.path.exists(cfg_path):
        old = read_json(cfg_path)
        diff = [k for k in list(SAME) + ["md5"] if json.dumps(old.get(k)) != json.dumps(cfg.get(k))]
        if diff:
            raise SystemExit(f"{out} was started with other settings or inputs ({diff}): use another --run-name")
    cfg["runs"] = dict(teacher=args.teacher, student=args.student, control=args.control,
                       student_image=args.student_image, weights=args.weights, cv08=args.cv08)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    plan = make_plan(df, args.partition_seeds, args.folds)
    plan0 = [p for p in plan if p[0] == 0] or make_plan(df, [0], args.folds)
    checked = check_partition(df, plan, args.cv08)
    print(f"{len(df)} patients ({int(df.pCR.sum())} pCR) | {device} | partition "
          f"{'= step 08 (checked)' if checked else 'not checked against step 08 (no --cv08 partition.csv)'}", flush=True)

    if "capacity" in args.parts and os.path.exists(os.path.join(out, "capacity_comparisons.csv")):
        print("capacity part already done (same settings, config.json): kept")
    elif "capacity" in args.parts:
        fm, summ, comp = run_capacity(df, plan, args)
        fm.to_csv(os.path.join(out, "capacity_fold_metrics.csv"), index=False)
        summ.to_csv(os.path.join(out, "capacity_summary.csv"), index=False)
        comp.to_csv(os.path.join(out, "capacity_comparisons.csv"), index=False)
        print("\nclinical capacity (15 outer folds):")
        print(summ.round(3).to_string(index=False))
        print(comp[["model_a", "model_b", "diff_mean", "ci_low", "ci_high", "p", "folds_a_better"]]
              .round(4).to_string(index=False), flush=True)

    curves_summary = None
    if "curves" in args.parts:
        units = [(k, a, b, f) for _, k, a, b in plan0 for f in args.fractions]
        name = lambda k, f: os.path.join(cdir, f"fold{k}_frac{int(round(100 * f))}")  # noqa: E731
        todo = [u for u in units if not os.path.exists(name(u[0], u[3]) + ".csv")]
        print(f"\nlearning curves: {len(units)} units, {len(units) - len(todo)} already done", flush=True)
        arrays = step08.roi_arrays(df, args.roi_size) if todo else None
        durations = []
        for n_new, (k, a, b, f) in enumerate(todo):
            if args.max_new_units is not None and n_new >= args.max_new_units:
                break
            if args.time_budget_h and durations and \
                    (time.time() - t_job + max(durations)) / 3600 > args.time_budget_h:
                print(f"time budget: stopping before fold {k} fraction {f}; resubmit with the same --run-name")
                break
            t0 = time.time()
            rows, seeds = curve_unit(df, a, b, k, f, emb_cols, arrays, args, device)
            atomic_csv(seeds, name(k, f) + "_seeds.csv")
            atomic_csv(rows, name(k, f) + ".csv")
            durations.append(time.time() - t0)
            print(f"fold {k} {100 * f:.0f} %: " + ", ".join(
                f"{r.model} {r.train_auroc:.3f}/{r.test_auroc:.3f}" for r in rows.itertuples())
                + f" (train/test, {durations[-1]:.0f} s)", flush=True)
        done = [u for u in units if os.path.exists(name(u[0], u[3]) + ".csv")]
        print(f"{len(done)}/{len(units)} learning-curve units done")
        if len(done) == len(units):
            L = pd.concat([pd.read_csv(name(k, f) + ".csv") for k, _, _, f in units], ignore_index=True)
            curves_summary = summarise_curves(L)
            L.to_csv(os.path.join(out, "learning_curves.csv"), index=False)
            curves_summary.to_csv(os.path.join(out, "learning_curves_summary.csv"), index=False)
            plot_curves(curves_summary, os.path.join(out, "learning_curves.png"))
            print(curves_summary.round(3).to_string(index=False))
    elif os.path.exists(os.path.join(out, "learning_curves_summary.csv")):
        curves_summary = pd.read_csv(os.path.join(out, "learning_curves_summary.csv"))

    table = None
    if "table" in args.parts:
        table = build_table(df, args, device, curves_summary)
        table.to_csv(os.path.join(out, "table.csv"), index=False)
        print("\ntrain vs val vs step 08 (AUROC):")
        show = [c for c in ("id", "train_insample", "train_oof", "val", "val_seed_mean", "cv08_test_mean",
                            "cv08_train_insample_seed_mean", "curve100_rep0_test_mean", "gap_train_insample_val",
                            "gap_seed") if c in table]
        print(table[show].round(3).to_string(index=False) if len(table) else "(no run given)")
    print(f"-> {out}")
    return table, curves_summary


if __name__ == "__main__":
    main()
