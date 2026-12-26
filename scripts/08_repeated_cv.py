# %% [markdown]
# # Step 8 — Complementary sensitivity analysis: repeated cross-validation on the 982 I-SPY2 patients
#
# Decided 2026-12-26 BEFORE seeing any result of it. Complements (does not replace) the main analysis on the
# predefined 784/99/99 split (steps 04-06). train + val + test are pooled (982 patients, test labels included: this
# step does not evaluate "on test"); 5 folds stratified by pCR x 3 repeats (partition seeds 0, 1, 2) = 15 outer folds.
# Nothing is selected here: recipe reg_short (05c), lambda = 0.75 for the student with the full teacher and 0.5 with
# the clinical_emb teacher (fixed by the main analysis), fixed schedule of 12 epochs, last epoch, no internal
# validation. Using ONLY the training part of each outer fold:
#   a  clinical       clinical LR (step-04 pipeline, class_weight balanced, C by inner CV log-loss)
#   b  clinical_emb   clinical + T0 CBMS embedding (PCA 10) LR, same protocol (also the control teacher)
#   g  teacher_full   full teacher (clinical + embedding + FTV T0-T3): uses T1-T3 at test -> upper bound
#   Teachers full and clinical_emb: nested CV as step 04 (each inner fold chooses its own C) -> inner out-of-fold
#   train probabilities = soft targets, prior-shifted to the outer-train pCR rate (as step 05, --teacher-prior shift).
#   e  student_l0     multimodal student (ResNet18 128-px T0 ROI + 6 clinical, ResNet18Clin, clinical head from a
#                     clinical LR on the outer-train part, clinical preprocessor fitted there), lambda = 0
#   d  student        same, distilled from the full teacher, lambda = 0.75
#   f  student_ctrl   same, distilled from the clinical_emb teacher (no T1-T3), lambda = 0.5
#   students: --seeds (0-4), ensemble = mean probability. The lambda = 0 student does not use a teacher: trained once.
# Predictions on the outer test part. Outputs: AUROC and Brier per outer fold and per repeat (the 5 folds of a repeat
# pooled), mean +/- SD; paired comparisons d-e, d-f, d-a, e-a (AUROC differences of the 15 folds) with the corrected
# resampled t-test of Nadeau & Bengio (2003) and its CI (ispy2pcr.eval.metrics.corrected_resampled_ttest).
# Resumable fold by fold: each finished outer fold is written atomically to folds/; a rerun with the same --run-name
# and settings skips them (another setting -> refused). --time-budget-h stops before a fold that would not finish.
# Caveats (Methods): (1) the CBMS CNN behind the T0 embedding was trained on the original train split, so for the
# outer-test patients of that split rows b and g (and the teacher targets) carry a label leak; a, d, e, f do not use
# the embedding at test time. (2) recipe and lambdas were chosen on the original val (99 of these patients): the CV is
# not independent of that selection. (3) a, b and g are balanced LRs (50 % prior): their Brier reflects that prior;
# students are at the outer-train prior; brier_shifted = their Brier after the step-05 prior shift to the outer-train
# pCR rate (nothing fitted). (4) train_resnet (step 05) computes the outer-test AUROC / BCE at every epoch: they are
# discarded and never used (fixed schedule, last epoch). (5) Designed after the step-06 test results existed: "decided
# before results" applies to step 08 only; it pools the test labels, so it is an explicit exception to "test is
# evaluated once" and NOTHING from it may feed back into lambda, recipe or teacher choice of the main analysis.
# (6) The four comparisons are not adjusted for multiplicity.
# Resume guard: settings, input md5s, md5 of this script and of steps 04 / 05 / 05c, and the pid -> fold partition
# (partition.csv) must be unchanged, else refused.
#
# Usage:
#     python scripts/08_repeated_cv.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --masks $DATA_ROOT/t0_masks --device cuda --run-name main --time-budget-h 5.5
# On rdlab: slurm/08_repeated_cv.sbatch (resubmit the same RUN_NAME until "15/15 outer folds done").
# Outputs (results/08_repeated_cv/<run_name>/):
#     config.json; folds/rep<r>_fold<k>.csv (pid, rep, fold, pCR, one column per model), folds/rep<r>_fold<k>.json
#     (sizes, C, inner OOF AUROC of the teachers, mean targets, clinical init, times), folds/rep<r>_fold<k>_seeds.csv
#     fold_metrics.csv (model x outer fold: AUROC, Brier), repeat_metrics.csv (model x repeat, pooled predictions),
#     summary.csv (model: mean +/- SD over folds and over repeats), comparisons.csv (Nadeau-Bengio), predictions.csv

# %%
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.eval.metrics import corrected_resampled_ttest  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step04 = _load("step04", "04_train_teacher.py")
step05 = _load("step05", "05_train_student.py")
step05c = step05.step05c
CLIN = step04.CLIN
MODELS = [("a", "clinical"), ("b", "clinical_emb"), ("d", "student"), ("e", "student_l0"), ("f", "student_ctrl"),
          ("g", "teacher_full")]
COMPARISONS = [("d", "e"), ("d", "f"), ("d", "a"), ("e", "a")]
BALANCED = ("a", "b", "g")      # class_weight="balanced" LRs (50 % prior)
CODE = ["08_repeated_cv.py", "04_train_teacher.py", "05_train_student.py", "05c_diagnose_recipe.py"]
# settings that must not change between resumed runs
SAME = ["cohort", "tensors", "masks", "embeddings", "lambda_full", "lambda_ctrl", "partition_seeds", "folds",
        "inner_folds", "seeds", "recipe", "reg_epochs", "roi_size", "resnet_weights", "lr", "clin_lr", "batch_size",
        "c_grid", "pca_components", "ftv_eps", "temperature", "seed", "expected_visits", "allow_incomplete"]


# %%
def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_all(args):
    """982 I-SPY2 patients WITH their labels (pooled CV): clinical, FTV features, T0 embedding, T0 path, ROI centre."""
    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val", "test"])].reset_index(drop=True)
    if coh.pid.duplicated().any() or coh.pCR.isna().any() or coh.tum_vol.isna().any():
        raise SystemExit("duplicated pids, missing pCR or missing tum_vol among the I-SPY2 patients")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    later = index[(index.status == "ok") & (index.source == "idc") & index.visit.isin(step04.LATER)]
    if not (later.ftv_ml >= 0).all() or later.duplicated(["pid", "visit"]).any():
        raise SystemExit("ok IDC visits without a valid ftv_ml, or duplicated pid-visit rows")
    problems, _ = step04.check_stream_complete(args.tensors, later, set(coh.pid), args.expected_visits,
                                               args.allow_incomplete)
    emb = pd.read_csv(args.embeddings)
    if set(emb.visit) != {"T0"} or set(coh.pid) - set(emb.pid):
        raise SystemExit(f"{args.embeddings}: T0 embeddings of every cohort patient needed")
    emb_cols = [c for c in emb if c.startswith("img_")]
    ftv = step04.ftv_features(coh, later, args.ftv_eps)
    df = (coh[["pid", "split", "pCR"] + CLIN].merge(ftv, on="pid", validate="1:1")
          .merge(emb[["pid"] + emb_cols], on="pid", validate="1:1")).copy()
    t0 = index[(index.visit == "T0") & (index.status == "ok") & (index.source == "breastdcedl")]
    df["path"] = [os.path.join(args.tensors, f"{p}_T0.npy") for p in df.pid]
    miss = sorted(set(df.pid) - set(t0.pid)) + [p for p, f in zip(df.pid, df.path) if not os.path.exists(f)]
    if miss:
        raise SystemExit(f"{len(miss)} patients without an ok BreastDCEDL T0 tensor, e.g. {miss[:3]}")
    df = step05.add_roi_centres(df, args.masks)
    return df, emb_cols, problems


def roi_arrays(df, size):
    """Raw ROI windows (N, 9, S, S) around the 02d centres (reg_short: no jitter -> margin 0) and the min-max eval
    inputs, built patient by patient (the 256-px tensors are never all in memory)."""
    win = []
    for i in range(len(df)):
        x = np.load(df.path.iloc[i]).astype(np.float32)
        w, _ = step05c.make_windows(x[None], None, df.iloc[[i]], size, False, 0)
        win.append(w[0])
    win = np.stack(win)
    x = torch.from_numpy(np.stack([step05c.minmax(w, False) for w in win]))
    return win, np.zeros((len(win), 2), int), x


def lr_fit_predict(fs, tr, te, emb_cols, args):
    """Step-04 protocol on the outer-train part: C by inner CV log-loss, fit on the whole part, predict te."""
    model = step04.make_model(emb_cols, args.pca_components, seed=args.seed, feature_set=fs)
    C, _ = step04.choose_c(model, tr, args.c_grid, args.inner_folds, args.seed + 1)
    model.set_params(logisticregression__C=C).fit(tr, tr.pCR.astype(int))
    return model.predict_proba(te)[:, 1], C


def teacher_targets(fs, tr, emb_cols, args):
    """Nested inner OOF probabilities on the outer-train part (each inner fold chooses its own C), as step 04."""
    model = step04.make_model(emb_cols, args.pca_components, seed=args.seed, feature_set=fs)
    p, _, folds = step04.oof_probabilities(model, tr, args.c_grid, args.inner_folds, args.seed)
    return p, folds.C.tolist()


def student_args(args, coef, intercept):
    """The step-05 train_resnet settings (05 defaults, multimodal, recipe reg_short)."""
    return SimpleNamespace(recipe=args.recipe, base_epochs=40, reg_epochs=args.reg_epochs,
                           resnet_weights=args.resnet_weights, lr=args.lr, clin_init="lr", clin_lr=args.clin_lr,
                           clin_init_coef=coef, clin_init_intercept=intercept, batch_size=args.batch_size,
                           roi_size=args.roi_size, temperature=args.temperature)


def run_fold(df, tr_idx, te_idx, rep, k, emb_cols, arrays, args, device):
    t_start = time.time()
    tr, te = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = tr.pCR.astype(int).to_numpy(), te.pCR.astype(int).to_numpy()
    info = dict(rep=rep, fold=k, n_train=len(tr), n_test=len(te), n_pcr_train=int(y_tr.sum()),
                n_pcr_test=int(y_te.sum()))
    pred = te[["pid", "pCR"]].assign(rep=rep, fold=k)
    # (1) clinical LR, clinical_emb LR, full teacher (upper bound): fitted on the outer-train part only
    for mid, fs in (("a", "clinical"), ("b", "clinical_emb"), ("g", "full")):
        pred[dict(MODELS)[mid]], info[f"C_{fs}"] = lr_fit_predict(fs, tr, te, emb_cols, args)
    # (2) soft targets: nested inner OOF of the teachers, prior-shifted to the outer-train pCR rate
    n_pos, n_neg = int(y_tr.sum()), int((y_tr == 0).sum())
    targets = {}
    for fs in ("full", "clinical_emb"):
        p, cs = teacher_targets(fs, tr, emb_cols, args)
        targets[fs] = step05.prior_shift(p, n_pos, n_neg)
        info.update({f"inner_oof_auroc_{fs}": roc_auc_score(y_tr, p), f"inner_oof_C_{fs}": cs,
                     f"target_mean_raw_{fs}": float(np.mean(p)), f"target_mean_used_{fs}": float(targets[fs].mean())})
    info["t_teachers_s"] = time.time() - t_start
    # (3) multimodal students
    win, offs, x_all = arrays
    pre = step05.clinical_preprocessor().fit(tr[CLIN])
    c_tr, c_te = step05.clinical_tensor(pre, tr), step05.clinical_tensor(pre, te)
    lr0 = LogisticRegression(max_iter=5000).fit(c_tr.numpy(), y_tr)     # outer-train only, its prior
    sargs = student_args(args, [float(v) for v in lr0.coef_[0]], float(lr0.intercept_[0]))
    info["clin_init_coef"], info["clin_init_intercept"] = sargs.clin_init_coef, sargs.clin_init_intercept
    x_tr, x_te = x_all[tr_idx], x_all[te_idx]
    seeds_rows = []
    for mid, lam, fs in (("e", 0.0, None), ("d", args.lambda_full, "full"), ("f", args.lambda_ctrl, "clinical_emb")):
        pt = torch.tensor(targets[fs] if fs else np.full(len(tr), 0.5), dtype=torch.float32)
        data = (x_tr, torch.tensor(y_tr, dtype=torch.float32), pt, x_te, y_te, win[tr_idx], offs[tr_idx], c_tr, c_te)
        ps = []
        for s in args.seeds:
            model, rows, _, _ = step05.train_resnet(lam, s, data, sargs, device)
            p = step05.predict(model, x_te, device, clin=c_te)
            ps.append(p)
            seeds_rows.append(te[["pid"]].assign(rep=rep, fold=k, model=dict(MODELS)[mid], lam=lam, seed=s,
                                                 p=p, train_auroc_last=rows[-1]["train_auroc"]))
        pred[dict(MODELS)[mid]] = np.mean(ps, axis=0)
    info["t_total_s"] = time.time() - t_start
    return pred, info, pd.concat(seeds_rows, ignore_index=True)


def save_fold(folds_dir, rep, k, pred, info, seeds):
    """Atomic: the .csv (the completion marker) is renamed last."""
    base = os.path.join(folds_dir, f"rep{rep}_fold{k}")

    def dump_json(f):
        with open(f, "w") as fh:
            json.dump(info, fh, indent=2)
    for suffix, write in (("_seeds.csv", lambda f: seeds.to_csv(f, index=False)), (".json", dump_json),
                          (".csv", lambda f: pred.to_csv(f, index=False))):
        tmp = base + suffix + ".tmp"
        write(tmp)
        os.replace(tmp, base + suffix)


# %%
def summarise(P, infos):
    """Per-fold and per-repeat (pooled) AUROC / Brier, mean +/- SD, Nadeau-Bengio comparisons."""
    names = dict(MODELS)
    fm, rm = [], []
    prior = {(i["rep"], i["fold"]): (i["n_pcr_train"], i["n_train"] - i["n_pcr_train"]) for i in infos}
    for (rep, k), g in P.groupby(["rep", "fold"]):
        for mid, name in MODELS:
            # balanced LRs (a, b, g): Brier also after the prior shift to the outer-train rate (nothing fitted)
            ps = step05.prior_shift(g[name], *prior[(rep, k)]) if mid in BALANCED else g[name]
            fm.append(dict(rep=rep, fold=k, id=mid, model=name, n=len(g), auroc=roc_auc_score(g.pCR, g[name]),
                           brier=brier_score_loss(g.pCR, g[name]), brier_shifted=brier_score_loss(g.pCR, ps)))
    for rep, g in P.groupby("rep"):
        for mid, name in MODELS:
            rm.append(dict(rep=rep, id=mid, model=name, n=len(g), auroc=roc_auc_score(g.pCR, g[name]),
                           brier=brier_score_loss(g.pCR, g[name])))
    fm, rm = pd.DataFrame(fm), pd.DataFrame(rm)
    summ = []
    for mid, name in MODELS:
        f, r = fm[fm.id == mid], rm[rm.id == mid]
        summ.append(dict(id=mid, model=name, uses_T1_T3=mid == "g", n_folds=len(f),
                         auroc_fold_mean=f.auroc.mean(), auroc_fold_sd=f.auroc.std(ddof=1),
                         brier_fold_mean=f.brier.mean(), brier_fold_sd=f.brier.std(ddof=1),
                         brier_shifted_fold_mean=f.brier_shifted.mean(),
                         auroc_repeat_mean=r.auroc.mean(), auroc_repeat_sd=r.auroc.std(ddof=1),
                         brier_repeat_mean=r.brier.mean(), brier_repeat_sd=r.brier.std(ddof=1)))
    n_tr = float(np.mean([i["n_train"] for i in infos]))
    n_te = float(np.mean([i["n_test"] for i in infos]))
    comp = []
    for a, b in COMPARISONS:
        wa = fm[fm.id == a].set_index(["rep", "fold"]).auroc
        wb = fm[fm.id == b].set_index(["rep", "fold"]).auroc.reindex(wa.index)
        t = corrected_resampled_ttest((wa - wb).to_numpy(), n_tr, n_te)
        comp.append(dict(id_a=a, id_b=b, model_a=names[a], model_b=names[b], auroc_a=wa.mean(), auroc_b=wb.mean(),
                         diff_mean=t["mean"], diff_sd=t["sd"], t=t["t"], df=t["J"] - 1, p=t["p"],
                         ci_low=t["ci_low"], ci_high=t["ci_high"], n_folds=t["J"], n_train_mean=n_tr,
                         n_test_mean=n_te, folds_a_better=int(((wa - wb) > 0).sum())))
    return fm, rm, pd.DataFrame(summ), pd.DataFrame(comp)


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True, help="tensors_index.csv, idc_manifest.csv, <pid>_T0.npy (02c)")
    ap.add_argument("--masks", required=True, help="02d folder (masks_index.csv: ROI centres)")
    ap.add_argument("--embeddings", default=step04.EMBEDDINGS, help="step-03 T0 embeddings (default %(default)s)")
    ap.add_argument("--lambda-full", type=float, default=0.75, help="fixed by the main analysis (do not tune)")
    ap.add_argument("--lambda-ctrl", type=float, default=0.5, help="fixed by the main analysis (do not tune)")
    ap.add_argument("--partition-seeds", type=int, nargs="+", default=[0, 1, 2], help="one repeat per seed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5, help="inner CV of the LRs (C, nested teacher OOF)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="student seeds (ensemble)")
    ap.add_argument("--recipe", choices=["reg_short"], default="reg_short", help="fixed (05c diag5)")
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
    ap.add_argument("--time-budget-h", type=float, default=None,
                    help="stop before an outer fold that would end after this many hours (resubmit to resume)")
    ap.add_argument("--max-new-folds", type=int, default=None, help="stop after this many new folds (testing)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="inner-CV seed of the LRs (as step 04)")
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

    out = os.path.join(args.results, "08_repeated_cv", args.run_name)
    folds_dir = os.path.join(out, "folds")
    cfg_path = os.path.join(out, "config.json")
    df, emb_cols, problems = load_all(args)
    cfg = dict({k: getattr(args, k) for k in SAME}, n=len(df), n_pcr=int(df.pCR.sum()), stream_problems=problems,
               md5=dict(cohort=md5(args.cohort), index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        masks_index=md5(os.path.join(args.masks, "masks_index.csv")),
                        embeddings=md5(args.embeddings),
                        **{f"code_{f}": md5(os.path.join(ROOT, "scripts", f)) for f in CODE}),
               decided="2026-12-26, before any result: no selection; lambdas / recipe from the main analysis")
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

    y = df.pCR.astype(int).to_numpy()
    plan = [(r, k, a, b) for r in args.partition_seeds
            for k, (a, b) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=r).split(df, y))]
    part = pd.concat([pd.DataFrame(dict(pid=df.pid.iloc[b].to_numpy(), rep=r, fold=k)) for r, k, _, b in plan])
    part = part.sort_values(["rep", "pid"]).reset_index(drop=True)
    part_path = os.path.join(out, "partition.csv")
    if os.path.exists(part_path):       # e.g. another scikit-learn version would give another partition
        old = pd.read_csv(part_path)
        if not old[["pid", "rep", "fold"]].equals(part[["pid", "rep", "fold"]]):
            raise SystemExit(f"{part_path}: the pid -> outer fold partition differs from the one of the started run")
    else:
        part.to_csv(part_path, index=False)
    todo = [p for p in plan if not os.path.exists(os.path.join(folds_dir, f"rep{p[0]}_fold{p[1]}.csv"))]
    print(f"{len(df)} patients ({int(y.sum())} pCR), {len(plan)} outer folds, {len(plan) - len(todo)} already done | "
          f"{device}", flush=True)
    if todo:
        t0 = time.time()
        arrays = roi_arrays(df, args.roi_size)
        print(f"ROIs {tuple(arrays[2].shape)} in {time.time() - t0:.0f} s", flush=True)
    durations = []
    for n_new, (r, k, a, b) in enumerate(todo):
        if args.max_new_folds is not None and n_new >= args.max_new_folds:
            break
        if args.time_budget_h and durations:
            if (time.time() - t_job + max(durations)) / 3600 > args.time_budget_h:
                print(f"time budget: stopping before rep {r} fold {k}; resubmit with the same --run-name to resume")
                break
        t0 = time.time()
        pred, info, seeds = run_fold(df, a, b, r, k, emb_cols, arrays, args, device)
        save_fold(folds_dir, r, k, pred, info, seeds)
        durations.append(time.time() - t0)
        print(f"rep {r} fold {k}: " + ", ".join(f"{m} {roc_auc_score(pred.pCR, pred[m]):.3f}" for _, m in MODELS)
              + f" ({durations[-1]:.0f} s)", flush=True)

    done = [p for p in plan if os.path.exists(os.path.join(folds_dir, f"rep{p[0]}_fold{p[1]}.csv"))]
    print(f"{len(done)}/{len(plan)} outer folds done")
    if len(done) < len(plan):
        return None
    P = pd.concat([pd.read_csv(os.path.join(folds_dir, f"rep{r}_fold{k}.csv")) for r, k, _, _ in plan],
                  ignore_index=True)
    infos = [json.load(open(os.path.join(folds_dir, f"rep{r}_fold{k}.json"))) for r, k, _, _ in plan]
    for r, g in P.groupby("rep"):           # every patient exactly once per repeat
        if len(g) != len(df) or set(g.pid) != set(df.pid):
            raise SystemExit(f"repeat {r}: predictions do not cover every patient exactly once")
    fm, rm, summ, comp = summarise(P, infos)
    P.to_csv(os.path.join(out, "predictions.csv"), index=False)
    fm.to_csv(os.path.join(out, "fold_metrics.csv"), index=False)
    rm.to_csv(os.path.join(out, "repeat_metrics.csv"), index=False)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    comp.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    print("\nAUROC / Brier, mean +/- SD over the outer folds (and over repeats, pooled predictions):")
    print(summ.round(3).to_string(index=False))
    print("\npaired comparisons, Nadeau-Bengio corrected resampled t-test (unadjusted):")
    print(comp[["model_a", "model_b", "diff_mean", "ci_low", "ci_high", "t", "p", "folds_a_better"]]
          .round(4).to_string(index=False))
    print(f"-> {out}")
    return summ, comp


if __name__ == "__main__":
    main()
