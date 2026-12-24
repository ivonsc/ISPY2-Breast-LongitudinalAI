# %% [markdown]
# # Step 5b — Cross-fitted student probabilities on train (PREPARED, NOT RUN; not used by step 06)
#
# Decided 2026-12-24: step 06 fuses the clinical LR and the CNNs with a parameter-free mean of logits (main) and a
# second-level LR fitted on val (sensitivity), so it needs no train probability of any CNN. This script is kept
# ready in case GPU time allows a stacking fusion fitted on train: it gives out-of-fold (OOF) train probabilities
# for the students of a step-05 run, which the step-05 models (trained on all of train) cannot give.
#
# For every lambda (default: the selected one and 0) and every seed of the step-05 run, train is split into
# --folds stratified folds; a student is trained on the other folds with EXACTLY the step-05 settings (read from its
# config.json: recipe, teacher, prior shift, temperature), early-stopped on the official val split as in step 05, and
# predicts its held-out fold. lambda is NOT re-chosen. Val/test probabilities for a stacking model would still come
# from the step-05 models (standard cross-fitting). The lambda = 0 OOF probabilities are the CBMS-recipe counterpart
# for the published CBMS CNN (whose own train probabilities are in-sample).
# Caveat (lambda > 0): the soft targets are the step-04 OOF teacher probabilities, whose teacher LRs were fitted on
# folds that include the patients 05b holds out, and the prior shift uses the whole train split; held-out labels
# thus reach the fold student through the targets, so lambda > 0 is NOT strictly out-of-fold (lambda = 0 is).
# Refit the teacher inside each 05b fold before using these probabilities for a train-fitted stacking. Cost: folds x lambdas x seeds CNNs
# (5 x 2 x 5 = 50 by default, ~2x step 05).
#
# Usage:
#     python scripts/05b_crossfit_student.py --student-run results/05_train_student/main --device cuda --run-name main
# Outputs (results/05b_crossfit_student/<run_name>/, an existing folder is refused):
#     oof_train.csv            pid, fold, lam, seed, p_student (each train patient once per lam x seed)
#     oof_train_ensemble.csv   pid, fold, lam, p_student (mean over seeds)
#     runs.csv                 lam, seed, fold, best_epoch, best_val_auroc, epochs_run; config.json

# %%
import argparse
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
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_spec = importlib.util.spec_from_file_location("step05", os.path.join(ROOT, "scripts", "05_train_student.py"))
step05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step05)

INHERITED = ["cohort", "tensors", "teacher", "teacher_feature_set", "t0_source", "temperature", "teacher_prior",
             "init", "weights", "lr", "batch_size", "max_epochs", "patience", "lr_patience", "min_delta",
             "stop_metric", "min_epochs"]
OLD_DEFAULTS = dict(stop_metric="auroc", min_epochs=0)      # step-05 runs made before these options existed


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-run", required=True, help="step-05 run folder (its config.json gives every setting)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=None, help="default: the selected lambda and 0")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the seeds of the step-05 run")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="seed of the fold split")
    args = ap.parse_args(argv)

    with open(os.path.join(args.student_run, "config.json")) as f:
        scfg = json.load(f)
    if "selected_lambda" not in scfg:
        raise SystemExit(f"{args.student_run} has no selected_lambda: step 05 did not finish")
    if scfg.get("arch", "cbmscnn") != "cbmscnn":
        raise SystemExit("05b supports only --arch cbmscnn step-05 runs (the ResNet18 student is not cross-fitted)")
    ns = SimpleNamespace(**{k: scfg[k] if k in scfg else OLD_DEFAULTS[k] for k in INHERITED})
    lambdas = args.lambdas or sorted({float(scfg["selected_lambda"]), 0.0})
    seeds = args.seeds or scfg["seeds"]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = step05.resolve_device(args.device)

    out = os.path.join(args.results, "05b_crossfit_student", args.run_name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: use another --run-name")
    os.makedirs(out)

    df, _, tpath = step05.load_data(ns)
    if step05.md5(tpath) != scfg["md5"]["teacher_targets"]:
        raise SystemExit(f"{tpath} changed after the step-05 run (md5): not the same teacher")
    train, val = (df[df.split == s].reset_index(drop=True) for s in ("train", "val"))
    n_pos, n_neg = int(train.pCR.sum()), int((train.pCR == 0).sum())
    if ns.teacher_prior == "shift":             # same targets as step 05 (shift from the whole train split)
        train["p_teacher"] = step05.prior_shift(train.p_teacher, n_pos, n_neg)
    x_tr, x_val = step05.load_tensors(train.path), step05.load_tensors(val.path)
    y_tr = torch.tensor(train.pCR.to_numpy(np.float32))
    pt_tr = torch.tensor(train.p_teacher.to_numpy(np.float32))
    y_val = val.pCR.astype(int).to_numpy()
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(train, train.pCR))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(vars(args), lambdas_used=lambdas, seeds_used=seeds, inherited=vars(ns),
                       device_used=str(device), torch=torch.__version__), f, indent=2)

    oof, runs = [], []
    for lam in lambdas:
        for seed in seeds:
            for k, (a, b) in enumerate(folds):
                t0 = time.time()
                ia, ib = torch.as_tensor(a), torch.as_tensor(b)
                data = (x_tr[ia], y_tr[ia], pt_tr[ia], x_val, y_val)
                model, rows, ep, auc = step05.train_one(lam, seed, data, ns, device)
                oof.append(pd.DataFrame(dict(pid=train.pid.iloc[b].to_numpy(), fold=k, lam=lam, seed=seed,
                                             p_student=step05.predict(model, x_tr[ib], device))))
                runs.append(dict(lam=lam, seed=seed, fold=k, best_epoch=ep, best_val_auroc=auc, epochs_run=len(rows)))
                print(f"lambda {lam:g} seed {seed} fold {k}: best epoch {ep}, val AUROC {auc:.3f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
                pd.DataFrame(runs).to_csv(os.path.join(out, "runs.csv"), index=False)     # partial progress
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(os.path.join(out, "oof_train.csv"), index=False)
    oof.groupby(["pid", "fold", "lam"], as_index=False).p_student.mean().to_csv(
        os.path.join(out, "oof_train_ensemble.csv"), index=False)
    print(f"-> {out}")
    return oof


if __name__ == "__main__":
    main()
