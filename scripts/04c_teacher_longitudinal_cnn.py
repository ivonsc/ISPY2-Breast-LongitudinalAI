# %% [markdown]
# # Step 4c — Teacher v2: longitudinal CNN over T0–T3 (+ clinical, FTV, kinetics), out-of-fold train probabilities
#
# Image branch: one ResNet18 (ImageNet, 9 channels, as the student) SHARED by the visits T0–T3. Per visit, a 128-px
# ROI (--roi-size) centred on the tumour of THAT visit (T0: 02d centroid; T1–T3: 02e mask centroid, VOI centre or image
# centre), after resampling T1–T3 in-plane to the spacing of the patient's T0 (bilinear + antialias; T0 untouched:
# BreastDCEDL crop, metadata xy_spacing with the 4 SPACING_FIX corrections), per-channel min-max on the window
# (padding with the channel minimum if the window leaves the image). A visit without a tensor is absent (mask);
# visits whose phases were `clamped` are dropped as images by default (--clamped drop; CLAUDE.md rule), their FTV
# and kinetic flags stay in the tabular branch.
# Visit fusion (--fusion; attention FIXED a priori 2026-12-24, concat = sensitivity only, never chosen on val): attention (masked softmax over the present visits of a learnt score of each visit embedding
# + a visit-position embedding; default) or concat (the 4 visit embeddings, zero for absent visits, + presence mask).
# Tabular branch: clinical (6), FTV features of step 04, and kinetic features + flags of 04b (if --kinetic); median
# imputation + standardisation fitted on the training part only (per fold). Head: dropout + linear on [visits, tab].
# Loss: BCE with pos_weight = n_neg / n_pos (balanced prior, as the class_weight="balanced" LR teacher, so the
# prior shift of step 05 applies unchanged). Fixed schedule as the student recipe reg_short (12 epochs, AdamW lr 1e-4,
# wd 1e-4, cosine to 1 %, dropout 0.5, flips / rot90 per visit, batch 16); last-epoch model; --seeds ensemble.
# Feature sets (same protocol and folds):
#   longitudinal   T0–T3 images + clinical + FTV (+ kinetics) -> teacher v2 (step 05 --teacher-feature-set)
#   t0_only        T0 image + clinical + FTV_T0 (+ T0 kinetics) -> control teacher without T1–T3
# Train probabilities: out-of-fold (--folds 5, stratified; each fold trains on the other 4/5). Final models on all of
# train give the val probabilities ("model during treatment": val metrics only, reported) and the test probabilities
# (saved for step 06; test labels are never read). Nothing is chosen on val.
# The fold models also predict val and test (2026-12-25): predictions.csv column p_teacher_folds = OOF on train, mean
# of the --folds fold models (each the --seeds ensemble) on val / test; fold_predictions.csv keeps them per fold. Step
# 04 full_kin_cnn uses p_teacher_folds as a feature, so train (OOF, models fitted on 4/5 of train) and val / test (the
# same fold models) come from models of the same kind. It does not change the training (same seeds, eval only).
#
# Usage:
#     python scripts/04c_teacher_longitudinal_cnn.py --cohort results/cohort/default/cohort.csv \
#         --tensors $DATA_ROOT/tensors --t0-masks $DATA_ROOT/t0_masks --visit-masks $DATA_ROOT/visit_masks \
#         --meta $DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv \
#         --kinetic results/04b_kinetic_features/default/kinetic_features.csv --device cuda --run-name v2
# Outputs (results/04c_teacher_cnn/<run_name>/, an existing run is refused): config.json (step-05 compatible:
#     feature_sets.<fs>.oof = true), rois.csv (per patient-visit: present, scale, ROI centre, padding), and per feature
#     set <fs>/targets_train.csv (pid, fold, p_teacher), predictions.csv (pid, split, fold, p_teacher, p_teacher_folds,
#     complete_visits), fold_predictions.csv (pid, split, fold, p: val / test per fold model), metrics.csv (train OOF,
#     val and val_folds AUROC [CI], Brier, p_sd, p_mean), history.csv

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.data.roi import crop_roi  # noqa: E402
from ispy2pcr.data.spacing import true_spacing  # noqa: E402
from ispy2pcr.eval.metrics import bootstrap_ci  # noqa: E402
from ispy2pcr.models.resnet import ResNet18In  # noqa: E402

_spec = importlib.util.spec_from_file_location("step04", os.path.join(ROOT, "scripts", "04_train_teacher.py"))
step04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step04)

VISITS = ["T0", "T1", "T2", "T3"]
LATER = VISITS[1:]
CLIN = step04.CLIN
SETS = {"longitudinal": VISITS, "t0_only": ["T0"]}
ROLE = {"longitudinal": "teacher_v2", "t0_only": "control_teacher"}
EPS = 1e-6


# %%
def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resample(x, scale):
    """(C, H, W) float32 -> in-plane resampled by `scale` (new pixel = old pixel / scale), bilinear + antialias."""
    if abs(scale - 1) < 1e-6:
        return x
    h, w = x.shape[1:]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    t = F.interpolate(torch.from_numpy(x)[None], size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    return t[0].numpy()


def visit_roi(x, cy, cx, scale, size):
    """Resample, crop the size x size window around the (resampled) centre, per-channel min-max. Returns (roi, pad
    fraction of the window outside the image)."""
    xr = resample(x.astype(np.float32), scale)
    cyr, cxr = (cy + 0.5) * scale - 0.5, (cx + 0.5) * scale - 0.5
    h, w = xr.shape[1:]
    pad = 1 - min(h, size) * min(w, size) / size ** 2
    r = crop_roi(xr, cyr, cxr, size)
    lo, hi = r.min(axis=(1, 2), keepdims=True), r.max(axis=(1, 2), keepdims=True)
    return (r - lo) / (hi - lo + EPS), pad


def build_rois(coh, index, t0mi, vm, meta, args, excluded=frozenset()):
    """X (N, 4, 9, S, S) float16, present (N, 4) bool, per-visit table."""
    S = args.roi_size
    X = np.zeros((len(coh), 4, 9, S, S), np.float16)
    present = np.zeros((len(coh), 4), bool)
    rows = []
    idx = index.set_index(["pid", "visit"])
    for i, pid in enumerate(coh.pid):
        sp0 = true_spacing(pid, meta.xy_spacing[pid])
        for j, v in enumerate(VISITS):
            r = dict(pid=pid, visit=v, present=0, dropped="")
            if (pid, v) not in idx.index:
                r["dropped"] = "absent"
            elif v == "T0":
                x = np.load(os.path.join(args.tensors, f"{pid}_T0.npy"))
                m = t0mi.loc[pid]
                X[i, j], r["pad"] = visit_roi(x, m.cy, m.cx, 1.0, S)
                r.update(present=1, scale=1.0, cy=m.cy, cx=m.cx, roi_centre=m.get("roi_centre", ""))
            elif (pid, v) in excluded:       # 02e SEG failed the transposed-SEG checks: image absent, FTV kept
                r["dropped"] = "seg_excluded"
            elif (pid, v) not in vm.index:
                raise SystemExit(f"{pid} {v}: tensor but no ok 02e mask (rerun 02e)")
            else:
                m, row = vm.loc[(pid, v)], idx.loc[(pid, v)]
                if int(m.z_center) != int(row.z_center):
                    raise SystemExit(f"{pid} {v}: 02e mask z {m.z_center} != tensor z {row.z_center} (rerun 02e)")
                if args.clamped == "drop" and int(m.clamped):
                    r["dropped"] = "clamped"
                else:
                    scale = float(row.pixel_spacing) / sp0
                    x = np.load(os.path.join(args.tensors, f"{pid}_{v}.npy"))
                    X[i, j], r["pad"] = visit_roi(x, m.cy, m.cx, scale, S)
                    r.update(present=1, scale=scale, cy=m.cy, cx=m.cx, roi_centre=m.roi_centre)
            present[i, j] = bool(r["present"])
            rows.append(r)
    return X, present, pd.DataFrame(rows)


# %%
class LongCNN(nn.Module):
    """Shared ResNet18 per visit -> d-dim visit embeddings -> attention / concat over present visits, + tabular."""

    def __init__(self, n_tab, n_visits=4, fusion="attention", d=128, dropout=0.5, pretrained=True):
        super().__init__()
        self.enc = ResNet18In(9, pretrained=pretrained)
        self.enc.net.fc = nn.Identity()
        self.proj = nn.Linear(512, d)
        self.pos = nn.Embedding(n_visits, d)
        self.fusion, self.n_visits = fusion, n_visits
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.tab = nn.Sequential(nn.Linear(n_tab, d), nn.ReLU()) if n_tab else None
        img_dim = d if fusion == "attention" else n_visits * d + n_visits
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(img_dim + (d if n_tab else 0), 1))

    def forward(self, x, present, tab):
        b, v = x.shape[:2]
        z = torch.zeros(b, v, self.proj.out_features, device=x.device)
        if present.any():
            z[present] = self.proj(self.enc(x[present]))
        z = z + self.pos.weight[:v][None] * present[..., None]
        if self.fusion == "attention":
            s = self.score(z).squeeze(-1).masked_fill(~present, float("-inf"))
            a = torch.softmax(s, dim=1).nan_to_num(0.0)          # a patient with no image: zero pooling
            img = (a[..., None] * z).sum(1)
        else:
            img = torch.cat([(z * present[..., None]).flatten(1), present.float()], 1)
        parts = [img] + ([self.tab(tab)] if self.tab is not None else [])
        return self.head(torch.cat(parts, 1)).view(-1)


def augment(xb, gen):
    """Per patient-visit: random H / V flip and rotation by k x 90 deg."""
    b, v = xb.shape[:2]
    flat = xb.flatten(0, 1)
    f = torch.randint(0, 2, (len(flat), 2), generator=gen)
    k = torch.randint(0, 4, (len(flat),), generator=gen)
    out = []
    for x, (h, vv), kk in zip(flat, f, k):
        if h:
            x = x.flip(-1)
        if vv:
            x = x.flip(-2)
        out.append(torch.rot90(x, int(kk), dims=(-2, -1)))
    return torch.stack(out).view(b, v, *xb.shape[2:])


@torch.no_grad()
def predict(model, X, P, T, device, bs=32):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs].astype(np.float32)).to(device),
                                       torch.from_numpy(P[i:i + bs]).to(device),
                                       torch.from_numpy(T[i:i + bs]).to(device))).cpu())
    return torch.cat(out).numpy()


def tab_model(cols):
    return make_pipeline(ColumnTransformer([("num", SimpleImputer(strategy="median", keep_empty_features=True),
                                             cols)]), StandardScaler())


def fit_predict(X, P, D, y, tr, pred_sets, cols, args, device, seed, log):
    """Train on rows `tr` (fixed schedule), return probabilities for each index array in pred_sets."""
    seed_all(seed)
    tm = tab_model(cols).fit(D.iloc[tr]) if cols else None
    T = (tm.transform(D) if cols else np.zeros((len(D), 0))).astype(np.float32)
    model = LongCNN(T.shape[1], fusion=args.fusion, dropout=args.dropout,
                    pretrained=args.resnet_weights == "imagenet").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    gen = torch.Generator().manual_seed(seed)
    yt = torch.from_numpy(y.astype(np.float32))
    pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32, device=device)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=gen)]
        tot = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size].numpy()
            if len(b) < 2:
                continue
            xb = augment(torch.from_numpy(X[b].astype(np.float32)), gen)
            logit = model(xb.to(device), torch.from_numpy(P[b]).to(device), torch.from_numpy(T[b]).to(device))
            loss = F.binary_cross_entropy_with_logits(logit, yt[b].to(device), pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        log.append(dict(seed=seed, epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=tot / len(tr)))
        sched.step()
    return [predict(model, X[s], P[s], T[s], device) for s in pred_sets]


def metrics_row(name, y, p, seed):
    """AUROC [CI], Brier, SD and mean p (checks that the balanced CNN sits near the 50 % prior assumed by the step-05
    prior shift)."""
    lo, hi = bootstrap_ci(y, p, seed=seed)
    return dict(split=name, n=len(y), n_pcr=int(y.sum()), auroc=roc_auc_score(y, p), auroc_ci_low=lo,
                auroc_ci_high=hi, brier=brier_score_loss(y, p), p_sd=float(np.std(p)), p_mean=float(np.mean(p)))


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True, help="tensor folder (tensors_index.csv, idc_manifest.csv)")
    ap.add_argument("--t0-masks", required=True, help="02d folder")
    ap.add_argument("--visit-masks", required=True, help="02e folder")
    ap.add_argument("--meta", required=True, help="BreastDCEDL metadata CSV (T0 xy_spacing)")
    ap.add_argument("--kinetic", help="04b kinetic_features.csv (tabular branch)")
    ap.add_argument("--feature-sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--fusion", choices=["attention", "concat"], default="attention")
    ap.add_argument("--clamped", choices=["drop", "keep"], default="drop", help="images of clamped visits")
    ap.add_argument("--roi-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resnet-weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="ensemble per fold / final model")
    ap.add_argument("--expected-visits", type=int, default=2225, help="as step 04 (stream completeness)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="fold split and bootstrap seed")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = os.path.join(args.results, "04c_teacher_cnn", args.run_name)
    if os.path.exists(os.path.join(out, "config.json")):
        raise SystemExit(f"{out} already has a run: use another --run-name")

    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val", "test"])].reset_index(drop=True)
    coh.loc[coh.split == "test", "pCR"] = np.nan            # test labels are never used here
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    index = index[(index.status == "ok") & (((index.visit == "T0") & (index.source == "breastdcedl"))
                                            | ((index.visit != "T0") & (index.source == "idc")))]
    later = index[index.visit.isin(LATER)]
    problems, _ = step04.check_stream_complete(args.tensors, later, set(coh.pid), args.expected_visits, False)
    miss0 = sorted(set(coh.pid) - set(index[index.visit == "T0"].pid))
    if miss0:
        raise SystemExit(f"{len(miss0)} patients without an ok T0 tensor, e.g. {miss0[:3]}")
    t0mi = pd.read_csv(os.path.join(args.t0_masks, "masks_index.csv")).set_index("pid")
    vm = pd.read_csv(os.path.join(args.visit_masks, "visit_masks.csv"))
    excluded = set(map(tuple, vm[vm.status.astype(str).str.startswith("excluded")][["pid", "visit"]].values))
    vm = vm[vm.status == "ok"].set_index(["pid", "visit"])
    meta = pd.read_csv(args.meta).set_index("pid")
    ftv = step04.ftv_features(coh, later)
    D = coh[["pid", "split", "pCR"] + CLIN].merge(ftv, on="pid", validate="1:1")
    kin_cols = []
    if args.kinetic:
        kin = pd.read_csv(args.kinetic)
        kin_cols = [c for c in kin if c != "pid" and not c.startswith("missing_")]
        chk = D[["pid"] + step04.MISSING].merge(kin[["pid"] + step04.MISSING], on="pid", suffixes=("", "_k"))
        if len(chk) != len(D) or any((chk[c] != chk[c + "_k"]).any() for c in step04.MISSING):
            raise SystemExit(f"{args.kinetic}: patients or absent visits differ from the tensor index (rerun 04b)")
        D = D.merge(kin[["pid"] + kin_cols], on="pid", validate="1:1")
    t0 = time.time()
    X, present, rois = build_rois(coh, index, t0mi, vm, meta, args, excluded)
    print(f"ROIs {X.shape} in {time.time() - t0:.0f} s; present per visit: "
          + ", ".join(f"{v} {int(present[:, j].sum())}" for j, v in enumerate(VISITS))
          + f"; clamped dropped {int((rois.dropped == 'clamped').sum())}, SEG excluded "
            f"{int((rois.dropped == 'seg_excluded').sum())}; window padding > 10 %: "
            f"{int((rois.pad.fillna(0) > 0.1).sum())}")
    os.makedirs(out, exist_ok=True)
    rois.to_csv(os.path.join(out, "rois.csv"), index=False)

    split = coh.split.to_numpy()
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    y = coh.pCR.fillna(-1).astype(int).to_numpy()
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(tr, y[tr]))
    per_set = {}
    for fs in args.feature_sets:
        vis = [VISITS.index(v) for v in SETS[fs]]
        P = present.copy()
        P[:, [j for j in range(4) if j not in vis]] = False
        cols = list(CLIN) + (step04.FTV + step04.MISSING if fs == "longitudinal" else ["FTV_T0"])
        if kin_cols:
            cols += [c for c in kin_cols if fs == "longitudinal" or c.endswith("_T0")]
        log, p_oof, fold_id, fold_rows = [], np.zeros(len(tr)), np.zeros(len(tr), int), []
        p_fold_va, p_fold_te = [], []
        for k, (a, b) in enumerate(folds):
            ps = [fit_predict(X, P, D, y, tr[a], [tr[b], va, te], cols, args, device, s, log) for s in args.seeds]
            p_oof[b], fold_id[b] = np.mean([p[0] for p in ps], axis=0), k
            p_fold_va.append(np.mean([p[1] for p in ps], axis=0))
            p_fold_te.append(np.mean([p[2] for p in ps], axis=0))
            fold_rows += [pd.DataFrame(dict(pid=coh.pid[va], split="val", fold=k, p=p_fold_va[-1])),
                          pd.DataFrame(dict(pid=coh.pid[te], split="test", fold=k, p=p_fold_te[-1]))]
            print(f"{fs} fold {k}: OOF AUROC {roc_auc_score(y[tr[b]], p_oof[b]):.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
        ps = [fit_predict(X, P, D, y, tr, [va, te], cols, args, device, s, log) for s in args.seeds]
        p_val, p_te = np.mean([p[0] for p in ps], axis=0), np.mean([p[1] for p in ps], axis=0)
        d = os.path.join(out, fs)
        os.makedirs(d, exist_ok=True)
        complete = (D[step04.MISSING].sum(axis=1) == 0).to_numpy()
        pf_va, pf_te = np.mean(p_fold_va, axis=0), np.mean(p_fold_te, axis=0)
        pred = pd.concat([pd.DataFrame(dict(pid=coh.pid[tr], split="train", fold=fold_id, p_teacher=p_oof,
                                            p_teacher_folds=p_oof)),
                          pd.DataFrame(dict(pid=coh.pid[va], split="val", fold=pd.NA, p_teacher=p_val,
                                            p_teacher_folds=pf_va)),
                          pd.DataFrame(dict(pid=coh.pid[te], split="test", fold=pd.NA, p_teacher=p_te,
                                            p_teacher_folds=pf_te))])
        pred["complete_visits"] = pd.Series(complete, index=coh.pid).reindex(pred.pid).to_numpy()
        pred.to_csv(os.path.join(d, "predictions.csv"), index=False)
        pd.concat(fold_rows).to_csv(os.path.join(d, "fold_predictions.csv"), index=False)
        pred[pred.split == "train"][["pid", "fold", "p_teacher"]].to_csv(os.path.join(d, "targets_train.csv"),
                                                                        index=False)
        m = pd.DataFrame([metrics_row("train_oof", y[tr], p_oof, args.seed), metrics_row("val", y[va], p_val, args.seed),
                          metrics_row("val_folds", y[va], pf_va, args.seed)])
        m.to_csv(os.path.join(d, "metrics.csv"), index=False)
        pd.DataFrame(log).to_csv(os.path.join(d, "history.csv"), index=False)
        if abs(m.p_mean[0] - 0.5) > 0.1:
            print(f"WARNING: {fs} mean OOF p = {m.p_mean[0]:.3f}, far from the balanced prior 0.5 assumed by the "
                  "step-05 prior shift: consider --teacher-prior none or note it")
        per_set[fs] = dict(oof=True, role=ROLE[fs], visits=SETS[fs], tabular=cols, n_tabular=len(cols),
                           p_oof_mean=float(m.p_mean[0]), fold_val_test=True, val_folds_auroc=float(m.auroc[2]),
                           train_oof_auroc=float(m.auroc[0]), val_auroc=float(m.auroc[1]))
        print(f"{fs}: train OOF AUROC {m.auroc[0]:.3f}, val AUROC {m.auroc[1]:.3f} "
              f"[{m.auroc_ci_low[1]:.3f}, {m.auroc_ci_high[1]:.3f}] (val: reported only, nothing chosen on it)")
    cfg = dict(vars(args), feature_sets=per_set, device_used=str(device), torch=torch.__version__,
               allow_incomplete=False, stream_problems=problems, prior="balanced (pos_weight = n_neg / n_pos)",
               n=dict(train=len(tr), val=len(va), test=len(te)),
               md5=dict(cohort=md5(args.cohort), index=md5(os.path.join(args.tensors, "tensors_index.csv")),
                        t0_masks=md5(os.path.join(args.t0_masks, "masks_index.csv")),
                        visit_masks=md5(os.path.join(args.visit_masks, "visit_masks.csv")),
                        **({"kinetic": md5(args.kinetic)} if args.kinetic else {})))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"-> {out}")
    return per_set


if __name__ == "__main__":
    main()
