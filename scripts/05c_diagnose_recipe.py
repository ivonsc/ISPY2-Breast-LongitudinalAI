# %% [markdown]
# # Step 5c — Diagnosis of the student recipe (lambda = 0, train/val only, never test)
#
# rdlab job 4315720: with the CBMS A1 recipe the CNN does not learn even on train (train AUROC 0.556 after 60
# epochs, train BCE = entropy of the prevalence). This script, BEFORE changing step 05:
#
# --checks  (1) basic checks
#   - label mapping: 5 train examples pid -> tensor file -> pCR of the cohort (and of the BreastDCEDL metadata with
#     --meta, for every train/val patient: mismatches counted)
#   - overfitting test: 32 train patients (16 pCR + 16 no pCR, random with --seed), full CBMS input (256 px,
#     val_tf), no augmentation, no weight decay, Adam lr 1e-3 constant, 100 epochs, batch 8. Train AUROC (eval mode)
#     must reach --overfit-gate (0.95, max over the last 10 epochs). The gate (changed 2026-12-24 after rdlab job
#     4315744: ResNet18 1.000 from epoch 10, CBMS CNN 0.918 at epoch 99, still rising) stops only if NO architecture
#     of --overfit-models passes, which would point to the data or the labels: exit code 2 (the sbatch stops). An
#     architecture that does not pass is reported (overfit_summary.csv, printed) and its variants still run as a
#     comparison. --skip-overfit-gate never stops.
# --variants  (2-4) recipes, one model per variant x seed (--seeds, default 0 1 2):
#   roi<S>_cbmscnn        CBMS CNN on an S x S window centred on the centroid of the central-slice tumour mask (02d)
#   roi<S>_resnet18       torchvision ResNet18, ImageNet weights, conv1 = mean of the RGB filters over the channels
#   ..._mask              the central-slice mask (cropped) as channel 10
#   full_<arch>           the whole 256 x 256 tensor (CBMS input)
#   The window depends only on the mask (no label) and is the same for train/val/test (clamped inside the image).
#   Normalisation: min-max per channel on the window (CBMS MinMaxNormalize, eps 1e-6); the mask channel stays 0/1;
#   ResNet18 also standardises with the ImageNet gray mean / std inside the model.
#   Common protocol: AdamW lr --lr (1e-4), batch --batch-size (16), light augmentation (random H / V flips, rotation
#   by k x 90 deg, per sample), cosine LR over the recipe's epochs down to 1 % of lr (never 0), no early stopping.
#   Two val predictions per model: at the best val BCE epoch (from epoch --min-epochs on; optimistic, reported only)
#   and at the last epoch; the ensemble (mean of the seeds) is scored on val.
# --recipes (applied to every variant; fixed 2026-12-24 after rdlab diag3, where roi128_resnet18 reached its best val
#   BCE around epoch 5 and then overfitted; ensemble val AUROC best 0.654 / last 0.588):
#   base        --epochs (40), no weight decay, no dropout (the diag3 protocol)
#   reg_short   --reg-epochs (12), weight decay 1e-4 (AdamW, decoupled), dropout 0.5 before the ResNet fc
#   reg_strong  as reg_short + weight decay 1e-3 + ROI-centre jitter U{-8..8} px per axis (the window stays inside a
#               margin of 8 px around the un-jittered window, min-max on the shifted window) + intensity x U(0.9, 1.1)
#               per image channel (after min-max; not the mask channel) + flips / rot90
#   reg_freeze  as reg_strong + conv1, bn1 and layer1 frozen (no gradient, BatchNorm statistics fixed) for 3 epochs
#   reg_smooth  as reg_strong + label smoothing 0.1 (targets 0.05 / 0.95; logged BCE with the true labels)
#   The CBMS CNN keeps its own head (dropout 0.5); freezing applies to ResNet18 only. Eval inputs are never jittered.
#   Selection criterion (fixed 2026-12-24, before these results): highest ensemble val AUROC at the LAST epoch (fixed
#   schedule, no epoch chosen on val); ties -> simplest recipe (base < reg_short < reg_strong < reg_freeze <
#   reg_smooth). summary.csv is sorted by it (rank_last). The chosen recipe is then applied unchanged to every lambda
#   and both teachers.
#
# Usage:
#     python scripts/05c_diagnose_recipe.py --cohort results/cohort/default/cohort.csv --tensors $DATA_ROOT/tensors \
#         --masks $DATA_ROOT/t0_masks --checks --variants roi96_cbmscnn roi128_cbmscnn roi96_resnet18 \
#         roi96_resnet18_mask --device cuda --run-name diag2
#     python scripts/05c_diagnose_recipe.py ... --masks $DATA_ROOT/t0_masks --variants roi128_resnet18 \
#         --recipes reg_short reg_strong reg_freeze reg_smooth --device cuda --run-name diag4
# Outputs (results/05c_diagnose_recipe/<run_name>/, an existing folder is refused):
#     checks_labels.csv, overfit_history.csv, overfit_summary.csv          (--checks)
#     history.csv     variant, recipe, seed, epoch, lr, frozen, train_loss (augmented), train_bce/auroc/p_sd and
#                     val_bce/auroc/p_sd (eval mode, no augmentation)
#     runs.csv        variant, recipe, seed, epochs, best_epoch, val AUROC at best / last epoch
#     summary.csv     variant x recipe: ensemble val AUROC (best / last), seed mean / SD, p_sd, rank_last
#     predictions_val.csv   variant, recipe, seed, pid, p_best, p_last;  config.json

# %%
import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from ispy2pcr.data.roi import crop_roi  # noqa: E402
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402
from ispy2pcr.models.resnet import ResNet18In  # noqa: E402

VARIANT_RE = re.compile(r"^(?:roi(?P<size>\d+)|full)_(?P<arch>cbmscnn|resnet18)(?P<mask>_mask)?$")
EPS = 1e-6
P_CLIP = 1e-6


# %%
def parse_variant(name):
    m = VARIANT_RE.match(name)
    if not m:
        raise SystemExit(f"unknown variant {name}: use roi<S>_<cbmscnn|resnet18>[_mask] or full_<arch>[_mask]")
    return dict(size=int(m["size"]) if m["size"] else None, arch=m["arch"], mask=bool(m["mask"]))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bce(y, p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load(args, need_masks):
    """Train and val patients only (test is never read): raw (N, 9, H, W) tensors, masks and centroids."""
    coh = pd.read_csv(args.cohort)
    coh = coh[(coh.cohort == "ISPY2") & coh.split.isin(["train", "val"])].reset_index(drop=True)
    if coh.pid.duplicated().any() or coh.pCR.isna().any():
        raise SystemExit("duplicated pids or missing pCR among train/val patients")
    index = pd.read_csv(os.path.join(args.tensors, "tensors_index.csv"))
    ok = set(index[(index.visit == "T0") & (index.status == "ok") & (index.source == "breastdcedl")].pid)
    missing = sorted(set(coh.pid) - ok)
    if missing:
        raise SystemExit(f"{len(missing)} train/val patients without an ok BreastDCEDL T0 tensor, e.g. {missing[:3]}")
    coh["path"] = [os.path.join(args.tensors, f"{p}_T0.npy") for p in coh.pid]
    X = np.stack([np.load(p).astype(np.float32) for p in coh.path])
    M = None
    if need_masks:
        mi = pd.read_csv(os.path.join(args.masks, "masks_index.csv")).set_index("pid")
        bad = [p for p in coh.pid if p not in mi.index or mi.status.get(p) != "ok" or not bool(mi.tensor_match.get(p))]
        if bad:
            raise SystemExit(f"{len(bad)} patients without a matching mask in {args.masks}, e.g. {bad[:3]}")
        if "roi_fallback" not in mi:
            raise SystemExit(f"{args.masks}/masks_index.csv predates the ROI fallback: rerun 02d")
        coh["cy"], coh["cx"] = mi.cy.reindex(coh.pid).to_numpy(), mi.cx.reindex(coh.pid).to_numpy()
        coh["roi_fallback"] = mi.roi_fallback.reindex(coh.pid).to_numpy()
        for r in coh[coh.roi_fallback == 1].itertuples():
            print(f"WARNING: {r.pid} ({r.split}): empty central-slice mask, ROI on the crop centre (roi_fallback=1)")
        M = np.stack([np.load(os.path.join(args.masks, f"{p}_T0_mask.npy")) for p in coh.pid]).astype(np.float32)
        if M.shape[1:] != X.shape[2:]:
            raise SystemExit(f"mask shape {M.shape[1:]} != tensor shape {X.shape[2:]}")
    return coh, X, M


RECIPES = {   # fixed 2026-12-24 (rdlab diag3: roi128_resnet18 best val BCE ~epoch 5, then overfits)
    "base":       dict(epochs=None, wd=0.0, dropout=0.0, jitter=0, intensity=0.0, freeze_epochs=0, smoothing=0.0),
    "reg_short":  dict(epochs="reg", wd=1e-4, dropout=0.5, jitter=0, intensity=0.0, freeze_epochs=0, smoothing=0.0),
    "reg_strong": dict(epochs="reg", wd=1e-3, dropout=0.5, jitter=8, intensity=0.1, freeze_epochs=0, smoothing=0.0),
    "reg_freeze": dict(epochs="reg", wd=1e-3, dropout=0.5, jitter=8, intensity=0.1, freeze_epochs=3, smoothing=0.0),
    "reg_smooth": dict(epochs="reg", wd=1e-3, dropout=0.5, jitter=8, intensity=0.1, freeze_epochs=0, smoothing=0.1),
}
SIMPLICITY = list(RECIPES)          # tie-break order of the selection criterion: simplest first


def minmax(x, use_mask):
    """Per-channel min-max of the 9 image channels (CBMS MinMaxNormalize); the mask channel stays 0/1."""
    img = x[:9]
    lo, hi = img.min(axis=(1, 2), keepdims=True), img.max(axis=(1, 2), keepdims=True)
    img = (img - lo) / (hi - lo + EPS)
    return np.concatenate([img, x[9:10]]) if use_mask else img


def make_windows(X, M, coh, size, use_mask, margin):
    """Raw (unnormalised) windows of side size + 2 * margin, placed so that the ROI window (roi_window, as without
    jitter) lies inside at offset (oy, ox); returns (windows (N, C, S2, S2) float32, offsets (N, 2) int)."""
    from ispy2pcr.data.roi import roi_window
    s2, out, offs = size + 2 * margin, [], []
    for i in range(len(X)):
        x = X[i] if M is None else np.concatenate([X[i], M[i][None]])
        if not use_mask:
            x = x[:9]
        c, h, w = x.shape
        y0, x0 = roi_window(coh.cy.iloc[i], coh.cx.iloc[i], h, w, size)
        by, bx = min(max(y0 - margin, 0), max(h - s2, 0)), min(max(x0 - margin, 0), max(w - s2, 0))
        win = crop_roi(x, by + s2 / 2, bx + s2 / 2, s2) if (h < s2 or w < s2) else x[:, by:by + s2, bx:bx + s2]
        out.append(np.ascontiguousarray(win))
        offs.append((min(max(y0 - by, 0), s2 - size), min(max(x0 - bx, 0), s2 - size)))
    return np.stack(out).astype(np.float32), np.array(offs, int)


def make_inputs(X, M, coh, size, use_mask):
    """Window (or whole image), per-channel min-max on it, optional mask channel -> float32 torch tensor."""
    if size:
        w, o = make_windows(X, M, coh, size, use_mask, 0)
        return torch.from_numpy(np.stack([minmax(x, use_mask) for x in w]))
    xs = X if M is None or not use_mask else np.concatenate([X, M[:, None]], axis=1)
    return torch.from_numpy(np.stack([minmax(x, use_mask) for x in xs]).astype(np.float32))


def make_model(arch, in_ch, pretrained, dropout=0.0):
    """cbmscnn keeps its own head (dropout 0.5 before the last layer); `dropout` applies to ResNet18 (before fc)."""
    if arch == "cbmscnn":
        return A1_MRI_CNN(in_ch=in_ch, dropout=0.5)
    return ResNet18In(in_ch, pretrained=pretrained, dropout=dropout)


def light_augment(xb, gen):
    """Per sample: random H flip, V flip, rotation by k x 90 deg (square inputs)."""
    out = []
    flips = torch.randint(0, 2, (len(xb), 2), generator=gen)
    ks = torch.randint(0, 4, (len(xb),), generator=gen)
    for x, (h, v), k in zip(xb, flips, ks):
        if h:
            x = x.flip(-1)
        if v:
            x = x.flip(-2)
        out.append(torch.rot90(x, int(k), dims=(-2, -1)))
    return torch.stack(out)


def jitter_batch(win, offs, idx, size, jitter, intensity, use_mask, gen):
    """Training inputs with the ROI centre moved by U{-jitter..jitter} px per axis (inside the margin), min-max on
    the shifted window, intensity x U(1 - intensity, 1 + intensity) per image channel; then flips / rot90."""
    out = []
    s2 = win.shape[-1]
    d = torch.randint(-jitter, jitter + 1, (len(idx), 2), generator=gen).numpy() if jitter else np.zeros((len(idx), 2), int)
    sc = (1 + (torch.rand((len(idx), 9), generator=gen).numpy() * 2 - 1) * intensity) if intensity else None
    for j, i in enumerate(idx.tolist()):
        oy = min(max(offs[i, 0] + d[j, 0], 0), s2 - size)
        ox = min(max(offs[i, 1] + d[j, 1], 0), s2 - size)
        x = minmax(win[i][:, oy:oy + size, ox:ox + size], use_mask)
        if sc is not None:
            x = x.copy()
            x[:9] *= sc[j][:, None, None].astype(np.float32)
        out.append(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
    return light_augment(torch.stack(out), gen)


@torch.no_grad()
def predict(model, x, device, bs=64):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + bs].to(device))).view(-1).cpu()
                      for i in range(0, len(x), bs)]).numpy()


def frozen_modules(model):
    """conv1 + bn1 + layer1 of a ResNet18In (nothing for the CBMS CNN)."""
    net = getattr(model, "net", None)
    return [] if net is None else [net.conv1, net.bn1, net.layer1]


def fit(model, x_tr, y_tr, x_val, y_val, args, device, seed, epochs, lr, batch, augment, cosine, min_epochs=0,
        wd=0.0, smoothing=0.0, freeze_epochs=0, train_batch=None):
    """Train (AdamW; wd 0 = Adam); per-epoch log in eval mode on the un-jittered inputs `x_tr` / `x_val`.
    train_batch(idx, gen) -> inputs replaces `x_tr[idx]` (+ light augmentation) when given (jitter / intensity).
    freeze_epochs: conv1 + bn1 + layer1 frozen (no gradient, BatchNorm statistics fixed) for the first epochs.
    smoothing: BCE targets y (1 - s) + s / 2 (the logged BCE always uses the true labels).
    Returns (rows, p_val at the best val-BCE epoch >= min_epochs, p_val at the last epoch, best epoch)."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01) if cosine else None
    gen = torch.Generator().manual_seed(seed)
    yt = torch.from_numpy(y_tr.astype(np.float32)) * (1 - smoothing) + smoothing / 2
    rows, best, p_best, p_val, best_epoch = [], np.inf, None, None, -1
    frozen = frozen_modules(model)
    for epoch in range(epochs):
        freeze = epoch < freeze_epochs
        for m in frozen:
            for prm in m.parameters():
                prm.requires_grad = not freeze
        model.train()
        if freeze:
            for m in frozen:
                m.eval()
        perm = torch.randperm(len(y_tr), generator=gen)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            if len(b) < 2:          # BatchNorm (ResNet) cannot train on a batch of 1
                continue
            if train_batch is not None:
                xb = train_batch(b, gen)
            else:
                xb = light_augment(x_tr[b], gen) if augment else x_tr[b]
            loss = F.binary_cross_entropy_with_logits(model(xb.to(device)).view(-1), yt[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(b), n + len(b)
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=tot / max(n, 1), frozen=freeze)
        if sched:
            sched.step()
        p_tr = predict(model, x_tr, device)
        row.update(train_bce=bce(y_tr, p_tr), train_auroc=roc_auc_score(y_tr, p_tr), train_p_sd=float(np.std(p_tr)))
        if x_val is not None:
            p_val = predict(model, x_val, device)
            vb = bce(y_val, p_val)
            row.update(val_bce=vb, val_auroc=roc_auc_score(y_val, p_val), val_p_sd=float(np.std(p_val)))
            if epoch >= min_epochs and vb < best:
                best, p_best, best_epoch = vb, p_val, epoch
        rows.append(row)
    for m in frozen:
        for prm in m.parameters():
            prm.requires_grad = True
    return rows, p_best, p_val, best_epoch


# %%
def run_checks(coh, X, args, device, out):
    """Label mapping + overfitting test. Returns (at least one architecture passed, architectures that did not)."""
    tr = coh[coh.split == "train"]
    ex = tr.head(5).copy()
    ex["file_exists"] = [os.path.exists(p) for p in ex.path]
    ex["shape"] = [str(X[i].shape) for i in ex.index]
    if args.meta:
        meta = pd.read_csv(args.meta).set_index("pid")
        coh = coh.assign(pCR_meta=meta.pCR.reindex(coh.pid).to_numpy())
        ex["pCR_meta"] = coh.pCR_meta[ex.index]
        n_mis = int((coh.pCR != coh.pCR_meta).sum())
        print(f"pCR cohort vs BreastDCEDL metadata: {n_mis} mismatches in {len(coh)} train/val patients")
    cols = ["pid", "split", "path", "file_exists", "shape", "pCR"] + (["pCR_meta"] if args.meta else [])
    ex[cols].to_csv(os.path.join(out, "checks_labels.csv"), index=False)
    print("label mapping (pid -> file -> label):\n" + ex[cols].to_string(index=False))

    rng = np.random.default_rng(args.seed)
    sub = np.r_[rng.choice(tr.index[tr.pCR == 1], 16, replace=False), rng.choice(tr.index[tr.pCR == 0], 16, replace=False)]
    xs = make_inputs(X[sub], None, coh.loc[sub], None, False)           # full CBMS input, val_tf min-max
    ys = coh.pCR[sub].astype(int).to_numpy()
    hist, summ = [], []
    for arch in args.overfit_models:
        seed_all(args.seed)
        model = make_model(arch, 9, args.resnet_weights == "imagenet")
        rows, *_ = fit(model, xs, ys, None, None, args, device, args.seed, args.overfit_epochs, 1e-3, 8,
                       augment=False, cosine=False)
        h = pd.DataFrame(rows).assign(model=arch)
        hist.append(h)
        tail = h.train_auroc.iloc[-10:].max()
        summ.append(dict(model=arch, n=len(sub), epochs=len(h), train_auroc_last=h.train_auroc.iloc[-1],
                         train_auroc_max_last10=tail, train_bce_last=h.train_bce.iloc[-1],
                         train_p_sd_last=h.train_p_sd.iloc[-1], gate=args.overfit_gate,
                         passed=bool(tail >= args.overfit_gate)))
        print(f"overfit {arch}: train AUROC last {h.train_auroc.iloc[-1]:.3f}, max of last 10 {tail:.3f}, "
              f"BCE {h.train_bce.iloc[-1]:.3f}, p_sd {h.train_p_sd.iloc[-1]:.3f}")
        print(h[["epoch", "train_loss", "train_bce", "train_auroc", "train_p_sd"]]
              .iloc[list(range(0, len(h), 10)) + [len(h) - 1]].drop_duplicates().round(4).to_string(index=False))
    pd.concat(hist).to_csv(os.path.join(out, "overfit_history.csv"), index=False)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(out, "overfit_summary.csv"), index=False)
    return gate_decision(s)


def gate_decision(summary):
    """(any architecture reached the gate, list of those that did not)."""
    failed = summary.model[~summary.passed.astype(bool)].tolist()
    return bool(summary.passed.astype(bool).any()), failed


def run_variants(coh, X, M, args, device, out):
    tr, va = (coh.split == "train").to_numpy(), (coh.split == "val").to_numpy()
    y = coh.pCR.astype(int).to_numpy()
    hist, runs, preds, summ = [], [], [], []
    for name in args.variants:
        v = parse_variant(name)
        xall = make_inputs(X, M, coh, v["size"], v["mask"])
        x_tr, x_val = xall[torch.from_numpy(tr)], xall[torch.from_numpy(va)]
        for recipe in args.recipes:
            rc = RECIPES[recipe]
            if (rc["jitter"] or rc["intensity"]) and not v["size"]:
                raise SystemExit(f"{recipe} needs a ROI variant (jitter of the ROI centre), not {name}")
            epochs = args.epochs if rc["epochs"] is None else args.reg_epochs
            train_batch = None
            if rc["jitter"] or rc["intensity"]:
                win, offs = make_windows(X[tr], None if M is None else M[tr], coh[tr].reset_index(drop=True),
                                         v["size"], v["mask"], rc["jitter"])
                train_batch = (lambda b, gen, win=win, offs=offs, rc=rc:
                               jitter_batch(win, offs, b, v["size"], rc["jitter"], rc["intensity"], v["mask"], gen))
            for seed in args.seeds:
                t0 = time.time()
                seed_all(seed)
                model = make_model(v["arch"], x_tr.shape[1], args.resnet_weights == "imagenet", rc["dropout"])
                rows, p_best, p_last, ep = fit(model, x_tr, y[tr], x_val, y[va], args, device, seed, epochs, args.lr,
                                               args.batch_size, augment=True, cosine=True, min_epochs=args.min_epochs,
                                               wd=rc["wd"], smoothing=rc["smoothing"],
                                               freeze_epochs=rc["freeze_epochs"], train_batch=train_batch)
                h = pd.DataFrame(rows).assign(variant=name, recipe=recipe, seed=seed)
                hist.append(h)
                runs.append(dict(variant=name, recipe=recipe, seed=seed, epochs=epochs, best_epoch=ep,
                                 val_auroc_best=roc_auc_score(y[va], p_best), val_auroc_last=roc_auc_score(y[va], p_last),
                                 train_auroc_last=h.train_auroc.iloc[-1], val_p_sd_last=float(np.std(p_last))))
                preds.append(pd.DataFrame(dict(variant=name, recipe=recipe, seed=seed, pid=coh.pid[va].to_numpy(),
                                               p_best=p_best, p_last=p_last)))
                print(f"\n{name} {recipe} seed {seed} ({time.time() - t0:.0f} s): best val-BCE epoch {ep}, val AUROC "
                      f"best {runs[-1]['val_auroc_best']:.3f} / last {runs[-1]['val_auroc_last']:.3f}", flush=True)
                cols = ["epoch", "lr", "frozen", "train_loss", "train_auroc", "train_p_sd", "val_bce", "val_auroc",
                        "val_p_sd"]
                step = 5 if epochs > 15 else 1
                print(h[cols].iloc[list(range(0, len(h), step)) + [len(h) - 1]].drop_duplicates().round(4)
                      .to_string(index=False))
            p = pd.concat([q for q in preds if (q.variant.iloc[0], q.recipe.iloc[0]) == (name, recipe)])
            e = p.groupby("pid")[["p_best", "p_last"]].mean().reindex(coh.pid[va])
            r = pd.DataFrame([x for x in runs if (x["variant"], x["recipe"]) == (name, recipe)])
            summ.append(dict(variant=name, recipe=recipe, epochs=epochs, n_seeds=len(r),
                             ens_val_auroc_best=roc_auc_score(y[va], e.p_best),
                             ens_val_auroc_last=roc_auc_score(y[va], e.p_last),
                             seed_val_auroc_best_mean=r.val_auroc_best.mean(),
                             seed_val_auroc_last_mean=r.val_auroc_last.mean(), seed_val_auroc_last_sd=r.val_auroc_last.std(),
                             train_auroc_last_mean=r.train_auroc_last.mean(),
                             ens_val_p_sd_last=float(e.p_last.std(ddof=0))))
            pd.concat(hist).to_csv(os.path.join(out, "history.csv"), index=False)          # partial progress
    pd.DataFrame(runs).to_csv(os.path.join(out, "runs.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(out, "predictions_val.csv"), index=False)
    s = pd.DataFrame(summ)
    s["simplicity"] = s.recipe.map(SIMPLICITY.index)
    s = s.sort_values(["ens_val_auroc_last", "simplicity"], ascending=[False, True]).reset_index(drop=True)
    s["rank_last"] = np.arange(1, len(s) + 1)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    print("\nval AUROC of the seed ensemble (val only). Selection criterion fixed 2026-12-24: highest "
          "ens_val_auroc_last (fixed training schedule, no epoch chosen on val); ties -> simplest recipe "
          f"({' < '.join(SIMPLICITY)}). 'best' (epoch chosen on val BCE) is optimistic, reported only:")
    print(s.drop(columns="simplicity").round(3).to_string(index=False))


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tensors", required=True)
    ap.add_argument("--masks", help="folder of 02d (<pid>_T0_mask.npy, masks_index.csv); needed for roi / mask")
    ap.add_argument("--meta", help="BreastDCEDL metadata CSV, to cross-check the labels (--checks)")
    ap.add_argument("--checks", action="store_true", help="label mapping + overfitting test (gate)")
    ap.add_argument("--overfit-models", nargs="+", default=["cbmscnn", "resnet18"])
    ap.add_argument("--overfit-epochs", type=int, default=100)
    ap.add_argument("--overfit-gate", type=float, default=0.95)
    ap.add_argument("--skip-overfit-gate", action="store_true",
                    help="run the overfitting test and report it, but never stop before the variants")
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--recipes", nargs="+", default=["base"], choices=list(RECIPES),
                    help="training recipes applied to every variant (see RECIPES)")
    ap.add_argument("--reg-epochs", type=int, default=12, help="epochs of the reg_* recipes (fixed 2026-12-24)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--min-epochs", type=int, default=5, help="first epoch eligible as 'best' (val BCE)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resnet-weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="seed of the overfitting subset and of its model")
    args = ap.parse_args(argv)
    for v in args.variants:
        parse_variant(v)
    need_masks = any(parse_variant(v)["size"] or parse_variant(v)["mask"] for v in args.variants)
    if need_masks and not args.masks:
        raise SystemExit("--masks (02d) is needed for roi / mask variants")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    out = os.path.join(args.results, "05c_diagnose_recipe", args.run_name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists: use another --run-name")
    os.makedirs(out)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(vars(args), device_used=str(device), torch=torch.__version__), f, indent=2)

    coh, X, M = load(args, need_masks)
    print(f"train {int((coh.split == 'train').sum())}, val {int((coh.split == 'val').sum())} (test not read) | "
          f"tensors {X.shape[1:]} | {device}", flush=True)
    if args.checks:
        passed, failed = run_checks(coh, X, args, device, out)
        if passed:
            for m in failed:
                print(f"WARNING: {m} does not overfit 32 train patients (train AUROC < {args.overfit_gate}) while "
                      "another architecture does: architecture / optimisation, not data; its variants still run")
        if not passed and not args.skip_overfit_gate:
            print(f"FAILED: no architecture ({', '.join(failed)}) overfits 32 train patients (gate "
                  f"{args.overfit_gate}): data or label bug suspected, variants not run")
            return 2
        if failed:
            print(f"overfit gate: passed by {', '.join(m for m in args.overfit_models if m not in failed) or 'none'}; "
                  f"not passed by {', '.join(failed)}" + (" (--skip-overfit-gate)" if not passed else ""))
    if args.variants:
        run_variants(coh, X, M, args, device, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
