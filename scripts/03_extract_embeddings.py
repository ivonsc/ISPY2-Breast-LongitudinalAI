# %% [markdown]
# # Step 3 — Frozen CBMS CNN embeddings per visit
#
# Loads the published CBMS MRI CNN (`A1_MRI_CNN`, in_ch=9) from its state_dict (`weights.pt` in
# CBMS_DIR, read only) and, for every `<pid>_<visit>.npy` written by step 02, computes the 256-d
# embedding exactly as CBMS B1 did for val/test:
#     x (9,H,W) float32 -> val_tf (per-channel min-max, eps 1e-6) -> features -> gap -> flatten
# No training, no fitting, no label is read: the step is the same for train/val/test and for T0–T3.
#
# Validation (optional, --validate-csv): for the pids in --validate-pids (or `all` = every T0 pid
# present in the reference), compares our T0 embedding with the row of the CBMS embeddings CSV
# (Pearson r, max |diff|, mean |diff|). Use only CBMS mri_embeddings_{val,test}.csv: CBMS B1 built
# the train CSV with train_tf (random, unseeded flips/rotation), so it is not a valid reference.
# TF32 is disabled so CPU and GPU agree to ~1e-6; CBMS itself most likely ran with TF32 on GPU,
# which explains residuals of ~4e-5 (checked for ACRIN-6698-102212: r = 1.000, max |diff| 3.5e-5).
#
# Usage:
#     python scripts/03_extract_embeddings.py --tensors $DATA_ROOT/tensors \
#         --weights $DATA_ROOT/weights/weights.pt --device cuda --run-name full \
#         --validate-csv $DATA_ROOT/cbms/mri_embeddings_test.csv --validate-pids ACRIN-6698-102212
# Outputs (results/03_embeddings/<run_name>/):
#     embeddings_<visit>.csv   pid, visit, img_0..img_255 (one file per visit)
#     validation.csv           only with --validate-csv
#     config.json              arguments, torch version, device used, sha256 of the weights

# %%
import argparse
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ispy2pcr.data.transformations import val_tf  # noqa: E402  (identical to CBMS transformations.py)
from ispy2pcr.models.mri_cnn_model import A1_MRI_CNN  # noqa: E402  (identical to CBMS mri_cnn_model.py)

NPY_RE = re.compile(r"^(?P<pid>.+)_(?P<visit>T\d)\.npy$")
EMB_DIM = 256


# %%
def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(name)


def load_cbms_cnn(weights, device, in_ch=9):
    """A1_MRI_CNN with the CBMS state_dict (strict: every key and shape must match), eval mode."""
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise TypeError(f"{weights} is not a state_dict (got {type(sd).__name__})")
    model = A1_MRI_CNN(in_ch=in_ch)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def list_tensors(folder, visits=None):
    rows = []
    for f in sorted(os.listdir(folder)):
        m = NPY_RE.match(f)
        if m and (visits is None or m["visit"] in visits):
            rows.append(dict(pid=m["pid"], visit=m["visit"], path=os.path.join(folder, f)))
    return pd.DataFrame(rows, columns=["pid", "visit", "path"])


@torch.no_grad()
def embed(model, paths, device, batch_size=32):
    """(N, 256) float32 embeddings; each tensor normalised alone with the CBMS val_tf."""
    out = []
    for i in range(0, len(paths), batch_size):
        xs = []
        for p in paths[i:i + batch_size]:
            x = np.load(p).astype(np.float32)
            if x.ndim != 3 or x.shape[0] != 9:
                raise ValueError(f"{p}: expected (9, H, W), got {x.shape}")
            xs.append(val_tf(torch.from_numpy(x)))
        xb = torch.stack(xs)
        f = model.gap(model.features(xb.to(device))).flatten(1)     # = CBMS B1 extract_embeddings
        out.append(f.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, EMB_DIM), np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(emb_t0, ref_csv, pids):
    """Compare our T0 embeddings with a reference CSV (img_0..img_255 + pid)."""
    ref = pd.read_csv(ref_csv).set_index("pid")
    cols = [f"img_{i}" for i in range(EMB_DIM)]
    ours = emb_t0.set_index("pid")
    if pids == ["all"]:
        pids = sorted(set(ours.index) & set(ref.index))
    rows = []
    for pid in pids:
        if pid not in ours.index or pid not in ref.index:
            rows.append(dict(pid=pid, status="missing in " + ("ours" if pid not in ours.index else "reference")))
            continue
        a = ours.loc[pid, cols].to_numpy(float)
        b = ref.loc[pid, cols].to_numpy(float)
        d = np.abs(a - b)
        rows.append(dict(pid=pid, status="ok", reference=os.path.basename(ref_csv),
                         pearson_r=float(np.corrcoef(a, b)[0, 1]), max_abs_diff=float(d.max()),
                         mean_abs_diff=float(d.mean()), max_abs_ref=float(np.abs(b).max()),
                         allclose_tol1e5=bool(np.allclose(a, b, rtol=1e-5, atol=1e-5))))
    return pd.DataFrame(rows)


# %%
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, help="step-02 output folder with <pid>_<visit>.npy")
    ap.add_argument("--weights", required=True, help="CBMS CNN state_dict (weights.pt)")
    ap.add_argument("--visits", nargs="+", default=None, help="default: every visit found")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--validate-csv", nargs="*", default=[],
                    help="CBMS embeddings CSV(s) (e.g. mri_embeddings_test.csv) to compare T0 with")
    ap.add_argument("--validate-pids", nargs="*", default=["ACRIN-6698-102212"],
                    help="pids to compare, or 'all' (every T0 pid present in the reference CSV)")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic inference); kept for uniformity")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False          # full fp32 on GPU: CPU/GPU agree to ~1e-6
    torch.backends.cuda.matmul.allow_tf32 = False
    device = resolve_device(args.device)
    out = os.path.join(args.results, "03_embeddings", args.run_name)
    os.makedirs(out, exist_ok=True)
    cfg = dict(vars(args), device_used=str(device), torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
               matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
               weights_sha256=sha256(args.weights))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    model = load_cbms_cnn(args.weights, device)
    items = list_tensors(args.tensors, args.visits)
    if items.empty:
        raise SystemExit(f"no <pid>_<visit>.npy found in {args.tensors}")
    counts = items.visit.value_counts().sort_index()
    print(f"{len(items)} tensors on {device}: " + ", ".join(f"{v}={n}" for v, n in counts.items()))

    cols = [f"img_{i}" for i in range(EMB_DIM)]
    per_visit = {}
    for visit, g in items.groupby("visit"):
        e = embed(model, g.path.tolist(), device, args.batch_size)
        df = pd.concat([g[["pid", "visit"]].reset_index(drop=True), pd.DataFrame(e, columns=cols)], axis=1)
        df.to_csv(os.path.join(out, f"embeddings_{visit}.csv"), index=False)
        per_visit[visit] = df
        print(f"  {visit}: {len(df)} embeddings -> embeddings_{visit}.csv")

    if args.validate_csv:
        if "T0" not in per_visit:
            raise SystemExit("--validate-csv needs T0 tensors")
        val = pd.concat([validate(per_visit["T0"], c, args.validate_pids) for c in args.validate_csv])
        for ref, g in val[val.status == "ok"].groupby("reference"):
            print(f"  {ref}: {len(g)} pids matched | r min {g.pearson_r.min():.6f} | "
                  f"max|diff| max {g.max_abs_diff.max():.2e} median {g.max_abs_diff.median():.2e}")
        val = val[val.status == "ok"] if (val.status == "ok").any() else val
        val.to_csv(os.path.join(out, "validation.csv"), index=False)
        print(val.to_string(index=False))
    return per_visit


if __name__ == "__main__":
    main()
