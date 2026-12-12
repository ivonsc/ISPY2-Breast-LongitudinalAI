"""Read I-SPY2 IDC series (cropped DCE + FTV analysis SEG) and build the CBMS-style 2.5D input.

Observed structure (IDC, 'uni-lateral cropped'):
  - DCE: one MR series per visit, single-frame files, 8 temporal positions (0 = pre-contrast)
    x ~80 slices, 256x256.
  - Mask: one multi-frame SEG (FRACTIONAL), one frame per slice, same 256x256 grid.
Only the files actually needed (n_phases x k slices) are read with pixels.
"""
import os

import numpy as np
import pydicom


def _slice_pos(ds):
    """Position of a slice along the slice normal (robust to orientation)."""
    iop = np.array(ds.ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return float(np.dot(normal, np.array(ds.ImagePositionPatient, dtype=float)))


def index_dce(folder):
    """Return dict phase -> list of (position, path) sorted by position, and the header of slice 0."""
    phases = {}
    first = None
    for f in os.listdir(folder):
        p = os.path.join(folder, f)
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        t = int(getattr(ds, "TemporalPositionIdentifier", 0))
        phases.setdefault(t, []).append((_slice_pos(ds), p))
        if first is None:
            first = ds
    for t in phases:
        phases[t].sort()
    return phases, first


def read_seg(folder, positions, normal_ref=None):
    """Read the SEG mask and return a boolean array (n_slices, H, W) aligned to `positions`
    (sorted slice positions of the DCE)."""
    files = [os.path.join(folder, f) for f in os.listdir(folder)]
    ds = pydicom.dcmread(files[0])
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    maxval = float(getattr(ds, "MaximumFractionalValue", 1)) \
        if getattr(ds, "SegmentationType", "BINARY") == "FRACTIONAL" else 1.0
    shared = ds.get("SharedFunctionalGroupsSequence", [None])[0]
    iop = None
    if shared is not None and "PlaneOrientationSequence" in shared:
        iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, dtype=float)
    if iop is None:
        iop = normal_ref
    normal = np.cross(iop[:3], iop[3:])
    positions = np.asarray(positions)
    mask = np.zeros((len(positions),) + frames.shape[1:], dtype=bool)
    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        pos = float(np.dot(normal, np.array(fg.PlanePositionSequence[0].ImagePositionPatient, dtype=float)))
        z = int(np.argmin(np.abs(positions - pos)))
        mask[z] |= (frames[i].astype(float) / maxval) >= 0.5
    return mask


def build_25d(dce_folder, seg_folder, phases=(0, 1, 2), k=3):
    """Return (x, info): x is float32 (n_phases*k, H, W) ordered [z-1: p0,p1,p2, z: ..., z+1: ...]
    exactly as the CBMS dataset; info has geometry and mask statistics."""
    ph, hdr = index_dce(dce_folder)
    missing = [p for p in phases if p not in ph]
    if missing:
        raise ValueError(f"missing phases {missing}; available {sorted(ph)}")
    positions = [pos for pos, _ in ph[phases[0]]]
    iop = np.array(hdr.ImageOrientationPatient, dtype=float)
    mask = read_seg(seg_folder, positions, normal_ref=iop)
    zs_mask = np.where(mask.any(axis=(1, 2)))[0]
    if len(zs_mask) == 0:
        raise ValueError("empty mask")
    z_start, z_end = int(zs_mask.min()), int(zs_mask.max())
    zc = (z_start + z_end) // 2                    # same rule as CBMS
    half = k // 2
    nz = len(positions)
    zs = [max(0, min(zc + o, nz - 1)) for o in range(-half, half + 1)]
    chans = []
    for z in zs:
        for p in phases:
            chans.append(pydicom.dcmread(ph[p][z][1]).pixel_array.astype(np.float32))
    x = np.stack(chans, 0)
    sp = [float(v) for v in hdr.PixelSpacing]
    thick = float(getattr(hdr, "SpacingBetweenSlices", None) or hdr.SliceThickness)
    info = dict(n_slices=nz, n_phases_available=len(ph), z_start=z_start, z_end=z_end, z_center=zc,
                mask_voxels=int(mask.sum()),
                mask_volume_ml=float(mask.sum() * sp[0] * sp[1] * thick / 1000.0),
                pixel_spacing=sp[0], slice_thickness=thick)
    return x, mask[zc], info
