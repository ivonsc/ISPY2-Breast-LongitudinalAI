"""Read I-SPY2 IDC series (cropped DCE + FTV analysis SEG) and build the CBMS-style 2.5D input.

Observed structure (IDC, 'uni-lateral cropped'):
  - DCE: one MR series per visit, single-frame files, 8 temporal positions (0 = pre-contrast)
    x ~80 slices, 256x256.
  - Mask: one multi-frame SEG (FRACTIONAL), one frame per slice, same 256x256 grid. Its values are
    VOLSER exclusion bit flags, not fractions: tumour (FTV) = value 0 (see `seg_encoding`).
Only the files actually needed (n_phases x k slices) are read with pixels.
Phases are per patient (BreastDCEDL pre/post_early/post_late), not raw 0,1,2: see 02_precompute_tensors.py.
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


def seg_encoding(ds):
    """'volser_bitmap' for the I-SPY2 VOLSER 'Analysis Mask', otherwise 'fractional'/'binary'.

    The I-SPY2 Analysis Mask is stored as a FRACTIONAL SEG (MaximumFractionalValue=255) but its
    values are NOT occupancy fractions: they are exclusion bit flags (ContentDescription
    'Bit-map mask of SER tumor segmentation'). Observed values: {0,1,2,17,32,33,34,49}; bit 32 =
    outside the rectangular VOI, bits 1/2/16 = other FTV exclusion criteria. A voxel belongs to the
    tumour (FTV) iff no exclusion bit is set, i.e. value == 0.
    """
    desc = (str(getattr(ds, "ContentDescription", "")) + " " + str(getattr(ds, "SeriesDescription", ""))).lower()
    if "bit-map" in desc or ("volser" in desc and "analysis mask" in desc):
        return "volser_bitmap"
    return "fractional" if getattr(ds, "SegmentationType", "BINARY") == "FRACTIONAL" else "binary"


def read_seg(folder, positions, normal_ref=None, encoding="auto", return_voi=False):
    """Read the SEG mask and return a boolean array (n_slices, H, W) aligned to `positions`
    (sorted slice positions of the DCE). `encoding`: auto | volser_bitmap | fractional | binary.

    With return_voi=True returns (tumour, voi): `voi` is the VOLSER rectangular VOI (voxels without
    bit 32), or None when the SEG is not a VOLSER bitmap."""
    files = [os.path.join(folder, f) for f in os.listdir(folder)]
    ds = pydicom.dcmread(files[0])
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    if encoding == "auto":
        encoding = seg_encoding(ds)
    voi_frames = None
    if encoding == "volser_bitmap":
        fg_frames = frames == 0                      # no exclusion flag set -> tumour (FTV)
        voi_frames = (frames & 32) == 0              # bit 32 = outside the VOI box
    else:
        maxval = float(getattr(ds, "MaximumFractionalValue", 1)) if encoding == "fractional" else 1.0
        fg_frames = (frames.astype(float) / maxval) >= 0.5
    shared = ds.get("SharedFunctionalGroupsSequence", [None])[0]
    iop = None
    if shared is not None and "PlaneOrientationSequence" in shared:
        iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, dtype=float)
    if iop is None:
        iop = normal_ref
    normal = np.cross(iop[:3], iop[3:])
    positions = np.asarray(positions)
    mask = np.zeros((len(positions),) + frames.shape[1:], dtype=bool)
    voi = None if voi_frames is None else np.zeros_like(mask)
    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        pos = float(np.dot(normal, np.array(fg.PlanePositionSequence[0].ImagePositionPatient, dtype=float)))
        z = int(np.argmin(np.abs(positions - pos)))
        mask[z] |= fg_frames[i]
        if voi is not None:
            voi[z] |= voi_frames[i]
    return (mask, voi) if return_voi else mask


def default_phases(n_times):
    """Phases for a patient without BreastDCEDL metadata: pre=0, early=2, late=n_times-2."""
    return (0, 2, n_times - 2)


MIN_FTV_ML = 0.5   # fixed on 2026-12-13 after visual inspection of 1 patient, before any pCR result; not tuned


def choose_slice(mask, rule, voi=None, min_voxels=50, min_ftv_ml=0.0, voxel_ml=None):
    """Pick the centre slice of the 2.5D input.

    rule='mask_midpoint': (z_start + z_end) // 2 of the tumour mask (CBMS rule, used for T0).
    rule='max_area':      slice with the largest tumour area (T1-T3).
    The centre of the VOI box ((first + last VOI slice) // 2) is used instead, and the rule becomes
    'voi_fallback', if the whole mask has < min_voxels voxels (technical minimum) or, when
    voxel_ml is given, an FTV < min_ftv_ml millilitres (methodological threshold, MIN_FTV_ML).
    Returns (z, rule_used)."""
    if rule not in ("mask_midpoint", "max_area"):
        raise ValueError(f"unknown slice rule {rule!r}")
    n = int(mask.sum())
    too_small = n < min_voxels or (voxel_ml is not None and n * voxel_ml < min_ftv_ml)
    if too_small:
        if voi is None or not voi.any():
            raise ValueError(f"mask has {n} voxels (min {min_voxels} voxels / {min_ftv_ml} ml) "
                             "and no VOI to fall back on")
        zv = np.where(voi.any(axis=(1, 2)))[0]
        return int((zv.min() + zv.max()) // 2), "voi_fallback"
    area = mask.sum(axis=(1, 2))
    if rule == "max_area":
        return int(np.argmax(area)), "max_area"
    zs = np.where(area > 0)[0]
    return int((zs.min() + zs.max()) // 2), "mask_midpoint"


def clamp_phases(phases, available):
    """Replace every phase absent from `available` by the nearest available TemporalPositionIdentifier
    (ties -> the earlier one), e.g. late phase 6 of the T0 metadata in a later visit with positions 0-5 -> 5.
    Returns (phases, clamped). Fails if clamping would make two channels the same phase."""
    av = sorted(int(a) for a in available)
    out = tuple(p if p in av else min(av, key=lambda a: (abs(a - p), a)) for p in phases)
    if len(set(out)) < len(out):
        raise ValueError(f"missing phases {[p for p in phases if p not in av]}; clamping to {out} repeats a phase; "
                         f"available {av}")
    return out, out != tuple(phases)


def build_25d(dce_folder, seg_folder, phases=None, k=3, slice_rule="mask_midpoint", min_voxels=50,
              min_ftv_ml=MIN_FTV_ML, clamp_missing=False):
    """Return (x, mask_c, voi_c, info): x is float32 (n_phases*k, H, W) ordered
    [z-1: p0,p1,p2, z: ..., z+1: ...] exactly as the CBMS dataset; mask_c / voi_c are the tumour
    mask and VOI box at the centre slice (voi_c None if not VOLSER); info has geometry, the slice
    rule used, slice area, FTV and the phases used.
    `phases`: (pre, early, late) TemporalPositionIdentifiers; None -> default_phases(n_times).
    A requested phase absent from the series raises ValueError, unless clamp_missing=True: then it is replaced
    by the nearest available one (clamp_phases) and info['phases_clamped'] is True (T1-T3 only: the phases
    come from the T0 metadata and a few later visits have fewer temporal positions)."""
    ph, hdr = index_dce(dce_folder)
    n_times = len(ph)
    if phases is None:
        phases = default_phases(n_times)
    phases = tuple(int(p) for p in phases)
    requested = phases
    missing = [p for p in phases if p not in ph]
    if missing and clamp_missing:
        phases, _ = clamp_phases(phases, ph)
    elif missing:
        raise ValueError(f"missing phases {missing}; available {sorted(ph)}")
    positions = [pos for pos, _ in ph[phases[0]]]
    for p in phases[1:]:        # channels are indexed by slice number: every phase needs the same grid
        pp = [pos for pos, _ in ph[p]]
        if len(pp) != len(positions) or not np.allclose(pp, positions, atol=1e-3):
            raise ValueError(f"phase {p} has {len(pp)} slices / other positions than phase "
                             f"{phases[0]} ({len(positions)} slices)")
    iop = np.array(hdr.ImageOrientationPatient, dtype=float)
    mask, voi = read_seg(seg_folder, positions, normal_ref=iop, return_voi=True)
    sp = [float(v) for v in hdr.PixelSpacing]
    thick = float(getattr(hdr, "SpacingBetweenSlices", None) or hdr.SliceThickness)
    voxel_ml = sp[0] * sp[1] * thick / 1000.0
    zc, rule_used = choose_slice(mask, slice_rule, voi=voi, min_voxels=min_voxels,
                                 min_ftv_ml=min_ftv_ml, voxel_ml=voxel_ml)
    half = k // 2
    nz = len(positions)
    zs = [max(0, min(zc + o, nz - 1)) for o in range(-half, half + 1)]
    chans = []
    for z in zs:
        for p in phases:
            chans.append(pydicom.dcmread(ph[p][z][1]).pixel_array.astype(np.float32))
    x = np.stack(chans, 0)
    zm = np.where(mask.any(axis=(1, 2)))[0]
    zv = np.where(voi.any(axis=(1, 2)))[0] if voi is not None else np.array([])
    area = int(mask[zc].sum())
    info = dict(n_slices=nz, n_times=n_times,
                phase_pre=phases[0], phase_early=phases[1], phase_late=phases[2],
                phases_requested=",".join(map(str, requested)), phases_clamped=phases != requested,
                slice_rule=rule_used, z_center=zc,
                z_start=int(zm.min()) if len(zm) else -1, z_end=int(zm.max()) if len(zm) else -1,
                voi_z_start=int(zv.min()) if len(zv) else -1, voi_z_end=int(zv.max()) if len(zv) else -1,
                slice_area_px=area, slice_area_mm2=area * sp[0] * sp[1],
                ftv_voxels=int(mask.sum()), ftv_ml=float(mask.sum() * sp[0] * sp[1] * thick / 1000.0),
                pixel_spacing=sp[0], slice_thickness=thick)
    return x, mask[zc], (voi[zc] if voi is not None else None), info
