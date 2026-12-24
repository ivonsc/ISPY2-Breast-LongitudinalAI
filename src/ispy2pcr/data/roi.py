"""Tumour-centred ROI for the T0 tensors (diagnostic recipes of step 05c). Label-free: the window depends only on
the centroid of the central-slice mask, identical for train/val/test."""
import numpy as np


def roi_window(cy, cx, h, w, size):
    """Top-left corner (y0, x0) of a size x size window centred on (cy, cx), clamped inside an h x w image
    (if the image is smaller than the window, the window starts at 0 and the rest is padded)."""
    y0 = int(round(cy - size / 2))
    x0 = int(round(cx - size / 2))
    y0 = min(max(y0, 0), max(h - size, 0))
    x0 = min(max(x0, 0), max(w - size, 0))
    return y0, x0


def crop_roi(x, cy, cx, size):
    """(C, H, W) -> (C, size, size) around (cy, cx); padding (only if H or W < size) with the channel minimum."""
    c, h, w = x.shape
    y0, x0 = roi_window(cy, cx, h, w, size)
    out = x[:, y0:y0 + size, x0:x0 + size]
    if out.shape[1:] != (size, size):
        pad = np.broadcast_to(x.reshape(c, -1).min(1)[:, None, None], (c, size, size)).copy()
        pad[:, :out.shape[1], :out.shape[2]] = out
        out = pad
    return np.ascontiguousarray(out)


def centroid(mask):
    """(cy, cx) of a 2-D boolean mask (float pixel coordinates)."""
    yx = np.argwhere(mask)
    if not len(yx):
        raise ValueError("empty mask")
    return float(yx[:, 0].mean()), float(yx[:, 1].mean())
