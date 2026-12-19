"""Create a tiny fake IDC download (same structure as the real I-SPY2 'uni-lateral cropped' series)
to test step 02 without real data. Tumour = bright sphere + a thin tail going up in z (so the mask
midpoint, centre_z + 2, differs from the max-area slice, centre_z); the SEG marks it
(FAKE-0 with the real VOLSER bit-flag encoding, FAKE-1 as a true fractional SEG).
FAKE-0 T3 has only a tiny tumour (< 50 voxels) at centre_z + 4, to trigger the VOI fallback
(VOI box centred on centre_z). Also writes fake_meta.csv (BreastDCEDL-like): FAKE-0 with phases
0,2,5; FAKE-1 absent (-> default phases 0,2,n_times-2 = 0,2,6); and crop/, the BreastDCEDL-like T0
crop of FAKE-0 (same images as its IDC T0, cut in z).

    python tests/make_fake_idc.py /tmp/fake_idc
"""
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, SegmentationStorage, generate_uid

IOP = [-1, 0, 0, 0, -1, 0]
N_T, N_Z, H = 8, 24, 64
VOI_HALF_Z = 9
FAKE_META = {"FAKE-0": (0, 2, 5)}
CROP_Z0 = 3         # first IDC slice of the fake crop


def fake_tumour(centre_z, tiny=False):
    """Boolean (N_Z, H, W) tumour: sphere (|z-c| <= 4) + 2x2 tail up to c+8; or a tiny 2x2x2 blob."""
    zz, yy, xx = np.mgrid[:N_Z, :H, :H]
    if tiny:
        return (zz >= centre_z + 4) & (zz <= centre_z + 5) & (yy >= 32) & (yy <= 33) & (xx >= 30) & (xx <= 31)
    sphere = ((zz - centre_z) ** 2 * 4 + (yy - 32) ** 2 + (xx - 30) ** 2) < 100
    tail = (zz > centre_z) & (zz <= centre_z + 8) & (yy >= 32) & (yy <= 33) & (xx >= 30) & (xx <= 31)
    return sphere | tail


def fake_image(tumour, t):
    """Volume (N_Z, H, W) at time t; the x gradient gives the pre-contrast phase some contrast."""
    xx = np.mgrid[:N_Z, :H, :H][2]
    return (100 + 1000 * tumour * (t > 0) * (1 + 0.1 * t) + 10 * t + xx // 4).astype(np.uint16)


def make_crop(root, pid, phases, centre_z):
    """BreastDCEDL-like crop (Zenodo folder names) of one T0; returns its metadata row."""
    tumour = fake_tumour(centre_z)
    cut = slice(CROP_Z0, centre_z + 11)
    for d in ("crop_min_dce", "crop_min_mask"):
        os.makedirs(os.path.join(root, "crop", d), exist_ok=True)

    def save(a, d, name):
        nib.save(nib.Nifti1Image(a[cut].astype(np.float64), np.eye(4)),
                 os.path.join(root, "crop", d, f"{pid}_spy2_vis1_{name}.nii.gz"))
    for t in phases:
        save(fake_image(tumour, t), "crop_min_dce", f"dce_aqc_{t}")
    save(tumour, "crop_min_mask", "mask")
    z = np.where(tumour[cut].any(axis=(1, 2)))[0]
    return dict(pid=pid, pre=phases[0], post_early=phases[1], post_late=phases[2], n_times=N_T,
                slice_thick=2.0, xy_spacing=0.6055, mask_start=z.min(), mask_end=z.max(),
                tum_vol=tumour.sum() * 0.6055 ** 2 * 2.0, dataset="spy2", test=0)


def _base(sop_class):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = sop_class
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = generate_uid()
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.Rows = ds.Columns = H
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    return ds


def make_visit(root, pid, visit, z0, centre_z, rng, encoding="volser_bitmap", tiny=False):
    study, s_dce, s_seg = generate_uid(), generate_uid(), generate_uid()
    dce_dir = os.path.join(root, pid, study, f"MR_{s_dce}")
    seg_dir = os.path.join(root, pid, study, f"SEG_{s_seg}")
    os.makedirs(dce_dir)
    os.makedirs(seg_dir)
    zz, yy, xx = np.mgrid[:N_Z, :H, :H]
    tumour = fake_tumour(centre_z, tiny)
    imgs = [fake_image(tumour, t) for t in range(N_T)]
    # z positions: with IOP [-1,0,0,0,-1,0] the normal is +z, so position = z coordinate
    zpos = [z0 + 2.0 * i for i in range(N_Z)]
    order = rng.permutation(N_T * N_Z)          # files in random order, like a real download
    for n, idx in enumerate(order):
        t, z = divmod(int(idx), N_Z)
        ds = _base(MRImageStorage)
        ds.Modality = "MR"
        ds.ImageOrientationPatient = IOP
        ds.ImagePositionPatient = [10.0, 20.0, zpos[z]]
        ds.PixelSpacing = [0.6055, 0.6055]
        ds.SliceThickness = 2
        ds.TemporalPositionIdentifier = t
        ds.NumberOfTemporalPositions = N_T - 1
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelData = imgs[t][z].tobytes()
        ds.save_as(os.path.join(dce_dir, f"{n:04d}.dcm"), enforce_file_format=True)
    seg = _base(SegmentationStorage)
    seg.Modality = "SEG"
    seg.SegmentationType = "FRACTIONAL"
    seg.MaximumFractionalValue = 255
    seg.BitsAllocated, seg.BitsStored, seg.HighBit = 8, 8, 7
    seg.NumberOfFrames = N_Z
    shared = Dataset()
    po = Dataset()
    po.ImageOrientationPatient = IOP
    shared.PlaneOrientationSequence = Sequence([po])
    seg.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = []
    for z in reversed(range(N_Z)):              # frames in reverse order, to test the mapping
        fg, pp = Dataset(), Dataset()
        pp.ImagePositionPatient = [10.0, 20.0, zpos[z]]
        fg.PlanePositionSequence = Sequence([pp])
        frames.append(fg)
    seg.PerFrameFunctionalGroupsSequence = Sequence(frames)
    if encoding == "volser_bitmap":
        # like the real I-SPY2 Analysis Mask: exclusion bit flags, tumour = 0, 32 = outside VOI
        seg.ContentDescription = "Bit-map mask of SER tumor segmentation"
        voi = (np.abs(zz - centre_z) <= VOI_HALF_Z) & (np.abs(yy - 32) <= 14) & (np.abs(xx - 30) <= 14)
        flags = np.where(voi, 0, 32 | 16 | 1) + np.where(voi & ~tumour, 1, 0)
        seg.PixelData = flags[::-1].astype(np.uint8).tobytes()
    else:
        seg.PixelData = (tumour[::-1].astype(np.uint8) * 255).tobytes()
    seg.save_as(os.path.join(seg_dir, "seg.dcm"), enforce_file_format=True)
    return [dict(PatientID=pid, visit=visit, series_type=t, collection_id="fake", StudyInstanceUID=study,
                 SeriesInstanceUID=s, SeriesDescription="", instanceCount=n, series_size_MB=0.1)
            for t, s, n in [("dce", s_dce, N_T * N_Z), ("mask", s_seg, 1)]]


def main(root):
    rng = np.random.default_rng(0)
    rows = []
    for p in range(2):
        for v, (z0, cz) in zip(["T0", "T1", "T2", "T3"], [(-70, 8), (-90, 10), (-100, 11), (-75, 9)]):
            # FAKE-0: real I-SPY2 VOLSER bitmap encoding; FAKE-1: true fractional occupancy
            enc = "volser_bitmap" if p == 0 else "fractional"
            rows += make_visit(root, f"FAKE-{p}", v, z0, cz, rng, encoding=enc,
                               tiny=(p == 0 and v == "T3"))
    pd.DataFrame(rows).to_csv(os.path.join(root, "manifest.csv"), index=False)
    pd.DataFrame([make_crop(root, pid, ph, centre_z=8) for pid, ph in FAKE_META.items()]   # 8 = T0 centre
                 ).to_csv(os.path.join(root, "fake_meta.csv"), index=False)
    print("fake IDC written to", root)


if __name__ == "__main__":
    main(sys.argv[1])
