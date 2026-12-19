"""The 4 I-SPY2 patients whose BreastDCEDL metadata `xy_spacing` is wrong (found on 2026-12-19 by comparing the
817 IDC T0 series with the metadata; the 165 patients without IDC T0 could not be checked this way).

ftv_factor = true FTV / metadata tum_vol, where the true FTV uses the DICOM PixelSpacing (the one behind the FTV
of T1-T3, so the ratios FTV_Tk / FTV_T0 are consistent):
- Two 384-px series whose metadata spacing is larger than the DICOM one: tum_vol was computed with the wrong
  spacing, factor = (DICOM / metadata) ** 2.
- Two 128-px series that BreastDCEDL upsampled x2 to 256 px without halving xy_spacing: the spacing of the 256-px
  grid is half the metadata one, but tum_vol was computed on the 128-px grid and is right, factor = 1.
The correction is only for FTV_T0. The clinical variable tum_vol stays as in CBMS (uncorrected).
"""
# pid -> (true spacing of the 256-px BreastDCEDL grid in mm, ftv_factor)
SPACING_FIX = {
    "ISPY2-208265": (0.7291666865, (0.7291666865 / 0.833333) ** 2),   # x 0.7656
    "ISPY2-627981": (0.9375, (0.9375 / 0.989583) ** 2),               # x 0.8975
    "ISPY2-726091": (1.171875 / 2, 1.0),
    "ISPY2-934459": (1.3671875 / 2, 1.0),
}


def true_spacing(pid, xy_spacing):
    """In-plane spacing (mm) of the BreastDCEDL crop of `pid`."""
    return SPACING_FIX[pid][0] if pid in SPACING_FIX else float(xy_spacing)


def ftv_t0_ml(pid, tum_vol):
    """Corrected baseline FTV (ml) from the metadata tum_vol (mm3)."""
    return float(tum_vol) / 1000.0 * (SPACING_FIX[pid][1] if pid in SPACING_FIX else 1.0)
