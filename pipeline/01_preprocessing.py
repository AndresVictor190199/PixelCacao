"""
01_preprocessing.py
===================
Converts the raw single-band images of the DJI Mavic 3M into a
multispectral REFLECTANCE cube, co-registered band to band.

Mavic 3M bands:
    G   550 nm +/- 16
    R   650 nm +/- 16
    RE  730 nm +/- 16
    NIR 860 nm +/- 26
Resolution: 2592 x 1944, 16 bits, single-channel TIFF.

M3M file naming:
    DJI_YYYYMMDDHHMMSS_NNNN_MS_G.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_R.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_RE.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_NIR.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_D.JPG        <- RGB

Radiometric strategy adopted:
    NO calibration panel was used in any of the 4 processed visits
    (fixed mount on a ladder, no panel in the field). The pipeline uses
    process_capture(..., mode="no_panel"): each band is normalized by its
    own gain x exposure time and then by the irradiance read from the XMP
    (see dn_to_pseudo_reflectance() and Irradiance in step 1.1), giving
    RELATIVE reflectance, not absolute. The "panel" mode (one-point
    empirical line method, below) is still implemented in case a panel is
    taken to the field in the future, but it is not used in this
    comparison.

Requirements:
    pip install numpy opencv-python tifffile matplotlib

Author: Victor Berrazueta.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import tifffile

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

BANDS = ["G", "R", "RE", "NIR"]           # fixed order throughout the pipeline
REFERENCE_BAND = "NIR"                    # base band for co-registration

# Saturation threshold (raw DN, 16 bits, maximum possible = 65535). A
# pixel with DN above this is considered saturated -- the sensor "fell
# short" and the real reflectance was higher than it could record.
# Confirmed in your data: the RE band can have up to 12% of the image
# saturated in low-light captures (high gain). Those pixels are marked as
# NaN and excluded from every later calculation -- there is no way to
# "correct" a saturated value, the real information was already lost in
# the sensor.
SATURATION_THRESHOLD = 60000

# Path to the exiftool executable, resolved in this order:
#   1. the EXIFTOOL environment variable, if set (full path to the exe);
#   2. "exiftool" on the system PATH (check with "exiftool -ver");
#   3. ~/exiftool/exiftool.exe, where it is installed on the original
#      Windows workstation of the project.
def _find_exiftool():
    if os.environ.get("EXIFTOOL"):
        return os.environ["EXIFTOOL"]
    on_path = shutil.which("exiftool")
    if on_path:
        return on_path
    return str(Path.home() / "exiftool" / "exiftool.exe")


EXIFTOOL_PATH = _find_exiftool()

# Nominal reflectance of the calibration panel in each band.
# ---> REPLACE with the values from YOUR panel's certificate. <---
# A laboratory Spectralon panel comes with a table per wavelength; the
# panel that ships with the M3M comes with a single approximate value.
RHO_PANEL = {"G": 0.508, "R": 0.507, "RE": 0.506, "NIR": 0.505}


# Black level. Confirmed in your real metadata: 3200, identical and
# stable in the 11 captures reviewed so far (3 missions + 8 plants of
# Mission 1). If at some point you see a different value in
# dump_metadata(), it is the sign that the sensor was recalibrated and
# this must be updated -- or better, read it per file instead of assuming
# it fixed.
BLACK_LEVEL_DEFAULT = 3200.0


# --------------------------------------------------------------------------
# STEP 1.1 - METADATA INSPECTION
# --------------------------------------------------------------------------

def dump_metadata(tif_path):
    """
    Prints all the EXIF/XMP tags of an image.

    Run it ONCE on one of your images before anything else. DJI does not
    document the names of its tags consistently and they change between
    firmwares, so you have to look at them, not assume them.

    Requires exiftool installed:
        sudo apt install libimage-exiftool-perl
        pip install pyexiftool

    Tags of interest:
        BlackLevel / BlackCurrent  -> sensor black level
        VignettingData             -> coefficients of the vignetting polynomial
        SensorGain, ExposureTime   -> only if you do NOT use a panel in frame
        Irradiance                 -> reading of the top light sensor
        CaptureUUID                -> groups the 4 bands of the same capture
    """
    output = subprocess.run(
        [EXIFTOOL_PATH, "-j", "-G", str(tif_path)],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(output.stdout)[0]
    for key, value in sorted(meta.items()):
        print(f"{key:55s} = {value}")
    return meta


def read_irradiance(tif_path):
    """
    Reads the value of the XMP tag 'Irradiance' of ONE band of ONE capture.

    Each TIFF carries its OWN value (the M3M sunlight sensor filters by the
    same 4 bands as the camera), so it must be read band by band, not once
    per capture.

    IMPORTANT (see your metadata: 'Is Normalized: 0'): this number is NOT
    in physical units (it is not W/m2). It is an internal sensor scale,
    consistent across your own images, but meaningless outside that
    ecosystem. It works as a RELATIVE CORRECTION FACTOR between captures
    (dividing by it compensates changes in ambient light from one visit to
    another), not as a solar irradiance measurement you can cite in
    physical units in the paper.

    Returns None if the tag does not exist in the file (badly captured
    band, sun sensor without a valid reading, etc.) so you can detect it
    and decide what to do with that particular capture.
    """
    output = subprocess.run(
        [EXIFTOOL_PATH, "-XMP:Irradiance", "-s3", str(tif_path)],
        capture_output=True, text=True, check=True,
    )
    text = output.stdout.strip().splitlines()
    if not text:
        return None
    return float(text[0])


def read_camera_parameters(tif_path):
    """
    Reads SensorGain and ExposureTime (XMP, in microseconds) of ONE band.

    Why this is needed BEFORE dividing by Irradiance: the raw DN already
    comes amplified by the gain that auto-exposure chose for that specific
    capture (in your 3 missions: 3.55, 8.58 and 11.38 - up to 3.2x
    difference). If you divide the DN directly by Irradiance without first
    discounting that gain, you would be correcting the illumination TWICE
    inconsistently: once because the camera already auto-compensated when
    capturing, and again because Irradiance corrects for the same change
    of light. The DN must be put on a "per unit of gain and time" scale
    before the second step:

        DN_normalized = (DN - BlackLevel) / (SensorGain * ExposureTime)
        pseudo_reflectance = DN_normalized / Irradiance

    In your data the ExposureTime (shutter) stayed fixed at 1/500 in the
    3 missions -- only the gain compensated -- but do not assume it will
    always be so; that is why it is read and used explicitly.

    Returns (sensor_gain, exposure_time_us) or (None, None) if missing.
    """
    output = subprocess.run(
        [EXIFTOOL_PATH, "-XMP:SensorGain", "-XMP:ExposureTime", "-s3", str(tif_path)],
        capture_output=True, text=True, check=True,
    )
    values = output.stdout.strip().splitlines()
    if len(values) < 2:
        return None, None
    return float(values[0]), float(values[1])


# --------------------------------------------------------------------------
# STEP 1.2 - READING AND FLAT CORRECTION
# --------------------------------------------------------------------------

def read_band(tif_path):
    """Reads a 16-bit single-band TIFF and returns it as float64."""
    img = tifffile.imread(str(tif_path)).astype(np.float64)
    if img.ndim != 2:
        raise ValueError(f"{tif_path} is not single-band (shape={img.shape})")
    return img


def build_flat_field(uniform_paths, black_level=BLACK_LEVEL_DEFAULT):
    """
    Builds a per-pixel gain map (flat field) empirically.

    Why empirical and not the DJI polynomial: the exact convention of
    VignettingData (coefficient order, optical center, radius
    normalization) is not reliably documented and getting it wrong
    introduces a systematic radial error that is hard to detect.

    HOW TO CAPTURE THE UNIFORM IMAGES:
        Fill the whole frame with a surface of uniform brightness (the
        calibration panel very close, or a matte white card under
        homogeneous diffuse light). Take 10 slightly shifted images and
        average them. Repeat per band.

    Returns: map normalized to mean 1.0. The image is DIVIDED by it.
    """
    accumulated = None
    for path in uniform_paths:
        img = read_band(path) - black_level
        accumulated = img if accumulated is None else accumulated + img
    average = accumulated / len(uniform_paths)
    average = cv2.GaussianBlur(average, (0, 0), sigmaX=25)   # smooths noise
    return average / np.mean(average)


def correct_flat(img_dn, flat_field=None, black_level=BLACK_LEVEL_DEFAULT):
    """Subtracts the black level and applies flat field. Returns corrected DN."""
    img = img_dn - black_level
    if flat_field is not None:
        img = img / flat_field
    return np.clip(img, 1e-6, None)


# --------------------------------------------------------------------------
# STEP 1.3 - CO-REGISTRATION BETWEEN BANDS
# --------------------------------------------------------------------------

def _gradient_map(img):
    """
    Prepares an image for inter-band alignment.

    The bands have very different intensities (a leaf is dark in R and
    bright in NIR), so correlating intensities directly fails. The
    gradient magnitude is comparable: the EDGES are in the same place in
    all bands.

    NOTE ON NaN: saturated pixels arrive marked as NaN (see
    SATURATION_THRESHOLD). A single NaN ruins min()/max() of the WHOLE
    image, not just of that pixel -- that is why they are replaced here
    by the median, ONLY for this internal alignment calculation. The
    original array (with its real NaN) remains intact and is the one used
    afterwards for the actual warp, so saturated pixels are still excluded
    from the final result -- this only prevents them from breaking the
    search for the geometric transformation.
    """
    if np.isnan(img).any():
        img = np.where(np.isnan(img), np.nanmedian(img), img)
    norm = (img - img.min()) / (img.max() - img.min() + 1e-9)
    norm = (norm * 255).astype(np.uint8)
    norm = cv2.equalizeHist(norm)
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return (mag / (mag.max() + 1e-9)).astype(np.float32)


def align_to_reference(img_ref, img_mov, roi=None, n_iter=800, eps=1e-7):
    """
    Aligns img_mov onto img_ref with ECC and a homography model.

    Homography (not just translation) because at 2-3 m distance the
    parallax between the four cameras also produces a small but real
    change of scale and perspective.

    IMPORTANT: the homography assumes the scene is approximately planar.
    In your setup that means the leaves you want to measure must be at
    similar depths. If the plant is very three-dimensional, align the
    plane of the leaf of interest well and discard the rest of the image.

    roi : (x, y, w, h) optional. Restricts the CALCULATION of the
        transformation to this sub-region (the result is then applied to
        the WHOLE image, not only to the crop).

        Why it is needed: if the background has more texture/contrast than
        the leaves (fabric-patterned background vs. smooth leaf) AND is
        also at a different depth from the plant, the ECC optimizer tends
        to "spend" the fit on aligning the background well -- which
        dominates the gradient signal -- and sacrifices precision exactly
        where it matters: inside the leaf. Confirmed in your data: the
        captures with low ECC showed the inverted pattern (leaves with
        CI_RE close to 0, background with high CI_RE), consistent with RE
        misaligned specifically over the plant.
        Restricting the calculation to an ROI centered on the plant forces
        the algorithm to optimize for the area that really matters.

    Returns: (aligned_image, warp_matrix, correlation_coef)
    """
    if roi is not None:
        x, y, w_roi, h_roi = roi
        ref_calc = img_ref[y:y + h_roi, x:x + w_roi]
        mov_calc = img_mov[y:y + h_roi, x:x + w_roi]
    else:
        x, y = 0, 0
        ref_calc, mov_calc = img_ref, img_mov

    ref_g = _gradient_map(ref_calc)
    mov_g = _gradient_map(mov_calc)
    warp = np.eye(3, dtype=np.float32)
    criterion = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n_iter, eps)
    cc, warp_local = cv2.findTransformECC(
        ref_g, mov_g, warp, cv2.MOTION_HOMOGRAPHY, criterion, None, 5
    )

    if roi is not None:
        # the matrix was computed in LOCAL coordinates of the crop (origin
        # at the corner of the ROI, not of the full image) -- it must be
        # translated to full-image coordinates before applying it, or the
        # result ends up shifted by (x, y).
        T = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float32)
        T_inv = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float32)
        warp_full = T @ warp_local @ T_inv
    else:
        warp_full = warp_local

    h, w = img_ref.shape
    aligned = cv2.warpPerspective(
        img_mov, warp_full, (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan,
    )
    return aligned, warp_full, cc


# --------------------------------------------------------------------------
# STEP 1.4 - CONVERSION TO REFLECTANCE WITH PANEL IN FRAME
# --------------------------------------------------------------------------

def select_panel_roi(img_to_show):
    """
    Opens a window for you to mark the panel rectangle with the mouse.
    Returns (x, y, w, h). Use a crop of the CENTER of the panel, without
    edges or self-shadows.
    """
    vis = img_to_show.copy()
    vis = (vis - np.nanmin(vis)) / (np.nanmax(vis) - np.nanmin(vis) + 1e-9)
    vis = (vis * 255).astype(np.uint8)
    roi = cv2.selectROI("Mark the panel and press ENTER", vis, showCrosshair=True)
    cv2.destroyAllWindows()
    return roi


def dn_to_reflectance(dn_corrected, panel_roi, rho_panel):
    """
    One-point empirical line method.

        rho_target = rho_panel * DN_target / DN_panel

    Valid because panel and target share the same capture: exposure, gain
    and irradiance are identical and cancel out in the ratio.

    If you use TWO panels (one dark and one bright), replace this with a
    two-point linear regression: rho = m * DN + b. The term b captures the
    stray light, which indoors is not negligible.
    """
    x, y, w, h = panel_roi
    dn_panel = np.median(dn_corrected[y:y + h, x:x + w])
    if dn_panel <= 0:
        raise ValueError("panel DN <= 0: check the black level or the ROI")
    return dn_corrected * (rho_panel / dn_panel)


def dn_to_pseudo_reflectance(dn_corrected, exposure=None, irradiance=None):
    """
    Alternative for when you do NOT have a calibration panel in the scene.

    Without a panel an ABSOLUTE reflectance factor (0-1, physically
    comparable with any other sensor or study) cannot be obtained. What can
    be obtained is a value PROPORTIONAL to reflectance, enough to compute
    ratio-type indices (CI_RE, NDRE, etc.), as long as you control these
    two sources of error, neither of which requires a panel:

    1. EXPOSURE (parameter 'exposure'). The 4 cameras of the M3M can
       auto-expose independently. If ISO or shutter time differ between
       bands of the same capture, that gain difference leaks into the
       index as if it were real leaf signal.
       Read ISO and ExposureTime with dump_metadata() and normalize:
           DN_normalized = DN / (ISO * shutter_time_seconds)

    2. IRRADIANCE (parameter 'irradiance'). If your XMP metadata have an
       'Irradiance' or 'SunSensor' value (integrated sunlight sensor of
       the M3M, check it with dump_metadata()), dividing by that value
       compensates changes in AMBIENT light between captures and between
       visits. This is what DJI Terra / ODM call 'camera+sun'
       calibration. It does not give absolute reflectance, but it is
       substantially better than nothing for comparing between visits.

    Without EITHER of the two corrections, the result is only comparable
    WITHIN the same capture (lit vs. shaded area of the same leaf) or
    between consecutive captures under a stable sky. Do not use it to
    compare between different visits without at least the irradiance
    correction, or any temporal trend you see may be illumination, not
    plant physiology.
    """
    img = dn_corrected.astype(np.float64)
    if exposure is not None:
        img = img / exposure
    if irradiance is not None:
        img = img / irradiance
    return img


# --------------------------------------------------------------------------
# STEP 1.5 - ORCHESTRATOR
# --------------------------------------------------------------------------

def process_capture(folder, prefix, flat_fields=None, output=None,
                    mode="no_panel", panel_roi=None):
    """
    Processes the 4 bands of ONE capture and returns the reflectance cube
    (or pseudo-reflectance, depending on the mode).

    Parameters
    ----------
    folder   : Path to the folder with the TIFFs
    prefix   : common part of the name, e.g. "DJI_20260706123639_0002_MS"
    flat_fields : dict {band: array} or None
    output   : Path of the output .npy, or None
    mode     : "no_panel" (default, your current case) or "panel".
        "no_panel": normalizes each band by its own gain/exposure time
            (XMP SensorGain, ExposureTime) and then by its Irradiance --
            exactly what the analysis of your 24 captures validates: the
            illumination DOES change substantially between visits (up to
            4x), but is stable within the same session (~8% variation
            among your 8 plants of Mission 1).
            Gives RELATIVE reflectance, valid for comparing between
            visits, not absolute physical reflectance.
        "panel": the original method with a calibration panel in frame.
            Use it from the moment you start taking a panel to the field.
    panel_roi : (x, y, w, h), only used if mode="panel".

    Returns
    -------
    cube : ndarray (H, W, 4) of reflectance (or pseudo-reflectance),
           order [G, R, RE, NIR]
    """
    folder = Path(folder)
    raw = {}
    for band in BANDS:
        path = folder / f"{prefix}_{band}.TIF"
        ff = flat_fields.get(band) if flat_fields else None
        dn_raw = read_band(path)

        saturated = dn_raw >= SATURATION_THRESHOLD
        if saturated.any():
            pct = 100 * saturated.sum() / saturated.size
            print(f"  WARNING: {band} has {saturated.sum():,} saturated "
                  f"pixels ({pct:.2f}%) -- excluded (NaN)")

        corrected = correct_flat(dn_raw, ff)
        corrected[saturated] = np.nan
        raw[band] = corrected

    # Co-registration: all bands are brought to the frame of the reference.
    ref = raw[REFERENCE_BAND]

    # alignment_roi: by default, the transformation is computed ONLY over
    # the central 60% of the image (discards a 20% margin per side), so
    # that the background -- which usually has more texture and is at a
    # different depth from the plant -- does not dominate the fit at the
    # cost of precision inside the leaf. The resulting transformation is
    # then applied to the whole image anyway, this only changes WHERE the
    # error to minimize is measured.
    h_img, w_img = ref.shape
    margin = 0.20
    alignment_roi = (
        int(w_img * margin), int(h_img * margin),
        int(w_img * (1 - 2 * margin)), int(h_img * (1 - 2 * margin)),
    )

    aligned = {REFERENCE_BAND: ref}
    for band in BANDS:
        if band == REFERENCE_BAND:
            continue
        img, _, cc = align_to_reference(ref, raw[band], roi=alignment_roi)
        print(f"  {band:3s} -> {REFERENCE_BAND}: ECC correlation = {cc:.4f} "
              f"(computed over central ROI)")
        if cc < 0.5:
            print(f"  WARNING: poor alignment in {band}. Check manually.")
        aligned[band] = img

    if mode == "panel":
        if panel_roi is None:
            roi = select_panel_roi(aligned[REFERENCE_BAND])
        else:
            roi = panel_roi
        print(f"  panel ROI = {roi}")
        cube = np.dstack([
            dn_to_reflectance(aligned[b], roi, RHO_PANEL[b]) for b in BANDS
        ])

    elif mode == "no_panel":
        layers = []
        for b in BANDS:
            band_path = folder / f"{prefix}_{b}.TIF"
            gain, exp_us = read_camera_parameters(band_path)
            irr = read_irradiance(band_path)
            if gain is None or irr is None:
                raise ValueError(
                    f"Missing exposure/irradiance metadata in {band_path}. "
                    "Check with dump_metadata()."
                )
            layers.append(dn_to_pseudo_reflectance(
                aligned[b], exposure=gain * exp_us, irradiance=irr
            ))
            print(f"  {b:3s}: gain={gain:.3f}  exposure_us={exp_us:.0f}  "
                  f"irradiance={irr:.2f}")
        cube = np.dstack(layers)

    else:
        raise ValueError(f"unknown mode: '{mode}' (use 'panel' or 'no_panel')")

    if output:
        np.save(str(output), cube)
        print(f"  saved: {output}")
    return cube


if __name__ == "__main__":
    # ---- Typical use ----
    # 1) Inspect the metadata once:
    # dump_metadata("data/DJI_..._MS_NIR.TIF")
    #
    # 2) Build the flat fields (once per session/configuration):
    # ff = {b: build_flat_field(sorted(Path("flat").glob(f"*_{b}.TIF")))
    #       for b in BANDS}
    # np.savez("flat_fields.npz", **ff)
    #
    # 3) Process each capture:
    # ff = dict(np.load("flat_fields.npz"))
    # cube = process_capture("data", "DJI_20260803120000_0012_MS",
    #                        flat_fields=ff, output="cubes/capture_0012.npy")
    pass
