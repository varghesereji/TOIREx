#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utilities for identifying, aligning, subtracting, and combining dithered
astronomical observations.

This module provides routines for processing dithered imaging and
spectroscopic observations within the TOIREx pipeline.

For spectroscopic observations, frames are grouped by dither position, the
user specifies which dither pairs to subtract, the pairs are subtracted,
and input lists are written for spectral extraction.

For imaging observations, the shift of each dithered frame is measured
either interactively from user-selected sources or automatically with
``find_shift()``. The automatic method is designed for infrared detectors
with many bad pixels and fixed detector patterns: it applies a bad-pixel
mask, flags isolated outlier pixels, can subtract the detector-fixed
pattern estimated by ``fixed_pattern()``, and registers the frames with
masked normalized cross-correlation followed by a masked sub-pixel
refinement. The aligned frames are combined into a single image, after
which an interactive World Coordinate System (WCS) calibration is
performed.

Notes
-----
Most high-level routines in this module are interactive and may prompt the
user for input, including dither subtraction instructions, reference target
selection, editing of dither positions, WCS target identification, and
editing of WCS catalogues.
"""

import numpy as np
from pathlib import Path
from collections import defaultdict

from scipy.optimize import minimize
from scipy import ndimage as ndi
from skimage import registration

import shutil
from ariastrotools import operate_process
from ariastrotools import combine_process
from ariastrotools import shifting_frame
from ariastrotools import masking_frame

from .setups import get_logger

from .utils import read_fits_data
from .utils import text_to_dict
from .utils import extract_number_from_fname
from .utils import read_txt_file
from .utils import get_filename

from .utils import open_in_editor

from .image_utils import blank_wrapped_edges

from .plottings import align_dithers

from .wcs_corrections import wcs_correction_subrot

from .instrument import instruments

# ----------------#
# Identify dither #
# ----------------#

# Helper functions


def resolve_badpixelmask(config):
    """
    Return the bad-pixel mask selected in the pipeline configuration.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration. ``config['inputs']['BADPIXMASK']`` selects
        the mask: ``'N'`` for no mask, ``'Y'`` for the instrument's default
        mask (loaded with ``instruments[DICTKW]['badpixelmask']``, where
        ``DICTKW`` is ``config['inits']['DICTKW']``), or any other value,
        which is taken as the filename of a mask.

    Returns
    -------
    ndarray, str, or None
        The loaded instrument mask for ``'Y'``, the configured filename for
        any other value, or None for ``'N'``. All three forms are accepted
        by the ``badpixelmask`` argument of ``find_shift``.

    Notes
    -----
    The instrument mask is loaded once here, so callers can reuse the result
    for many frames without reading the mask again.
    """
    mask_cfg = str(config['inputs']['BADPIXMASK']).strip()
    if mask_cfg == 'N':
        return None
    if mask_cfg == 'Y':
        dictkw = config['inits']['DICTKW']
        loader = instruments[dictkw]['badpixelmask']
        return loader() if callable(loader) else loader
    return mask_cfg   # filename or Path given in the config


def _nan_gauss(im, sigma):
    """
    Gaussian-smooth an image while ignoring NaN and infinite pixels.

    Ordinary convolution propagates a single NaN to every output pixel
    within the kernel footprint, so a few bad pixels can turn the whole
    image into NaN. This function uses normalized convolution instead:
    invalid pixels are given zero weight, and each output pixel is the
    Gaussian-weighted mean of only the valid pixels around it.

    Parameters
    ----------
    im : ndarray
        2D input image. NaN and ``inf`` values are treated as invalid.
    sigma : float
        Standard deviation of the Gaussian kernel, in pixels.

    Returns
    -------
    ndarray
        Smoothed image of the same shape as ``im``. Pixels whose
        neighbourhood contains almost no valid data (total valid weight
        below ``1e-3``) are set to NaN. Invalid input pixels that do have
        enough valid neighbours receive an interpolated value; callers
        that must keep them flagged should re-apply the mask.

    Notes
    -----
    The result is computed as::

        num = G * (im with invalid pixels set to 0)
        den = G * (validity map, 1 = valid, 0 = invalid)
        out = num / den

    where ``G *`` denotes convolution with the Gaussian kernel. ``den`` is
    the fraction of kernel weight that falls on valid pixels, so the ratio
    is a correctly normalized local mean even near bad pixels and edges.
    """
    valid = np.isfinite(im)
    num = ndi.gaussian_filter(np.where(valid, im, 0.0), sigma)
    den = ndi.gaussian_filter(valid.astype(float), sigma)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den < 1e-3] = np.nan
    return out


def _flag_spikes(img, nsigma=6.0):
    """
    Flag isolated single-pixel outliers that are not in the bad-pixel mask.

    Hot, cold, and flickering pixels missing from the supplied mask, and
    most cosmic-ray hits, are single pixels that differ strongly from
    their surroundings while their neighbours do not. Stars differ from
    the local background too, but their neighbouring pixels are also
    elevated. This function flags only the isolated kind.

    Parameters
    ----------
    img : ndarray
        2D image. NaN and ``inf`` pixels are treated as already invalid
        and are never flagged again.
    nsigma : float, optional
        Detection threshold, in units of the robust (MAD-based) standard
        deviation of the residual image. Default is 6.0.

    Returns
    -------
    ndarray of bool
        True for pixels that are valid in ``img`` but are isolated
        outliers and should be excluded.

    Notes
    -----
    A pixel is flagged when both hold:

    1. Its residual from a 5x5 median filter exceeds ``nsigma`` robust
       standard deviations (positive or negative).
    2. The median residual of its 8 neighbours is below 20% of its own
       residual, i.e. the excess is confined to that one pixel.

    One-pixel-wide bad columns or rows are also caught, because at most
    2 of the 8 neighbours lie along the defect. Defects two or more pixels
    wide are not; put those in the bad-pixel mask. With strongly
    undersampled stars (FWHM below about 2 pixels), star peaks can look
    isolated and may be flagged; raise ``nsigma`` or disable the
    auto-masking in that case.
    """
    valid = np.isfinite(img)
    filled = np.where(valid, img, _nan_gauss(img, 2.0))
    filled = np.nan_to_num(filled, nan=np.nanmedian(img))
    resid = filled - ndi.median_filter(filled, size=5)
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    nbr = ndi.median_filter(resid, footprint=ring)
    r = resid[valid]
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    return (valid
            & (np.abs(resid) > nsigma * sig)
            & (np.abs(nbr) < 0.2 * np.abs(resid)))


def _prep(img, smooth=1.0, bg_sigma=25.0):
    """
    Prepare an image for cross-correlation: remove background, then smooth.

    The large-scale background (sky gradients, residual sky level,
    large-scale flat-field errors) is estimated with a wide NaN-aware
    Gaussian and subtracted, leaving compact sources such as stars. The
    result is then lightly smoothed to suppress pixel-to-pixel noise.
    Invalid pixels stay flagged as NaN.

    Parameters
    ----------
    img : ndarray
        2D input image. NaN and ``inf`` values mark bad pixels.
    smooth : float, optional
        Sigma, in pixels, of the light smoothing applied after background
        removal. Should be small compared with the stellar FWHM.
        Default is 1.0.
    bg_sigma : float, optional
        Sigma, in pixels, of the Gaussian used to estimate the background.
        Should be several times larger than the stellar FWHM so that stars
        are not removed with the background. Default is 25.0.

    Returns
    -------
    ndarray
        High-pass filtered, smoothed image of the same shape as ``img``.
        Every pixel that was invalid in ``img`` is NaN in the output, and
        pixels with too few valid neighbours may also be NaN.

    Notes
    -----
    Background that does not move with the dither (gradients, fixed
    large-scale patterns) would otherwise dominate the correlation and bias
    the measured shift toward zero.
    """
    valid = np.isfinite(img)
    out = _nan_gauss(img - _nan_gauss(img, bg_sigma), smooth)
    out[~valid] = np.nan      # Keep bad pixels masked
    return out


def _masked_integer_shift(f1, f2, m1, m2, overlap_ratio):
    """
    Integer-pixel shift from masked normalized cross-correlation.

    Thin wrapper around ``skimage.registration.phase_cross_correlation``
    with masks, which makes the result independent of the scikit-image
    version.

    Parameters
    ----------
    f1, f2 : ndarray
        Reference and moving images, with invalid pixels set to 0.
    m1, m2 : ndarray of bool
        Validity masks (True = valid) for ``f1`` and ``f2``.
    overlap_ratio : float
        Minimum overlap fraction between the images for a shift to be
        considered.

    Returns
    -------
    ndarray
        Integer shift ``(dy, dx)`` that registers ``f2`` with ``f1``.

    Notes
    -----
    With masks, scikit-image 0.21 and earlier return only the shift array
    (unless ``return_error="always"`` is passed in 0.21), while later
    versions return a 3-tuple ``(shift, error, phasediff)``. Both forms
    are accepted here.
    """
    res = registration.phase_cross_correlation(
        f1, f2, reference_mask=m1, moving_mask=m2,
        overlap_ratio=overlap_ratio)
    shift = res[0] if isinstance(res, tuple) else res
    return np.asarray(shift, dtype=float)


def _masked_ncc(f1, m1, f2, m2, shift, min_pixels=50):
    """
    Masked normalized cross-correlation at one, possibly fractional, shift.

    ``f2`` and its validity mask are shifted by ``shift`` with bilinear
    interpolation, and the Pearson correlation coefficient with ``f1`` is
    computed over pixels that are valid in both. Any output pixel whose
    interpolation touched an invalid pixel is excluded, so bad pixels
    never contribute to the result.

    Parameters
    ----------
    f1, f2 : ndarray
        Reference and moving images, with invalid pixels set to 0.
    m1, m2 : ndarray of bool
        Validity masks (True = valid) for ``f1`` and ``f2``.
    shift : array_like
        Shift ``(dy, dx)`` applied to ``f2``, in pixels.
    min_pixels : int, optional
        Minimum number of common valid pixels required. Default is 50.

    Returns
    -------
    ncc : float
        Correlation coefficient in [-1, 1]; 1 is a perfect match. NaN if
        too few common valid pixels remain or either image is constant
        over them.
    n_used : int
        Number of pixels used.
    """
    g2 = ndi.shift(f2, shift, order=1, mode='constant', cval=0.0)
    w2 = ndi.shift(m2.astype(float), shift, order=1,
                   mode='constant', cval=0.0)

    use = m1 & (w2 > 0.999)
    n_used = int(use.sum())
    if n_used < min_pixels:
        return np.nan, n_used
    a = f1[use] - f1[use].mean()
    b = g2[use] - g2[use].mean()
    den = np.sqrt((a*a).sum() * (b*b).sum())
    return ((a*b).sum() / den if den > 0 else np.nan), n_used


def fixed_pattern(fnames, flatframe=None, nmax=15):
    """
    Estimate the detector-fixed pattern from unaligned dithered frames.

    Stars move between dithered frames, while thermal glow, residual dark
    current and flat-field errors stay at the same detector pixels. A low
    percentile of the unaligned frames, taken pixel by pixel, therefore
    contains only the fixed part. The result can be passed to ``find_shift``
    as ``fixedpattern``.

    Parameters
    ----------
    fnames : list of str or pathlib.Path
        FITS files of the dithered frames, in any order.
    flatframe : str, pathlib.Path, ndarray, callable, or None, optional
        Flat-field image, handled as in ``find_shift``. It must be the same
        flat that is later passed to ``find_shift``. If a callable is
        supplied, it is called with each filename. Default is None (frames
        used as they are, e.g. when already flat-fielded).
    nmax : int, optional
        Maximum number of frames used, spread evenly through ``fnames``, to
        limit memory use. Default is 15.

    Returns
    -------
    ndarray or None
        Fixed pattern, in the same units as the flat-fielded frames, or None
        if fewer than 3 frames are given.

    Notes
    -----
    - Each frame's median level is removed before combining, so changes in
      sky level between frames do not leak into the pattern.
    - The 25th percentile of the stack (index ``(n - 1) // 4`` of the sorted
      values) is used instead of the median. A star is kept out of the
      pattern as long as it covers a given pixel in fewer than about 75% of
      the selected frames, so groups with several frames at the same dither
      position are handled. If more of the frames than that share a single
      position, their stars leak into the pattern; do not subtract it then.
    - The slight negative offset of a low percentile is uniform across the
      detector and is removed by the background subtraction in
      ``find_shift``.
    - The dither steps must be larger than the stellar images.

    Examples
    --------
    >>> pattern = fixed_pattern(list_of_files, flatframe=masterflat)
    >>> shift, error, _ = find_shift(list_of_files[0], list_of_files[1],
    ...                              config, flatframe=masterflat,
    ...                              fixedpattern=pattern)
    """
    if len(fnames) < 3:
        return None
    pick = np.linspace(0, len(fnames) - 1, min(nmax, len(fnames)))
    stack = []
    for i in pick:
        fname = fnames[int(round(i))]
        im = np.array(read_fits_data(fname), dtype=float)
        flat = flatframe(fname) if callable(flatframe) else flatframe
        if isinstance(flat, (str, Path)):
            flat = read_fits_data(flat)
        if flat is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                im = im / flat
        stack.append(im - np.nanmedian(im))
    stack = np.array(stack)
    return np.sort(stack, axis=0)[(len(stack) - 1) // 4]
# Finding shift


def find_shift(frame_1, frame_2, config,
               flatframe=None,
               badpixelmask=None,
               auto_mask=True,
               overlap_ratio=0.5,
               fixedpattern=None
               ):
    """
    Compute the relative shift between two dithered images.

    The shift is measured in two stages, both of which exclude bad pixels.
    First, masked normalized cross-correlation (Padfield 2012) finds an
    integer-pixel shift using only pixels valid in both images, so fixed
    detector defects cannot create a spurious peak at zero shift. Second,
    the masked normalized cross-correlation coefficient is maximized over
    fractional shifts near that integer result, again using only pixels
    valid in both images, to give a sub-pixel shift. The sub-pixel value is
    accepted only if the optimizer converges within 1 pixel of the
    integer result; otherwise the integer result is returned.

    Parameters
    ----------
    frame_1 : str, pathlib.Path, or ndarray
        Reference image or path to the reference FITS file.
    frame_2 : str, pathlib.Path, or ndarray
        Moving image or path to the FITS file to be aligned with
        ``frame_1``.
    config : dict
        Pipeline configuration dictionary. The crop region is read from
        ``config['dither']['CROP']`` as a string ``"y_bottom y_top x_left
        x_right"`` (pixel indices, Python slice convention). The sub-pixel
        tolerance is ``1 / config['dither']['UPSAMPLE']`` pixel, so
        ``UPSAMPLE`` keeps its meaning as the inverse precision.
    flatframe : str, pathlib.Path, ndarray, callable, or None, optional
        Flat-field image used to normalize both input frames. If a
        callable is supplied, it must return the flat frame corresponding
        to ``frame_1``. If a filename is supplied, the FITS file is read
        automatically. Zero-valued flat pixels produce ``inf`` or NaN and
        are excluded automatically. If ``None`` (default), no flat-field
        correction is applied. Do not supply a flat if the frames are
        already flat-fielded.
    badpixelmask : str, pathlib.Path, ndarray, callable, or None, optional
        Detector bad-pixel mask applied to both images. Masked pixels are
        set to NaN and excluded from both correlation stages. If a callable
        is supplied, it must return the mask. Strongly recommended: bad
        pixels left unmasked sit at the same detector position in both
        frames and pull the result toward zero shift. If ``None``
        (default), only non-finite pixels and, when ``auto_mask`` is True,
        automatically detected isolated outliers are excluded.
    auto_mask : bool, optional
        If True (default), additionally flag isolated single-pixel outliers
        in each frame (see ``_flag_spikes``). This catches hot pixels
        missing from ``badpixelmask`` and most cosmic rays. It is a safety
        net, not a replacement for a proper bad-pixel mask.
    overlap_ratio : float, optional
        Minimum fraction of overlap between the images for a shift to be
        considered in the integer-pixel stage. Higher values reduce
        spurious matches at large shifts. Default is 0.5.
    fixedpattern : str, pathlib.Path, ndarray, callable, or None, optional
        Detector-fixed pattern (thermal glow, residual dark, flat-field
        errors) subtracted from both frames after flat-fielding, e.g. from
        ``fixed_pattern()``. If a callable is supplied, it must return the
        pattern. If ``None`` (default), nothing is subtracted.

    Returns
    -------
    shift : ndarray
        Shift ``(dy, dx)`` in pixels that must be applied to ``frame_2``
        to align it with ``frame_1``; for example,
        ``scipy.ndimage.shift(frame_2, shift)`` registers ``frame_2`` onto
        ``frame_1``. Equivalently, a star at ``(y2, x2)`` in ``frame_2`` is
        at ``(y2 + dy, x2 + dx)`` in ``frame_1``, so the stars in
        ``frame_2`` have moved by ``-shift`` relative to ``frame_1``.
        Values are sub-pixel when the refinement is accepted and integers
        when it falls back to the integer-pixel result.
    error : float
        ``1 - NCC`` at the refined shift, where NCC is the masked
        normalized cross-correlation coefficient. 0 is a perfect match;
        values near 1 mean the images barely agree. NaN if the refinement
        was rejected. (This is not the same quantity as the ``error``
        returned by ``phase_cross_correlation``.)
    diffphase : float
        Always NaN. Kept so that existing callers that unpack three values
        keep working; the global phase difference is not used for dither
        measurement.

    Notes
    -----
    - Processing order: flat-field division, fixed-pattern subtraction,
      bad-pixel masking, cropping, automatic outlier flagging, background
      removal and smoothing (NaN-aware, see ``_prep``), integer-pixel masked
      correlation, then masked sub-pixel refinement.
    - Validity masks are built with ``np.isfinite``, so both NaN (masked
      pixels) and ``inf`` (division by zero in the flat) are excluded.
    - Bad pixels are never treated as data. In the refinement, any pixel
      whose interpolated value touched a bad pixel is excluded (see
      ``_masked_ncc``). An unmasked sub-pixel correlation of zero-filled
      images was found to bias results by up to about 0.06 pixel.
    - ``skimage.registration.phase_cross_correlation`` ignores
      ``upsample_factor`` when masks are given, which is why the
      sub-pixel stage is implemented separately. The integer stage works
      with both the 1-value (scikit-image <= 0.21) and 3-value (>= 0.22)
      masked return forms.
    - The same crop is applied to both frames, so it does not change the
      measured shift.
    - Pass ``flatframe``, ``badpixelmask`` and ``fixedpattern`` by keyword.
      Passed by position, a mask can end up in the ``flatframe`` slot.

    References
    ----------
    .. [1] D. Padfield, "Masked object registration in the Fourier
           domain," IEEE Transactions on Image Processing 21(5), 2706-2718
           (2012). :DOI:`10.1109/TIP.2011.2181402`

    Examples
    --------
    >>> config = {
    ...     'dither': {
    ...         'CROP': '10 100 20 200',
    ...         'UPSAMPLE': '50'
    ...     }
    ... }
    >>> shift, error, _ = find_shift(
    ...     "image1.fits",
    ...     "image2.fits",
    ...     config,
    ...     badpixelmask=bpm
    ... )
    >>> dy, dx = shift
    """
    if flatframe is not None:
        if callable(flatframe):
            flatframe = flatframe(frame_1)
        if isinstance(flatframe, (str, Path)):
            flatframe = read_fits_data(flatframe)

    if isinstance(frame_1, (str, Path)):
        frame_1 = read_fits_data(frame_1)
    if isinstance(frame_2, (str, Path)):
        frame_2 = read_fits_data(frame_2)

    # Float copies: needed to hold NaN, and the caller's arrays stay intact.
    frame_1 = frame_1.astype(float)
    frame_2 = frame_2.astype(float)
    if flatframe is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            frame_1 = frame_1 / flatframe  # zeros in flat -> inf
            frame_2 = frame_2 / flatframe

    if fixedpattern is not None:
        if callable(fixedpattern):
            fixedpattern = fixedpattern()
        if isinstance(fixedpattern, (str, Path)):
            fixedpattern = read_fits_data(fixedpattern)
        frame_1 = frame_1 - fixedpattern
        frame_2 = frame_2 - fixedpattern

    if badpixelmask is not None:
        if callable(badpixelmask):
            badpixelmask = badpixelmask()

        frame_1 = masking_frame(frame_1, badpixelmask, method='nan')
        frame_2 = masking_frame(frame_2, badpixelmask, method='nan')

    yb, yt, xl, xr = map(int, config['dither']['CROP'].split())
    tol = 1.0 / int(config['dither']['UPSAMPLE'])
    crop_1 = np.array(frame_1[yb:yt, xl:xr])
    crop_2 = np.array(frame_2[yb:yt, xl:xr])

    if auto_mask:  # safety net
        crop_1[_flag_spikes(crop_1)] = np.nan
        crop_2[_flag_spikes(crop_2)] = np.nan

    img1, img2 = _prep(crop_1), _prep(crop_2)
    m1, m2 = np.isfinite(img1), np.isfinite(img2)  # rejects NaN and inf
    f1, f2 = np.where(m1, img1, 0.0), np.where(m2, img2, 0.0)

    # Stage 1: robust integer shift, bad pixels excluded
    coarse = _masked_integer_shift(f1, f2, m1, m2, overlap_ratio)

    # Stage 2: sub-pixel refinement (bad pixels still excluded).
    def cost(s):
        ncc, _ = _masked_ncc(f1, m1, f2, m2, s)
        return 1.0 if not np.isfinite(ncc) else -ncc

    simplex = np.array([coarse, coarse + [0.5, 0.0], coarse + [0.0, 0.5]])
    res = minimize(cost, coarse, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex,
                                xatol=tol,
                                fatol=1e-8, maxiter=200))

    if not res.success or np.any(np.abs(res.x - coarse) > 1.0):
        return coarse, np.nan, np.nan  # refinement unreliable: keep integer
    return res.x, 1.0 + res.fun, np.nan

# ---------------------------- #
# Common functions for dithers #
# ---------------------------- #


def dithers_and_groups(groups_dithers_list):
    """
    Organize ``[group, dither]`` pairs into a mapping from group to dithers.

    Parameters
    ----------
    groups_dithers_list : list of sequence
        Two-element lists or tuples ``[group, dither]``.

    Returns
    -------
    collections.defaultdict
        Mapping from each group identifier to the list of its dither
        numbers, in input order.

    Examples
    --------
    >>> dithers_and_groups([[1, 0], [1, 1], [2, 0]])
    defaultdict(<class 'list'>, {1: [0, 1], 2: [0]})
    """
    groups_dithers_dict = defaultdict(list)
    for sublist in groups_dithers_list:
        groups_dithers_dict[sublist[0]].append(sublist[1])
    return groups_dithers_dict


def get_dithers(opdir, mode="S"):
    """
    Find the observing groups, and their dithers, from the dither text files.

    Parameters
    ----------
    opdir : pathlib.Path
        Output directory containing the ``Clean_frame_group*`` text files.
    mode : {'S', 'P'}, optional
        ``'S'`` (spectroscopy, default) reads files matching
        ``Clean_frame_group*_d*.txt``, one per group and dither position.
        ``'P'`` (photometry) reads files matching
        ``Clean_frame_group*_dFull.txt``, one per group.

    Returns
    -------
    collections.defaultdict or list
        For ``mode='S'``, a mapping from group number to the list of its
        dither numbers (see ``dithers_and_groups``). For ``mode='P'``, a
        list of group numbers.

    Notes
    -----
    Group and dither numbers are parsed from the filenames with
    ``extract_number_from_fname``.
    """
    if mode == "P":
        dithertxt_fname = "Clean_frame_group*_dFull.txt"
    elif mode == "S":
        dithertxt_fname = "Clean_frame_group*_d*.txt"
    dither_txtfiles = list(opdir.glob(dithertxt_fname))
    groups_dithers = []

    for group in dither_txtfiles:
        if mode == "S" and group.name.endswith("_dFull.txt"):
            continue
        # Extract the group and dither indices from the filename.
        # For phtometry, there will be only group number.
        numbers = extract_number_from_fname(group.name)
        if mode == "P":
            groups_dithers.append(numbers[0])
        elif mode == "S":
            groups_dithers.append(numbers)
    if mode == "P":
        return groups_dithers
    elif mode == "S":
        return dithers_and_groups(groups_dithers)


def show_ditherpos(dither_dict, shift_dict,
                   txtfilename, config):
    """
    Write the dither positions and shifts to a text file, let the user edit
    them, and read them back.

    Each line of the file has the form::

        dither_id filename y_shift x_shift

    with the shifts rounded to the nearest integer pixel. If
    ``config['dither']['SHOW_DITHERPOS']`` is ``'Y'``, the file is opened in
    an editor with ``open_in_editor()`` before it is read back, so shifts can
    be corrected, or lines deleted to drop frames. Blank lines are ignored.

    Parameters
    ----------
    dither_dict : dict
        Mapping from dither identifier to frame filename.
    shift_dict : dict
        Mapping from dither identifier to its ``[y_shift, x_shift]`` shift
        in pixels.
    txtfilename : str or pathlib.Path
        Text file used to display and edit the dither positions and shifts.
        It is overwritten.
    config : dict or configparser.ConfigParser
        Pipeline configuration; ``config['dither']['SHOW_DITHERPOS']``
        controls whether the editor is opened, and the configuration is
        passed to ``open_in_editor()``.

    Returns
    -------
    new_dither_dict : dict
        Mapping from dither identifier to filename, as read back from the
        (possibly edited) file. Frames whose lines were deleted are absent.
    new_shift_dict : dict
        Mapping from dither identifier to ``[y_shift, x_shift]`` in integer
        pixels, as read back from the file.

    Notes
    -----
    Shifts are rounded, not truncated, so the error from rounding is at most
    0.5 pixel per axis.
    """
    dither_txt = open(txtfilename, "w")
    for dpos, dfile in dither_dict.items():
        # print(dpos, dfile, shift_dict[dpos])
        dither_shifts = shift_dict[dpos]
        line = f"{dpos} {dfile}"
        line += f" {round(float(dither_shifts[0]))}"
        line += f" {round(float(dither_shifts[1]))}\n"
        dither_txt.write(line)
    dither_txt.close()

    if config['dither']['SHOW_DITHERPOS'] == 'Y':
        open_in_editor(txtfilename, config)

    new_dither_dict = {}
    new_shift_dict = {}
    with open(txtfilename, "r") as dithers:
        for line in dithers:
            line_items = line.split()
            if not line_items:
                continue

            new_dither_dict[line_items[0]] = line_items[1]

            pos = [round(float(line_items[2])),
                   round(float(line_items[3]))]

            new_shift_dict[line_items[0]] = pos
    return new_dither_dict, new_shift_dict


# ----------------------------- #
# Subtract dithers in spectra   #
# ----------------------------- #


def read_dither_txtfile(pairstr, group,
                        opdir):
    """
    Read the dither text file of one group and dither position.

    Parameters
    ----------
    pairstr : str or int
        Dither position, either as a letter (``'A'`` is position 0, ``'B'``
        is 1, and so on) or as the position number.
    group : str or int
        Observing group identifier.
    opdir : pathlib.Path
        Directory containing the dither text files.

    Returns
    -------
    list
        Lines of ``Clean_frame_group<group>_d<position>.txt``, as returned by
        ``read_txt_file``.
    """
    if isinstance(pairstr, str):
        ditherpos_num = ord(pairstr) - ord("A")
    else:
        ditherpos_num = pairstr
    dithertxt = "Clean_frame_group{}_d{}.txt".format(group,
                                                     ditherpos_num)
    txtlines = read_txt_file(opdir / dithertxt)
    return txtlines


def copy_nopair_frames(dither, group, opdir,
                       opfilename, writeto):
    """
    Copy the frames of one dither position without subtraction.

    Each frame listed in the dither text file is copied to
    ``<opfilename>.fits`` (with the frame index appended to the name when the
    file lists more than one frame), and a line describing the copy is
    written to ``writeto``.

    Parameters
    ----------
    dither : str or int
        Dither position, as a letter or a number (see
        ``read_dither_txtfile``).
    group : str or int
        Observing group identifier.
    opdir : pathlib.Path
        Directory containing the frames; the copies are written there too.
    opfilename : str
        Base name of the output files, without extension.
    writeto : file object
        Open text file to which one line is written per copied frame: the
        new filename followed by the remaining columns of the input line.
    """
    txtlines_full = read_dither_txtfile(dither,
                                        group,
                                        opdir)

    for n, line in enumerate(txtlines_full):
        scfname = line[0]
        out = opfilename
        if len(txtlines_full) > 1:
            out = out + str(n)
        out = out + ".fits"
        shutil.copy(opdir / scfname, opdir / out)
        txtline = line[1:]
        txtline.insert(0, out)
        writeto.write(" ".join(txtline) + "\n")


def pairsubtraction(pair, group,
                    opdir, opf_prefix,
                    writeto,
                    fluxext=[0],
                    varext=None):
    """
    Subtract the frames of one dither position from those of another.

    For the pair ``pair = 'AB'``, every frame of position A has every frame
    of position B subtracted from it with ``operate_process``. Outputs are
    named ``<opf_prefix>_A-B.fits``, with frame indices appended to ``A``
    and ``B`` when a position has more than one frame. A line describing
    each output is written to ``writeto``.

    Parameters
    ----------
    pair : str
        Two letters giving the dither positions, e.g. ``'AB'`` for A - B.
    group : str or int
        Observing group identifier.
    opdir : pathlib.Path
        Directory containing the frames and dither text files; outputs are
        written there too.
    opf_prefix : str
        Prefix of the output filenames.
    writeto : file object
        Open text file to which one line is written per output: the output
        filename followed by the remaining columns of the first frame's line.
    fluxext : list of int, optional
        FITS extensions holding the flux. Default is ``[0]``.
    varext : list of int or None, optional
        FITS extensions holding the variance. Default is None.
    """
    logger = get_logger("dither")
    first_dithers = read_dither_txtfile(pair[0],
                                        group,
                                        opdir)
    second_dithers = read_dither_txtfile(pair[1],
                                         group,
                                         opdir)

    # If there is more than one line
    # in each dither txtfile,
    # it should go through each combination
    # and do subtraction.
    # In readytoreduce, the lamps
    # of only first one will be written.
    for n, line_first in enumerate(first_dithers):
        name_1 = "_" + pair[0]
        if len(first_dithers) > 1:
            name_1 += str(n)
        for m, line_second in enumerate(second_dithers):
            name_2 = "-" + pair[1]
            if len(second_dithers) > 1:
                name_2 += str(m)
            filename = opf_prefix + name_1 + name_2 + ".fits"
            txtline = line_first[1:]
            txtline.insert(0, filename)
            writeto.write(" ".join(txtline) + "\n")
            frame_1 = opdir / line_first[0]
            frame_2 = opdir / line_second[0]
            op_fname = opdir / filename
            logger.info("Dither subtraction")
            operate_process(frame_1, frame_2,
                            op_fname, '-',
                            fluxext=fluxext,
                            varext=varext)
            logger.info(f"{frame_1} - {frame_2} = {op_fname}")


def subtract_dithers(config, datadir):
    """
    Interactively subtract or copy the dithered frames of every group.

    For each observing group, the user enters space-separated instructions:
    a two-letter instruction subtracts one dither position from another
    (``'AB'`` gives A - B, see ``pairsubtraction``) and a single letter copies
    that position without subtraction (see ``copy_nopair_frames``). Groups
    with a single dither position are copied without asking. In time-series
    mode (``config['inits']['TIMESERIES'] == 'Y'``), every dither position is
    copied without subtraction.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration. ``config['outputs']['OP_DIR']`` gives the
        output directory and ``config['inits']['TIMESERIES']`` the
        time-series mode.
    datadir : str or pathlib.Path
        Subdirectory of the output directory containing the data.

    Notes
    -----
    Output names start with the prefix returned by ``get_filename`` for the
    group. For each group, a text file ``ReadyToReduce_group<group>.txt`` is
    written to the output directory, listing the produced frames for the
    reduction steps that follow.
    """
    logger = get_logger("dither")
    opdir = Path(config['outputs']['OP_DIR']) / datadir
    groups_dithers = get_dithers(opdir)

    print("\n")
    print("-" * 30)
    print("Enter the pairs to subtract in space separated form")
    print("For example an input: AB BA A")
    print(
        "Corresponding images produced by subtraction or not are :",
        "A-B, B-A and A"
    )
    print("Note: the final A is not a subtracted image")
    print("-" * 30)
    print("\n")
    for groups, dithers in groups_dithers.items():
        print("Running for group", groups)
        logger.info(f"Running for group {groups}")
        outfileprefix = get_filename(groups, opdir)
        dithers.sort()
        writeto = open(opdir / "ReadyToReduce_group{}.txt".format(groups), 'w')
        if config['inits']['TIMESERIES'] == 'Y':
            print("Timeseries data")
            for dith in dithers:
                instr = int(dith)
                opfname = outfileprefix + "_" + str(instr)
                copy_nopair_frames(instr,
                                   groups,
                                   opdir,
                                   opfname,
                                   writeto)

        else:
            if len(dithers) == 1:
                opfname = outfileprefix
                print("No dithers to subtract in this group")
                copy_nopair_frames(0, groups,
                                   opdir,
                                   opfname,
                                   writeto)
                logger.info("No dither frames")
                continue
            print("Doing for Group {}".format(groups))
            subpairs = input("Pairs to process:")
            subpairs = subpairs.split()
            logger.info(f"User entered {subpairs}")
            for instr in subpairs:
                logger.info(f"Running for pair: {instr}")
                if len(instr) == 1:
                    opfname = outfileprefix + "_" + instr
                    copy_nopair_frames(instr,
                                       groups,
                                       opdir,
                                       opfname,
                                       writeto)
                elif len(instr) == 2:
                    logger.info(f"Pair subtraction: {instr} {groups}")
                    pairsubtraction(instr, groups, opdir, outfileprefix,
                                    writeto)
        writeto.close()

# -----------------------------
# Imaging dithers
# -----------------------------


def select_reference_positions(dither_dict, opdir):
    """
    Interactively determine relative dither offsets from user-selected targets.

    Launches a keyboard dither aligner and returns manually
    adjusted pixel shifts.

    Parameters
    ----------
    dither_dict : dict
        Dictionary mapping dither identifiers to image filenames.
    opdir : str or pathlib.Path
        Directory containing the image files.

    Returns
    -------
    dict
        Dictionary mapping each dither identifier to a NumPy array
        ``[y_shift, x_shift]`` giving its offset relative to the reference
        frame. The reference frame has an offset of ``[0, 0]``.

    Notes
    -----
    If multiple targets are selected in a frame, the average offset of all
    selected targets is used.
    """
    print("Frames of each dither position will be displayed")
    # print("Follow same order to select the target in all frames")
    difference_positions = {}

    dither_frames = [
        read_fits_data(opdir / i, 0)
        for i in list(dither_dict.values())
    ]

    aligned_values = align_dithers(dither_frames)
    # print(aligned_values)
    dither_names = list(dither_dict.keys())

    for dither, shifts in zip(dither_names, aligned_values):
        difference_positions[dither] = shifts

    # for dither, fname in dither_dict.items():
    #     print(dither, fname)
    #     centroid = imageplot(opdir / fname,
    #                          title="{}:{}".format(dither, fname),
    #                          line_profile='aperture')
    #     if reference is None:
    #         reference = centroid
    #         difference_positions[dither] = np.array([0, 0])
    #     else:
    #         diff = centroid - reference
    #         if diff.shape[0] > 1:
    #             diff = np.mean(diff, axis=0)

    #         difference_positions[dither] = diff
    # print(difference_positions)

    return difference_positions


def get_dither_shift_auto(dither_dict, opdir, config,
                          badpixelmask=None,
                          remove_fixed=True):
    """
    Automatically measure the shift of each dithered frame from a reference.

    The reference is the file named by ``config['dither']['REF_FRAME']`` in
    ``opdir`` if it exists; otherwise it is the first frame in
    ``dither_dict``, which then gets a shift of ``[0, 0]``. Every other
    frame is registered to the reference with ``find_shift()``. When
    ``remove_fixed`` is True, the detector-fixed pattern is estimated once
    from all frames with ``fixed_pattern()`` and subtracted before each
    registration.

    Parameters
    ----------
    dither_dict : dict
        Mapping from dither identifier to image filename, relative to
        ``opdir``.
    opdir : pathlib.Path
        Directory containing the image files.
    config : dict or configparser.ConfigParser
        Pipeline configuration, passed on to ``find_shift``. A blank or
        missing ``config['dither']['REF_FRAME']`` selects the first frame as
        the reference.
    badpixelmask : str, pathlib.Path, ndarray, callable, or None, optional
        Detector bad-pixel mask passed on to ``find_shift``, e.g. from
        ``resolve_badpixelmask()``. Default is None.
    remove_fixed : bool, optional
        If True (default), subtract the detector-fixed pattern before
        registration. It needs at least 3 frames; with fewer, nothing is
        subtracted.

    Returns
    -------
    dict
        Mapping from dither identifier to the shift ``[y_shift, x_shift]``
        in pixels that aligns that frame with the reference (see
        ``find_shift``).

    Notes
    -----
    The frames are expected to be flat-fielded and sky-subtracted already,
    so no flat is applied here. The shift and match quality (``1 - NCC``)
    are printed for each frame; values of ``1 - NCC`` above about 0.5
    indicate an unreliable shift.
    """
    fnames = [opdir / f for f in dither_dict.values()]
    pattern = fixed_pattern(fnames) if remove_fixed else None

    ref_image = opdir / str(config['dither'].get('REF_FRAME', '')).strip()
    if not ref_image.is_file():
        ref_image = None
    shift_dict = {}
    for dither, fname in dither_dict.items():
        if ref_image is None:
            ref_image = opdir / fname
            shift_dict[dither] = np.array([0., 0.])
        else:
            shift, err, _ = find_shift(ref_image,
                                       opdir / fname,
                                       config,
                                       badpixelmask=badpixelmask,
                                       fixedpattern=pattern)
            print(dither, shift, f"1-NCC = {err:.2f}")
            shift_dict[dither] = shift
    return shift_dict


def align_frames(dither_dict, shift_dict, opdir, config):
    """
    Apply the measured shifts to a set of dithered images.

    Each image is shifted by its value in ``shift_dict`` with
    ``shifting_frame`` and written to a new FITS file named
    ``"Shifted_" + filename`` in ``opdir``. The edges that wrapped around
    during the shift are then blanked with ``blank_wrapped_edges``.

    Parameters
    ----------
    dither_dict : dict
        Mapping from dither identifier to image filename.
    shift_dict : dict
        Mapping from dither identifier to the shift ``[y_shift, x_shift]``
        to apply, in pixels (integers as returned by ``show_ditherpos``).
    opdir : pathlib.Path
        Directory containing the input images; the shifted images are
        written there too.
    config : dict or configparser.ConfigParser
        Pipeline configuration giving the flux and variance FITS extensions
        in ``config['inputs']['FLUXEXT']`` and
        ``config['inputs']['VAREXT']``.

    Returns
    -------
    list of pathlib.Path
        Paths of the shifted FITS images, in the order of ``dither_dict``.
    """
    alighed_fnames = []
    logger = get_logger("dither")
    for dither, fname in dither_dict.items():
        opfname = "Shifted_" + fname
        opfname = opdir / opfname
        alighed_fnames.append(opfname)
        shifting_pos = shift_dict[dither]

        logger.info(f"Shifting {fname} to {shifting_pos}")

        shifting_frame(opdir / fname,
                       opfname,
                       shifttoapply=shifting_pos,
                       fluxext=list(config['inputs']['FLUXEXT']),
                       varext=list(config['inputs']['VAREXT']))

        blank_wrapped_edges(opfname,
                            shifting_pos,
                            list(config['inputs']['FLUXEXT'])
                            + list(config['inputs']['VAREXT']))

        logger.info(f"saved as {opfname.name}")

    return alighed_fnames


def combine_dithers(config, datadir):
    """
    Align and combine the dithered frames of each group into a single image,
    then run the interactive WCS correction.

    For each observing group, the frames listed in
    ``Clean_frame_group<group>_dFull.txt`` are aligned and mean-combined into
    ``<prefix>.fits``. A group with a single frame is used directly. If the
    combined image already exists, the user may skip the group or go on to
    the WCS correction without combining again.

    The shifts are found interactively with ``select_reference_positions``
    when ``config['dither']['AUTODITHER']`` is ``'N'``, and automatically
    with ``get_dither_shift_auto`` otherwise, using the bad-pixel mask
    selected by ``config['inputs']['BADPIXMASK']`` (see
    ``resolve_badpixelmask``). The shifts are then shown for editing with
    ``show_ditherpos`` before the frames are shifted and combined.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration containing the input/output directories,
        dither-combination settings, and FITS extension information.
    datadir : str or pathlib.Path
        Subdirectory of the output directory containing the data.

    Notes
    -----
    - The final image filename is recorded in
      ``Readytoextract_group<group>.txt`` for use by the extraction stage.
    - The edited dither positions and shifts are kept in
      ``ditherpos_group<group>.txt``.
    - The WCS correction (``wcs_correction_subrot``) is interactive and lets
      the user review and modify the target list before the solution is
      applied.
    """
    logger = get_logger("dither")
    opdir = Path(config['outputs']['OP_DIR']) / datadir
    groups_dithers = get_dithers(opdir, mode="P")
    print("\n")
    print("-" * 30)

    fluxext = list(config['inputs']['FLUXEXT'])
    varext = list(config['inputs']['VAREXT'])

    for groups in groups_dithers:
        print("Running for group", groups)
        logger.info(f"Running for group {groups}")
        outfileprefix = get_filename(groups, opdir)
        dither_dict = text_to_dict(
            txtfname=opdir / f"Clean_frame_group{groups}_dFull.txt"
        )

        if len(dither_dict) == 1:
            print("Single image. Nothing to combine")
            ditherkey = list(dither_dict.keys())[0]
            outfilename = opdir / dither_dict[ditherkey]
            logger.info(f"One frame. saved as {outfilename}")
        else:
            outfilename = opdir / f"{outfileprefix}.fits"
            print("outfilename", outfilename)

            if outfilename.exists():
                print(outfilename.name, "already exists.")
                choice = input("Continue with WCS correction? (y/n)")
                if choice.strip().lower() != "y":
                    print("Skipping")
                    continue
            else:
                if config['dither']['AUTODITHER'] == 'N':
                    shift_dict = select_reference_positions(dither_dict, opdir)

                else:
                    badpixelmask = resolve_badpixelmask(config)
                    shift_dict = get_dither_shift_auto(
                        dither_dict, opdir,
                        config,
                        badpixelmask=badpixelmask)

                dither_txtfname = opdir / f"ditherpos_group{groups}.txt"

                dither_dict, shift_dict = show_ditherpos(
                    dither_dict,
                    shift_dict,
                    dither_txtfname,
                    config
                )

                aligned_fnames = align_frames(
                    dither_dict, shift_dict, opdir,
                    config)

                logger.info(f"Aligned combined as {aligned_fnames}")
                logger.info("Combining aligned frames")
                logger.info(f"Saving as {outfilename}")
                combine_process(aligned_fnames,
                                outfilename,
                                method='mean',
                                fluxext=fluxext,
                                varext=varext
                                )

        print("Running WCS correction")
        logger.info("WCS correction")
        wcs_correction_subrot(outfilename,
                              opdir,
                              config)

        finalframes_fname = opdir / f"Readytoextract_group{groups}.txt"
        with open(finalframes_fname, "w") as finalframes:
            finalframes.write(outfilename.name)

# End
