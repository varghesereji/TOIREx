#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utilities for identifying, aligning, subtracting, and combining dithered
astronomical observations.

This module provides routines for processing dithered imaging and
spectroscopic observations within the TOIREx pipeline. It supports both
spectroscopic dither subtraction and imaging dither combination, including
automatic or manual frame alignment, image registration using phase
cross-correlation, frame shifting, and image stacking.

For spectroscopic observations, the module groups frames by dither position,
allows interactive specification of subtraction pairs, performs pairwise
subtraction of dithered images, and generates input lists for subsequent
spectral extraction.

For imaging observations, the module determines relative image shifts either
interactively from user-selected reference sources or automatically through
phase cross-correlation. Aligned frames are combined into a single science
image, after which an interactive World Coordinate System (WCS) calibration is
performed to prepare the image for source extraction and astrometric analysis.

The module also includes utility functions for reading dither information,
organizing frames by observing group, applying median filtering for image
registration, and generating metadata required by later pipeline stages.

Notes
-----
Most high-level routines in this module are interactive and may prompt the
user for input, including dither subtraction instructions, reference target
selection, WCS target identification, and editing of WCS catalogues.
"""

import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.ndimage import median_filter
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
    """Return the bad-pixel mask selected by config['inputs']['BADPIXMASK']."""
    mask_cfg = str(config['inputs']['BADPIXMASK']).strip()
    if mask_cfg == 'N':
        return None
    if mask_cfg == 'Y':
        dictkw = config['inits']['DICTKW']
        return instruments[dictkw]['badpixelmask']()
    return mask_cfg   # filename or Path given in the config


def filter_image(frame, size=(10, 10)):
    """
    Apply a median filter to an image frame.

    This function applies a median filter to reduce noise in the input image.
    The filter size can be specified for both dimensions.

    Parameters
    ----------
    frame : ndarray
        Input image data (2D array).
    size : tuple of int, optional
        Size of the median filter window along each axis.
        Default is (10, 10).

    Returns
    -------
    ndarray
        Filtered image of the same shape as the input.

    Example
    -------
    >>> filtered = filter_image(image, size=(5, 5))
    """
    filtered_image = median_filter(frame, size=size)
    return filtered_image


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
    current and flat-field errors stay at the same detector pixels. The
    low median of the unaligned frames therefore contains only the fixed
    part, which can be passed to ``find_shift`` as ``fixedpattern``.

    Parameters
    ----------
    fnames : list of str or pathlib.Path
        FITS files of the dithered frames, in any order.
    flatframe : str, pathlib.Path, ndarray, callable, or None, optional
        Flat-field image, handled as in ``find_shift``. It must be the
        same flat that is later passed to ``find_shift``. If a callable
        is supplied, it is called with each filename.
    nmax : int, optional
        Maximum number of frames used, spread evenly through ``fnames``,
        to limit memory use. Default is 15.

    Returns
    -------
    ndarray or None
        Fixed pattern, in the same units as the flat-fielded frames, or
        None if fewer than 3 frames are given.

    Notes
    -----
    Each frame's median level is removed before combining, so changes in
    sky level between frames do not leak into the pattern. Stars are
    rejected only if each pixel is free of stars in more than half of the
    selected frames, i.e. the dither steps must be larger than a star.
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
    return np.sort(stack, axis=0)[(len(stack) - 1) // 2]

                       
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
    - Processing order: flat-field division, bad-pixel masking, automatic
      outlier flagging, cropping, background removal and smoothing
      (NaN-aware, see ``_prep``), integer-pixel masked correlation, then
      masked sub-pixel refinement.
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
    Organize a list of [group, dither] pairs into a dictionary mapping groups
    to dithers.

    Takes a list of two-element lists or tuples where the first element is a
    group identifier and the second element is a dither number.
    Returns a defaultdict where each key is a group and the value is a list
    of dithers belonging to that group.

    Args:
        groups_dithers_list (list): List of [group, dither] pairs.

    Returns:
        defaultdict: Dictionary mapping group identifiers to lists of dither
             numbers.

    Example:
        >>> dithers_and_groups([[1, 0], [1, 1], [2, 0]])
        defaultdict(<class 'list'>, {1: [0, 1], 2: [0]})
    """
    groups_dithers_dict = defaultdict(list)
    for sublist in groups_dithers_list:
        groups_dithers_dict[sublist[0]].append(sublist[1])
    return groups_dithers_dict


def get_dithers(opdir, mode="S"):
    """
    Retrieve groups and their associated dithers from the output directory.

    Searches the output directory for dither text files matching the pattern
    'Clean_frame_group*_d*.txt', extracts group and dither numbers from each
    filename, and organizes them into a structure mapping groups to dithers.

    Args:
        opdir (Path): Path to the output directory containing dither text
             files.

    Returns:
        dict or suitable structure: Mapping of group identifiers to lists of
        associated dither numbers.

    Notes:
        Depends on helper functions `extract_number_from_fname` to parse
        numbers from filenames and `dithers_and_groups` to organize the
        mappings.
    """
    if mode == "P":
        dithertxt_fname = "Clean_frame_group*_dFull.txt"
    elif mode == "S":
        dithertxt_fname = "Clean_frame_group*_d*.txt"
    dither_txtfiles = list(opdir.glob(dithertxt_fname))
    groups_dithers = []
    print(dither_txtfiles)
    for group in dither_txtfiles:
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
    Display and manually edit dither positions and their corresponding shifts.

    The dither positions, filenames, and initial shifts are written to a text
    file. The file is then opened in an editor using ``open_in_editor()`` so
    that the user can inspect or modify the shifts manually. After editing,
    the file is read back and the dither positions and shifts are reconstructed
    into dictionaries.

    Parameters
    ----------
    dither_dict : dict
        Dictionary mapping dither position identifiers to the corresponding
        frame filenames.

    shift_dict : dict
        Dictionary mapping dither position identifiers to their corresponding
        ``[y_shift, x_shift]`` shifts.

    txtfilename : str or pathlib.Path
        Path to the temporary text file used to display and edit the dither
        positions and shifts.

    config : dict or object
        Configuration passed to ``open_in_editor()`` to determine how the
        text file is opened.

    Returns
    -------
    new_dither_dict : dict
        Dictionary mapping dither position identifiers to frame filenames,
        reconstructed from the edited text file.

    new_shift_dict : dict
        Dictionary mapping dither position identifiers to manually specified
        ``(y_shift, x_shift)`` integer shifts.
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
    Read the dither text file for a specific group and dither position.

    Converts a dither character (A-Z) to its numeric position, constructs
    the filename, reads the corresponding text file from the output directory,
    and returns its lines.

    Args:
        pairstr (str or int): Dither identifier as a letter (e.g., 'A') or
            numeric position.
        group (str or int): Frame group identifier.
        opdir (Path): Directory path containing the dither text files.

    Returns:
        list: Lines read from the specified dither text file.

    Notes:
        Assumes existence of a helper function `read_txt_file` that reads
        the content of a text file and returns the lines.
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
    Copy single dither frames without subtraction and log the operations.

    Reads the dither text file for the specified dither and group, copies
    each listed frame to a new file with an optional index suffix, and writes
    a descriptive line to the given writable file.

    Args:
        dither (str): Identifier of the dither to copy.
        group (str/int): Frame group identifier.
        opdir (Path): Directory path where the frames and output files are
            located.
        opfilename (str): Base filename prefix for output files.
        writeto (file-like object): Open file handle used to write operation
          logs.

    Writes:
        Lines describing each copied frame to the `writeto` file.

    Notes:
        Uses helper function `read_dither_txtfile` to obtain frame info.
        Each copied file is suffixed with an index if multiple frames exist.
    """
    txtlines_full = read_dither_txtfile(dither,
                                        group,
                                        opdir)
    print("txtlines_full", txtlines_full)
    for n, line in enumerate(txtlines_full):
        scfname = line[0]
        if len(txtlines_full) > 1:
            opfilename = opfilename + str(n)
        opfilename = opfilename + ".fits"
        shutil.copy(opdir / scfname, opdir / opfilename)
        txtline = line[1:]
        txtline.insert(0, opfilename)
        writeto.write(" ".join(txtline) + "\n")


def pairsubtraction(pair, group,
                    opdir, opf_prefix,
                    writeto,
                    fluxext=[0],
                    varext=None):
    """
    Perform subtraction between dither pairs of astronomical frames.

    For the given pair of dithers in a group, this function reads the
    corresponding dither text files, iterates over all combinations of
    frames, performs subtraction of one frame from the other, and writes a
    descriptive line for each output to the provided writable file.

    The output file names are constructed combining prefix, dither names,
    and indices if multiple frames are present.

    Args:
        pair (str): Two-character string denoting dither pair (e.g., 'AB').
        group (str/int): Identifier for frame group.
        opdir (Path): Path to the output directory containing dither files.
        opf_prefix (str): Prefix string used for naming output files.
        writeto (file-like): Open file handle for writing summary info.
        fluxext (list, optional): List indicating flux extensions to process
            (default: [0]).
        varext (optional): Variance extension to be processed (default: None).

    Writes:
        Lines describing each subtraction to `writeto` file.

    Calls:
        helper `operate_process` to perform the subtraction on frame
        file pairs.

    Notes:
        Assumes existence of helper function `read_dither_txtfile` to load
        dither frame info, and `operate_process` to compute subtraction.
    """
    logger = get_logger("dither")
    first_dithers = read_dither_txtfile(pair[0],
                                        group,
                                        opdir)
    second_dithers = read_dither_txtfile(pair[1],
                                         group,
                                         opdir)
    filename = opf_prefix
    # If there is more than one line
    # in each dither txtfile,
    # it should go through each combination
    # and do subtraction.
    # In readytoreduce, the lamps
    # of only first one will be written.
    for n, line_first in enumerate(first_dithers):
        frame_1 = line_first[0]
        filename = filename + "_" + pair[0]
        if len(first_dithers) > 1:
            filename += str(n)
        for m, line_second in enumerate(second_dithers):
            frame_2 = line_second[0]
            filename = filename + "-" + pair[1]
            if len(second_dithers) > 1:
                filename += str(m)
            filename += ".fits"
            txtline = line_first[1:]
            txtline.insert(0, filename)
            writeto.write(" ".join(txtline) + "\n")
            frame_1 = opdir / frame_1
            frame_2 = opdir / frame_2
            op_fname = opdir / filename
            logger.info("Dither subtraction")
            operate_process(frame_1, frame_2,
                            op_fname, '-',
                            fluxext=fluxext,
                            varext=varext)
            logger.info(f"{frame_1} - {frame_2} = {op_fname}")


def subtract_dithers(config, datadir):
    """
    Interactively process groups of dithered frames for subtraction or copying.

    This function iterates over groups of astronomical data, prompting the
    user to specify a filename prefix and pairs of dither instructions.
    For groups with a single dither, it copies the frame without subtraction.
    For each user-provided instruction: a single character copies one frame,
    while a two-character string indicates a pairwise subtraction operation
    (e.g., 'AB' subtracts B from A). The function writes the processed frame
    information to a summary text file for each group.

    Args:
        config (dict): Configuration dictionary with an 'outputs' key,
            which must contain 'OP_DIR' for specifying the output directory.
        datadir (str or Path): Name of the subdirectory containing the
            dataset to process.

    Prompts:
        - Output file prefix.
        - Space-separated dither pairs or single-frame instructions
          for each group (e.g., 'AB BA A').

    Writes:
        For each group, creates a text file 'ReadyToReduct_group<GROUP>.txt'
        in the output directory with records of operations performed.

    Notes:
        Single-letter instructions copy frames; two-letter instructions
        perform subtractions. Interactive input required.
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
    Automatically determine relative shifts between dithered images.

    The first image (or the image specified by ``REF_FRAME`` in the
    configuration) is used as the reference. The remaining images are aligned
    to the reference using phase cross-correlation.

    Parameters
    ----------
    dither_dict : dict
        Dictionary mapping dither identifiers to image filenames.
    opdir : str or pathlib.Path
        Directory containing the image files.
    config : dict
        Pipeline configuration dictionary. The reference image may be
        specified by ``config['dither']['REF_FRAME']``.
    badpixelmask : str, pathlib.Path, ndarray, callable, or None, optional
        Detector bad-pixel mask passed on to ``find_shift``.
        Default is None.

    Returns
    -------
    dict
        Dictionary mapping each dither identifier to a NumPy array
        ``[y_shift, x_shift]`` representing the measured image shift relative
        to the reference frame.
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
    Apply measured shifts to a set of dithered images.

    Each image is shifted according to the corresponding value in
    ``shift_dict`` and written to a new FITS file prefixed with
    ``"Shifted_"``.

    Parameters
    ----------
    dither_dict : dict
        Dictionary mapping dither identifiers to image filenames.
    shift_dict : dict
        Dictionary mapping dither identifiers to image shifts as
        ``[y_shift, x_shift]``.
    opdir : str or pathlib.Path
        Directory containing the input images and where the shifted images
        will be written.
    config : dict
        Pipeline configuration containing the flux and variance FITS
        extensions.

    Returns
    -------
    list of pathlib.Path
        Paths to the shifted FITS images generated by this function.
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
    Combine dithered frames into a single science image and prepare it for
    spectral extraction.

    This function groups science frames according to their dither pattern.
    Groups containing multiple frames are aligned using either manually
    selected or automatically determined shifts before being combined into a
    single image. Groups containing only one frame are used directly without
    further processing.

    After the combined image is created, an interactive World Coordinate
    System (WCS) correction is performed. If a previously created list of
    target centroids and sky coordinates is available, it is reused;
    otherwise, the user is prompted to identify the targets, and a new list is
    generated. The user may edit this list before the WCS solution is applied.
    Finally, the filename of the processed image is written to a text file for
    use during spectral extraction.

    Parameters
    ----------
    config : configparser.ConfigParser
        Pipeline configuration containing the input/output directories,
        dither-combination parameters, and FITS extension information.
    datadir : str or pathlib.Path
        Relative path of the observation directory within the configured
        output directory.

    Notes
    -----
    - Frames are combined only when more than one dither position is present.
    - The frame alignment method is determined by the ``AUTODITHER``
      configuration option.
    - The WCS correction step is interactive and allows the user to review
      and modify the target list before applying the solution.
    - The final image filename is recorded in
      ``Readytoextract_group<group>.txt`` for use by the spectral extraction
      stage.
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
