#!/usr/bin/env python3
import re
import numpy as np
from photutils.centroids import centroid_2dg
from photutils.profiles import RadialProfile
from astropy.io import fits

from astropy.nddata import Cutout2D
from astropy.wcs import WCS


def get_radial_profile(image,
                       xypos,
                       edge_radii):
    """
    Compute the radial profile of a source.

    Parameters
    ----------
    image : ndarray
        Input image.
    xypos : tuple of float
        Source centre as ``(x, y)``.
    edge_radii : array_like
        Radii defining the annular bin edges.

    Returns
    -------
    photutils.profiles.RadialProfile
        Radial profile object.
    """

    return RadialProfile(
        image,
        xypos,
        radii=edge_radii
        )


def make_cutout(image,
                center,
                size=(20, 20)):
    """
    Create a cutout of an image centred on a specified position.

    Parameters
    ----------
    image : ndarray
        Two-dimensional image array.
    center : tuple of float
        Centre of the cutout given as ``(x_center, y_center)`` in pixel
        coordinates.
    size : int or tuple of int, optional
        Size of the cutout in pixels. If an integer is supplied, a square
        cutout is created. If a tuple is supplied, it should specify the
        cutout size as ``(ny, nx)``. Default is ``(20, 20)``.

    Returns
    -------
    astropy.nddata.Cutout2D
        Cutout object containing the extracted image region together with
        the coordinate transformation between the original image and the
        cutout.
    """
    cutout = Cutout2D(
        image,
        center,
        size
    )
    return cutout


def select_source(data, error=None, mask=None):
    centroid = centroid_2dg(data)
    # print("centroid", centroid)
    return centroid

# Saving WCS correction


def _as_wcs_header(fitted_wcs):
    """
    Accept a WCS (manual) or fits.Header(auto)
    or dict for WCS fields (local) and return WCS cards.
    """
    if isinstance(fitted_wcs, dict):
        # astrometry package: {keyword: (value, comment)}
        fitted_wcs = WCS(fits.Header(
            [(key, value, comment)
             for key, (value, comment) in fitted_wcs.items()]
            ))

    elif isinstance(fitted_wcs, fits.Header):
        fitted_wcs = WCS(fitted_wcs)

    elif not isinstance(fitted_wcs, WCS):
        raise TypeError(
            "fitteed_wcs must be an astropy WCS or fits.Header,"
            f"got {type(fitted_wcs).__name__}"
        )

    # relax=True keeps SIP distortion terms
    return fitted_wcs.to_header(relax=True)


def save_wcs_correction(frame_name, fitted_wcs):
    # WCS keywords to clear before writing a new solution
    _WCS_KEY_PATTERN = re.compile(
        r"^(WCSAXES|CRPIX\d|CRVAL\d|CDELT\d|CTYPE\d|CUNIT\d|CROTA\d|"
        r"CD\d_\d|PC\d_\d|PV\d_\d+|PS\d_\d+|LONPOLE|LATPOLE|RADESYS|"
        r"EQUINOX|EPOCH|WCSNAME|"
        r"A_ORDER|B_ORDER|AP_ORDER|BP_ORDER|"
        r"A_\d+_\d+|B_\d+_\d+|AP_\d+_\d+|BP_\d+_\d+)$"
    )

    wcs_header = _as_wcs_header(fitted_wcs)
    with fits.open(frame_name, mode='update') as hdul:
        hdr = hdul[0].header

        # Convert WCS objects to header card
        # wcs_header = fitted_wcs.to_header()

        # Remove old WCS keywordds so nothing stale survives
        key_pattern = [k for k in hdr.keys() if _WCS_KEY_PATTERN.match(k)]

        for key in key_pattern:
            hdr.remove(key, remove_all=True)

        # Update header in place
        hdr.update(wcs_header)

        # Commit changes to disk
        hdul.flush()


def blank_wrapped_edges(fname, shift, exts):
    """
    Set the pixels that np.roll wrapped
    around to NaN (in place).
    """
    dy, dx = (int(round(s)) for s in shift)
    with fits.open(fname, mode="update") as hdul:
        for ext in exts:
            data = hdul[int(ext)].data.astype(float)

            if dy > 0:
                data[:dy, :] = np.nan

            elif dy < 0:
                data[dy:, :] = np.nan

            if dx > 0:
                data[:, :dx] = np.nan

            elif dx < 0:
                data[:, dx:] = np.nan

            hdul[int(ext)].data = data

# End
