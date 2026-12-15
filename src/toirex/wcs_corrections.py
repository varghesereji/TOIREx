#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from pathlib import Path
import requests
import ast
from functools import lru_cache
from astroquery.astrometry_net import AstrometryNet
from astroquery.exceptions import TimeoutError as AstroqueryTimeoutError
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import fit_wcs_from_points
import astropy.units as u
import astrometry

from .obscatalog import read_catalog
from .setups import get_logger
from .plottings import imageplot
from .utils import write_asciitable
from .utils import open_in_editor
from .utils import read_fits_header
from .image_utils import save_wcs_correction
from .photometry import targetfind_auto
from .instrument import instruments


# Some utility functions


def get_frame_info(fname,
                   instrument,
                   ext=0):
    """
    Read the telescope pointing and image size of a frame.

    The image size is taken from the ``NAXIS1`` and ``NAXIS2`` header
    keywords. The pointing keywords and their units are taken from the
    ``ra`` and ``dec`` entries of ``instruments[instrument]``, given as
    ``[keyword, unit]``. The unit is passed to
    `~astropy.coordinates.SkyCoord`, e.g. ``'hourangle'`` or ``'deg'``.

    Parameters
    ----------
    fname : str or pathlib.Path
        Path to the FITS frame.
    instrument : str
        Instrument name, a key of ``instruments``.
    ext : int, optional
        FITS extension containing the header. Default is ``0``.

    Returns
    -------
    ra : float or None
        Right ascension in degrees, or ``None`` if not available.
    dec : float or None
        Declination in degrees, or ``None`` if not available.
    image_width : int
        Image width in pixels (``NAXIS1``).
    image_height : int
        Image height in pixels (``NAXIS2``).

    Raises
    ------
    KeyError
        If ``instrument`` is not a key of ``instruments``.

    Notes
    -----
    If no pointing keywords are defined for the instrument, or the
    keywords are missing from the header or cannot be parsed, ``ra``
    and ``dec`` are returned as ``None`` and a message is logged. The
    image size is returned in all cases.
    """
    logger = get_logger("WCS")

    header = read_fits_header(fname, ext=ext)
    image_width = header['NAXIS1']
    image_height = header['NAXIS2']

    ra_kw = instruments[instrument].get('ra')
    dec_kw = instruments[instrument].get('dec')

    if None in (ra_kw, dec_kw) or None in (ra_kw[0], dec_kw[0]):
        logger.info(f"No pointing keywords defined for {instrument}")
        return None, None, image_width, image_height

    try:
        pointing = SkyCoord(header[ra_kw[0]],
                            header[dec_kw[0]],
                            unit=(ra_kw[1], dec_kw[1]))

    except (KeyError, ValueError) as err:
        logger.warning(f"Could not read pointing from {fname}: {err}")
        return None, None, image_width, image_height

    logger.info(f"Pointing of {fname}: "
                f"RA={pointing.ra.deg:.5f} Dec={pointing.dec.deg:.5f}")

    return pointing.ra.deg, pointing.dec.deg, image_width, image_height


def find_wcs_sources(outfilename,
                     opdir,
                     config):
    """
    Find sources in a frame for WCS solving.

    Sources are found with :func:`photometry.targetfind_auto` using the
    ``photometry`` section of the config. The source-finding plot is
    saved in ``opdir / "WCS_plots"``.

    Parameters
    ----------
    outfilename : pathlib.Path
        Path to the FITS frame.
    opdir : pathlib.Path
        Output directory.
    config : configparser.ConfigParser
        Configuration. Uses ``FWHM``, ``THRESHOLD``, ``RADIUS`` and
        ``BKGWINDOWS`` from the ``photometry`` section and
        ``N_BRIGHTEST`` from the ``wcs`` section (default ``60``).

    Returns
    -------
    numpy.ndarray
        Source positions as an ``(N, 2)`` array of ``(x, y)`` in
        0-based pixel coordinates, brightest first.
    """
    logger = get_logger("WCS")

    n_brightest = int(config['wcs'].get("N_BRIGHTEST", fallback=60))

    fwhm = float(config['photometry']['FWHM'])
    threshold = float(config['photometry']['THRESHOLD'])
    radius = float(config['photometry']['RADIUS'])
    bkgwindows = ast.literal_eval(config['photometry']['BKGWINDOWS'])

    # Source finding
    plot_dir = Path(opdir) / "WCS_plots"
    plot_dir.mkdir(exist_ok=True)

    positions = targetfind_auto(
        Path(outfilename),
        fwhm=fwhm,
        threshold=threshold,
        n_brightest=n_brightest,
        show_plot=False,
        aperture_radii=(radius, bkgwindows[0], bkgwindows[1]),
        plot_dirs=plot_dir
        )

    stars = np.array([positions['x_0'],
                      positions['y_0']]).T

    logger.info(f"{len(stars)} sources found for WCS solving")

    return stars

# Manual correction


def apply_manual_correction(frame_name,
                            cat_name,
                            config):
    """
    Fit a WCS from manually matched sources.

    Pixel positions and sky coordinates of the matched sources are read
    from a catalog file. The sky coordinates are propagated from the
    reference epoch to the observation epoch using their proper
    motions, and a TAN WCS with second-order SIP distortion is fitted
    with `~astropy.wcs.utils.fit_wcs_from_points`.

    Parameters
    ----------
    frame_name : pathlib.Path
        Path to the frame being corrected. Currently not used.
    cat_name : pathlib.Path
        Path to the catalog of matched sources. It must contain the
        columns ``x_init`` and ``y_init`` (pixel coordinates), ``RA``
        (sexagesimal hours), ``Dec`` (sexagesimal degrees), and
        ``pmRA`` and ``pmDec`` (proper motions in mas/yr).
    config : configparser.ConfigParser
        Configuration. Uses ``REF_EPOCH`` (catalog epoch) and
        ``OBS_EPOCH`` (observation epoch) from the ``wcs`` section,
        both in Julian years.

    Returns
    -------
    astropy.wcs.WCS
        Fitted WCS including SIP distortion terms.
    """
    catalog = read_catalog(cat_name)
    xy = (catalog['x_init'],
          catalog['y_init'])

    ra_hms = list(catalog['RA'])
    dec_dms = list(catalog['Dec'])
    pmra = list(catalog['pmRA'])
    pmdec = list(catalog['pmDec'])

    ref_epoch = Time(float(config['wcs']['REF_EPOCH']), format='jyear')
    obs_epoch = Time(float(config['wcs']['OBS_EPOCH']), format='jyear')

    # Convert to SkyCoord and apply proper motion
    sky = SkyCoord(
        ra=ra_hms,
        dec=dec_dms,
        unit=(u.hourangle, u.deg),
        pm_ra_cosdec=pmra * u.mas/u.yr,
        pm_dec=pmdec * u.mas/u.yr,
        frame='icrs',
        obstime=f'J{ref_epoch}'
    )

    # Apply proper motion correction to the observation epoch
    sky_obs = sky.apply_space_motion(new_obstime=obs_epoch)

    # --- Fit WCS from matched points
    #  2nd-order SIP distortion; you can set None for TAN only
    fitted_wcs = fit_wcs_from_points(xy,
                                     sky_obs,
                                     sip_degree=2
                                     )
    return fitted_wcs


def manual_wcs_correction(outfilename,
                          opdir,
                          config):
    """
    Correct the WCS of a frame using manually selected sources.

    A list of reference sources with their pixel positions and sky
    coordinates is used to fit the WCS. The list is taken from
    ``WCS_POSITIONS`` in the config if set; otherwise the user is asked
    for a filename. If the file does not exist, the sources are
    selected interactively on the image and written to that file. The
    file can optionally be opened in a text editor for editing before
    the fit.

    Parameters
    ----------
    outfilename : pathlib.Path
        Path to the FITS frame to be corrected.
    opdir : pathlib.Path
        Directory in which the source list is read or written.
    config : configparser.ConfigParser
        Configuration. Uses ``WCS_POSITIONS`` (optional),
        ``DISPLAY_FILE`` (``'T'`` to open the list in an editor),
        ``REF_EPOCH`` and ``OBS_EPOCH`` from the ``wcs`` section.

    Returns
    -------
    astropy.wcs.WCS
        Fitted WCS including SIP distortion terms.

    See Also
    --------
    apply_manual_correction : Fits the WCS from the source list.

    Notes
    -----
    If ``WCS_POSITIONS`` is not set, this function waits for user
    input, so it is not suitable for unattended runs.
    """
    logger = get_logger("WCS")
    config_wcs_fname = config['wcs'].get(
        'WCS_POSITIONS',
        fallback='').strip()
    if not config_wcs_fname:
        tar_wcs_fname_suggestion = f"{outfilename.stem}_wcstargets.txt"
        print(
            "If you have a list of WCS targets created",
            "in a previous trial,"
        )
        print("enter that filename here. Otherwise, press Enter.")
        tar_wcs_fname = input(
            "Enter the WCS list filename here:"
        ) or tar_wcs_fname_suggestion
        logger.info(f"User entered {tar_wcs_fname}")
    else:
        logger.info("Taking WCS initial condition from config")
        tar_wcs_fname = config_wcs_fname
    tar_wcs_fname = opdir / tar_wcs_fname

    if tar_wcs_fname.exists():
        print(tar_wcs_fname, "already exists.")
        print("Using that for WCS correction")
        logger.info(f"Using {tar_wcs_fname} for WCS correction.")

    else:
        centroids_list = imageplot(outfilename,
                                   title=outfilename,
                                   line_profile='aperture',
                                   get_target=True)
        headers = ['y_init', 'x_init',
                   'Target',
                   'RA', 'Dec',
                   'pmRA', 'pmDec']
        write_asciitable(centroids_list,
                         tar_wcs_fname,
                         headers=headers)
        logger.info(f"{tar_wcs_fname} saved for WCS correction")
    if config['wcs']['DISPLAY_FILE'] == 'T':
        logger.info("User like to see the text editor")
        logger.info("It was set in the config file")
        print("Opening the text editor with the target centroid")
        print("and their wcs information.")
        print("You can make changes in this if necessary.")
        print(tar_wcs_fname)
        open_in_editor(tar_wcs_fname, config)

    fitted_wcs = apply_manual_correction(outfilename,
                                         tar_wcs_fname,
                                         config
                                         )
    return fitted_wcs

# Automatic solving with astrometry.net


def auto_wcs_correction(outfilename,
                        opdir,
                        config):
    """
    Solve the WCS of a frame with Astrometry.net from a source list.

    Sources are found locally with :func:`find_wcs_sources`, and only
    their positions are sent to the Astrometry.net web service; the
    image itself is not uploaded. If the telescope pointing is
    available from :func:`get_frame_info`, it is used to limit the
    search region.

    Parameters
    ----------
    outfilename : pathlib.Path
        Path to the FITS frame to be solved.
    opdir : pathlib.Path
        Output directory. Source-finding plots are saved in
        ``opdir / "WCS_plots"``.
    config : configparser.ConfigParser
        Configuration. Source finding uses the ``photometry`` section.
        The ``wcs`` section may specify ``API_KEY`` (the user is asked
        for it if not set), ``SCALE_LOW``, ``SCALE_HIGH``,
        ``SEARCH_RADIUS``, ``N_BRIGHTEST`` and ``MIN_STARS``. The
        instrument is taken from ``INSTRUMENT`` in the ``inits``
        section.

    Returns
    -------
    astropy.io.fits.Header or None
        WCS header of the solution, or ``None`` if too few sources were
        found, the solve failed, or the service could not be reached.

    Notes
    -----
    Source positions are converted to the 1-based pixel convention used
    by Astrometry.net before submission. The job is submitted with
    ``publicly_visible='n'``.

    A timeout does not necessarily mean that the job failed; the
    submission ID is logged so the result can be checked on the
    Astrometry.net website.
    """
    logger = get_logger("WCS")

    ast_net = AstrometryNet()

    api_key = config['wcs'].get(
        'API_KEY',
        fallback='').strip()
    if not api_key:
        api_key = input("Enter API key from Astrometry.net:")

    scale_low = float(config['wcs'].get("SCALE_LOW", fallback='0.28'))
    scale_high = float(config['wcs'].get("SCALE_HIGH", fallback='0.32'))
    search_radius = float(config['wcs'].get("SEARCH_RADIUS", fallback='0.3'))
    min_stars = int(config['wcs'].get("MIN_STARS", fallback='8'))

    print(f"Applying WCS correction on {outfilename}")
    logger.info(f"WCS correction on {outfilename} with Astrometry.net")

    ast_net.api_key = api_key

    stars = find_wcs_sources(outfilename,
                             opdir,
                             config)

    if len(stars) < min_stars:
        print(f"Automatic solve failed: only {len(stars)} sources found")
        logger.warning(
            f"Automatic solve failed: only {len(stars)} sources found"
        )
        return None

    settings = dict(scale_units="arcsecperpix",
                    scale_type="ul",
                    scale_lower=scale_low,
                    scale_upper=scale_high,
                    publicly_visible="n")

    instrument_kw = config['inits']['INSTRUMENT']
    ra, dec, image_width, image_height = get_frame_info(outfilename,
                                                        instrument_kw,
                                                        ext=0)

    if ra is not None and dec is not None:
        logger.info(f"Position hint: RA={ra} Dec={dec}")
        settings.update(center_ra=float(ra),
                        center_dec=float(dec),
                        radius=search_radius)

    try:
        wcs_header = ast_net.solve_from_source_list(
            stars[:, 0] + 1,
            stars[:, 1] + 1,
            image_width,
            image_height,
            solve_timeout=300,
            **settings
        )

    except (requests.exceptions.RequestException,
            AstroqueryTimeoutError,
            TimeoutError,
            RuntimeError) as err:
        # Server down / network unreachable / login timeout / solve timeout
        print("Astrometry.net automatic solve failed:")
        print(f"   {type(err).__name__}: {err}")
        logger.warning(
            f"Astrometry.net automatic solve failed: "
            f"({type(err).__name__}:{err})"
            )
        if isinstance(err, AstroqueryTimeoutError) and len(err.args) > 1:
            print(f"Astrometry.net submission ID: {err.args[1]}")
            logger.warning(f"Astrometry.net submission ID: {err.args[1]}")
        return None

    if wcs_header:
        print("Successfully solved for WCS")
        logger.info("Successfully solved for WCS")
        return wcs_header

    print("Automatic solve failed")
    logger.info("Automatic solve failed")
    return None


# Local wcs correction

@lru_cache(maxsize=5)
def _get_local_solver(index_dir,
                      index_glob):
    """
    Load the local index files and return a cached solver.

    Loading the index files takes time, so the solver is cached per
    ``(index_dir, index_glob)`` for the lifetime of the Python process.

    Parameters
    ----------
    index_dir : str
        Directory containing the astrometry.net index files. A leading
        ``~`` is expanded.
    index_glob : str
        Glob pattern of the index files to load, e.g.
        ``'index-420[0-2]-*.fits'``.

    Returns
    -------
    solver : astrometry.Solver
        Solver loaded with the matching index files.
    n_index : int
        Number of index files loaded.

    Raises
    ------
    FileNotFoundError
        If no files in ``index_dir`` match ``index_glob``.
    """
    index_files = sorted(Path(index_dir).expanduser().glob(index_glob))

    if not index_files:
        raise FileNotFoundError(
            f"No index files matching '{index_glob}' in {index_dir}"
            )

    return astrometry.Solver(index_files), len(index_files)


def local_wcs_correction(outfilename,
                         opdir,
                         config):
    """
    Solve the WCS of a frame with a local astrometry.net installation.

    Sources are found with :func:`find_wcs_sources` and matched against
    local index files using the ``astrometry`` package. If the
    telescope pointing is available from :func:`get_frame_info`, it is
    used as a position hint. If the hinted solve fails, or no pointing
    is available, a blind solve over the whole sky is done.

    Parameters
    ----------
    outfilename : pathlib.Path
        Path to the FITS frame to be solved.
    opdir : pathlib.Path
        Output directory. Source-finding plots are saved in
        ``opdir / "WCS_plots"``.
    config : configparser.ConfigParser
        Configuration. Source finding uses the ``photometry`` section.
        The ``wcs`` section must specify ``INDEX_DIR`` and
        ``INDEX_GLOB``, and may specify ``SCALE_LOW``, ``SCALE_HIGH``,
        ``SEARCH_RADIUS``, ``N_BRIGHTEST``, ``MIN_STARS`` and
        ``PIXEL_OFFSET``. The instrument is taken from ``INSTRUMENT``
        in the ``inits`` section.

    Returns
    -------
    dict or None
        WCS fields of the solution as ``{keyword: (value, comment)}``,
        or ``None`` if the index files could not be loaded, too few
        sources were found, or no match was found.

    Raises
    ------
    ValueError
        If ``INDEX_DIR`` or ``INDEX_GLOB`` is not set in the config.

    Notes
    -----
    ``PIXEL_OFFSET`` is added to the source positions before solving.
    It can be set to ``1`` if the solution shows a one-pixel shift.
    """
    logger = get_logger("WCS")

    index_dir = config['wcs'].get('INDEX_DIR',
                                  fallback='').strip()
    index_glob = config['wcs'].get('INDEX_GLOB',
                                   fallback='').strip()

    if not index_dir or not index_glob:
        msg = ("INDEX_DIR and INDEX_GLOB must be set in the "
               "[wcs] section of the config file for LOCAL "
               "WCS correction. "
               "Fill them up and run again.")

        logger.error(msg)
        raise ValueError(msg)

    scale_low = float(config['wcs'].get("SCALE_LOW", fallback='0.28'))
    scale_high = float(config['wcs'].get("SCALE_HIGH", fallback='0.32'))
    search_radius = float(config['wcs'].get("SEARCH_RADIUS", fallback='0.3'))
    min_stars = int(config['wcs'].get("MIN_STARS", fallback="8"))
    pixel_offset = float(config['wcs'].get("PIXEL_OFFSET", fallback='0'))

    print(f"Applying local WCS correction on {outfilename}")
    logger.info(f"Local WCS correction on {outfilename}")

    # solver

    try:
        solver, n_index = _get_local_solver(index_dir, index_glob)
    except (FileNotFoundError, ImportError) as err:
        print(f"Local solver not available: {err}")
        logger.warning(f"Local solver not available: {err}")
        return None

    logger.info(f"Index files loaded: {n_index} from {index_dir}")

    stars = find_wcs_sources(outfilename,
                             opdir,
                             config) + pixel_offset

    if len(stars) < min_stars:
        print(f"Local solve failed: only {len(stars)} sources found")
        logger.warning(f"Local solve failed: only {len(stars)} sources found")
        return None

    # Solving
    size_hint = astrometry.SizeHint(lower_arcsec_per_pixel=scale_low,
                                    upper_arcsec_per_pixel=scale_high)

    position_hints = []
    instrument_kw = config['inits']['INSTRUMENT']
    ra, dec, _, _ = get_frame_info(outfilename,
                                   instrument_kw,
                                   ext=0)

    if ra is not None and dec is not None:
        logger.info(f"Position hint: RA={ra} Dec={dec}")
        position_hints.append(
            astrometry.PositionHint(ra_deg=float(ra),
                                    dec_deg=float(dec),
                                    radius_deg=search_radius)
            )

    position_hints.append(None)

    match = None

    for position_hint in position_hints:
        solution = solver.solve(
            stars=stars,
            size_hint=size_hint,
            position_hint=position_hint,
            solution_parameters=astrometry.SolutionParameters()
        )

        if solution.has_match():
            match = solution.best_match()
            break

        if position_hint is not None:
            logger.info("Hinted solve failed. Trying blind solve")

    if match is None:
        print("Local solve failed: no match found")
        logger.warning("Local solve failed: no match found")
        return None

    print("Successfully solved for WCS")
    logger.info(f"Centre RA={match.center_ra_deg:.5f} "
                f"Dec={match.center_dec_deg:.5f}, "
                f"scale={match.scale_arcsec_per_pixel:.4f} arcsec/pix, "
                f"index={Path(str(match.index_path)).name}")

    return match.wcs_fields


# Apply correction


def wcs_correction_subrot(outfilename,
                          opdir,
                          config
                          ):
    """
    Correct the WCS of a frame and save it to the frame header.

    The correction method is selected by ``MODE`` in the ``wcs``
    section of the config:

    ``LOCAL``
        Solve with local index files (:func:`local_wcs_correction`).
    ``AUTO``
        Solve with the Astrometry.net web service from a source list
        (:func:`auto_wcs_correction`).
    ``MANUAL``
        Fit from manually selected sources
        (:func:`manual_wcs_correction`).

    If ``LOCAL`` or ``AUTO`` fails, the manual correction is used
    instead. The resulting WCS is written into the header of
    ``outfilename`` in place, replacing any existing WCS keywords.

    Parameters
    ----------
    outfilename : pathlib.Path
        Path to the FITS frame to be corrected.
    opdir : pathlib.Path
        Output directory for plots and source lists.
    config : configparser.ConfigParser
        Configuration. See the individual correction functions for
        the options they use.

    Returns
    -------
    None
        The WCS is saved to ``outfilename``.

    Raises
    ------
    ValueError
        If ``MODE`` is not ``LOCAL``, ``AUTO`` or ``MANUAL``.

    See Also
    --------
    image_utils.save_wcs_correction : Writes the WCS to the header.
    """
    logger = get_logger("WCS")
    if config["wcs"]["MODE"] == "LOCAL":
        logger.info("Local WCS correction")
        fitted_wcs = local_wcs_correction(outfilename,
                                          opdir,
                                          config)

        if fitted_wcs is None:
            print("Local WCS correction failed.")
            print("Continue with manual correction")
            fitted_wcs = manual_wcs_correction(outfilename,
                                               opdir,
                                               config)

    elif config["wcs"]["MODE"] == "MANUAL":
        logger.info("Manual WCS correction")
        fitted_wcs = manual_wcs_correction(outfilename,
                                           opdir,
                                           config)
    elif config["wcs"]["MODE"] == "AUTO":
        logger.info("Automatic WCS correction")
        fitted_wcs = auto_wcs_correction(outfilename,
                                         opdir,
                                         config
                                         )
        if fitted_wcs is None:
            print("Automatic WCS correction failed.")
            print("Continue with manual correction")
            fitted_wcs = manual_wcs_correction(outfilename,
                                               opdir,
                                               config)
    else:
        msg = (f"Unknown WCS correction MODE '{config['wcs']['MODE']}'; "
               "use LOCAL, AUTO or MANUAL.")
        logger.error(msg)
        raise ValueError(msg)

    logger.info("Saving WCS correction")
    save_wcs_correction(outfilename,
                        fitted_wcs)

    print(f"WCS successfully added to {outfilename}")


# End
