#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from astroquery.astrometry_net import AstrometryNet

from .setups import get_logger
from .plottings import imageplot
from .utils import write_asciitable
from .utils import open_in_editor


def manual_wcs_correction(outfilename,
                          opdir,
                          config):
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


def auto_wcs_correction(outfilename,
                        opdir,
                        config):
    ast = AstrometryNet()
    api_key = config['wcs']['API_KEY']
    print(f"Applying WCS correction on {outfilename}")

    ast.api_key = api_key

    wcs_header = ast.solve_from_image(
        outfilename,
        scale_units="arcsecperpix",
        scale_type="ul",
        scale_lower=0.29,
        scale_upper=1.0,
        solve_timeout=300
        )

    return wcs_header


def wcs_correction_subrot(outfilename,
                          opdir,
                          config):
    if config["wcs"]["MODE"] == "MANUAL":
        manual_wcs_correction(outfilename,
                              opdir,
                              config)
    elif config["wcs"]["MODE"] == "AUTO":
        auto_wcs_correction(outfilename,
                            opdir,
                            config
                            )

    

# End
