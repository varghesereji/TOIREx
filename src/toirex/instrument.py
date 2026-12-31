#!/usr/bin/env python3

import re
from pathlib import Path
try:
    from importlib import resources
except ImportError:
    import importlib_resources as resources

import numpy as np
from functools import partial
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .utils import read_fits_header
from .utils import read_fits_data
from .utils import get_pkgpath
from .utils import get_pixel_shift
from .utils import download_instrument
from .setups import read_config


# Specifying the detector keyword in the config


def add_dict_keywords(config):
    instrument = config['inits']['INSTRUMENT']
    todo = config['inits']['TODO']
    if (instrument == 'TANSPEC') & (todo == 'S'):
        dictkw = 'SpecTANSPEC'
    elif instrument == 'TIRSPEC':
        dictkw = 'TIRSPEC'
    config['inits']['DICTKW'] = dictkw
    if len(config['inputs']['VAREXT']) == 0:
        config['inputs']['VAREXT'] = 'None'
    return config

# Getting instrument data.


def get_instrument_dir(instrument_name: str):
    """
    Ensure that calibration data for an instrument are available.

    The function checks whether the requested instrument directory exists
    within the package data. If it is not found, the corresponding data
    are downloaded from the TOIREx data repository.

    Parameters
    ----------
    instrument_name : str
        Name of the instrument (e.g., ``"TANSPEC"`` or ``"TIRSPEC"``).

    Returns
    -------
    None

    Notes
    -----
    Only instruments with data available in the TOIREx data repository
    are supported. If an unsupported instrument is requested, an
    informational message is printed and no action is taken.

    If the instrument data are not already present, the function invokes
    :func:`download_instrument` to retrieve them.
    """

    data_for = ['TANSPEC', 'TIRSPEC']
    if instrument_name not in data_for:
        print("No data for {}".format(instrument_name))
        return
    try:
        with resources.path("toirex.data", instrument_name) as p:
            if p.exists():
                return
    except FileNotFoundError:
        pass
    path = resources.files("toirex.data")
    try:
        print(f"[INFO] Downloading {instrument_name} data ....")
        download_instrument(instrument_name, path)
    except FileNotFoundError:
        print(f"Data for {instrument_name} is not added to the reposetory")


#################################
#      Common functions         #
#################################


def sort_filename_key(fname: str, regexp=r"(\d+)\.Z\.fits"):
    basename = Path(fname).name
    number = re.search(regexp, basename)
    return int(number.group(1)) if number else -1


#################################
#         SpecTANSPEC           #
#################################


def standardise_header_spectanspec(fname: str) -> dict:
    header = read_fits_header(fname)
    header['FNUM'] = int(header['FNUM'])

    if str(header['GRATING']).strip() == '-1':
        name = Path(fname).name.lower()
        is_xd = '_xd_' in name or '_xd-' in name
        is_lr = '_lr_' in name or '_lr-' in name
        if is_xd != is_lr:
            mode = 'XD' if is_xd else 'LR'
        else:
            # Neither or both are in the same filename. Check the image
            mode = identify_mode_spectanspec(fname)

        if mode is None:
            print("Cannot identify the mode of {}".format(fname))
        else:
            header['GRATING'] = {'XD': 'grating1', 'LR': 'grating2'}[mode]
            print("{} is {} mode".format(fname, mode))

    return header


def frame_select_spectanspec(fname: str) -> bool:
    '''
    This function will decide weather to select a frame or not.
    Since TANSPEC have both image and spectroscopy mode, need to
    decied weather to select certain files or not.
    '''
    header = read_fits_header(fname)
    return (header['NAXIS1'] == 2048) and (header['NAXIS2'] == 2048)


def catalog_flag_spectanspec(flog_list: list, headers_list: list) -> list:
    '''
    This function is to flag the
    frames as object, argon, neon, cont1
    or cont2. Specific for instrument.
    Input
    ------
    flog_list: catalog entries.
    Return
    ------
    catalog list with flag.
    '''

    headers_list = np.array(headers_list)
    argon_pos = headers_list == 'ARGONL'
    neon_pos = headers_list == 'NEONL'
    cont1_pos = headers_list == 'CONT1L'
    cont2_pos = headers_list == 'CONT2L'
    calmir_pos = headers_list == 'CALMIR'
    flog_list_red = np.array(flog_list[1:])

    argon_flag = flog_list_red[argon_pos].item()
    neon_flag = flog_list_red[neon_pos].item()
    cont1_flag = flog_list_red[cont1_pos].item()
    cont2_flag = flog_list_red[cont2_pos].item()
    calmir_flag = flog_list_red[calmir_pos].item()

    lamp_flags = [
        argon_flag, neon_flag,
        cont1_flag, cont2_flag,
    ]

    object_flag = 'None'
    if calmir_flag == 'out':
        object_flag = "OBJECT"
    elif (calmir_flag == 'in'):
        if (lamp_flags == ['1', '0',
                           '0', '0']):
            object_flag = "ARGON"
        elif (lamp_flags == ['0', '1',
                             '0', '0']):
            object_flag = "NEON"
        elif (lamp_flags == ['0', '0',
                             '1', '0']):
            object_flag = "CONT1"
        elif (lamp_flags == ['0', '0',
                             '0', '1']):
            object_flag = "CONT2"

    flog_list.append(object_flag)
    return flog_list


def makemasterflat_tanspec(normcontdata):
    """
    This function will create a master flat using the continuum flat of each
    night and already generated master flat. This is to take care of noise for
    higher orders (orders 10, 11 nd 12) in XD mode. Basically, we will use
    the master flat to remove noise in higher orders and for the lower orders,
    the pipeline will use the continuum lamp observed in each night for the
    flat correction. In the end it will return the data for the new continuum
    flat.
    """
    mastercontname = 'TANSPEC/CONTLAMPDIR/master-cont1xd_S-1.0.fits'
    continuum_locname = 'TANSPEC/CONTLAMPDIR/ContinuumCutLine.npy'

    # Getting path
    masterconti_path = resources.files("toirex.data") / mastercontname
    continuum_locpath = resources.files("toirex.data") / continuum_locname

    # Loadig file
    mastrrcontidata = read_fits_data(masterconti_path)
    continuum_locdata = np.load(continuum_locpath)

    x_value, y_value = continuum_locdata[:, 0], continuum_locdata[:, 1]
    z = np.polyfit(x_value, y_value, 3)
    p = np.poly1d(z)

    xnewvalue = np.arange(1, normcontdata.shape[0]+1, 1)
    loc_array = p(xnewvalue)

    ynewvalue = np.tile(np.arange(2048), (2048, 1))

    nrows, ncols = ynewvalue.shape
    row, col = np.ogrid[:nrows, :ncols]
    boolmask = row < loc_array

    newflatdata = np.where(boolmask, normcontdata, mastrrcontidata)
    return newflatdata


def masterflat_combination(flat_fname):
    hdul = fits.open(flat_fname, mode='update')
    mode = identify_mode_spectanspec(str(flat_fname).replace("Smooth_", ""))
    if mode == 'XD':
        # print("need to create a master flat for ", flat_fname)
        # Updating the flat file
        data = hdul[0].data
        newflatdata = makemasterflat_tanspec(data)
        hdul[0].data = newflatdata
        hdul[0].header.add_history(
            "Created master flat by combine with flats saved with pipeline")
        # Save changes
        hdul.flush()
        # Close the fits file
        hdul.close()
    else:
        hdul.close()
        return flat_fname


def identify_mode_spectanspec(
        fname,
        instrument_config="config/instrument_templates.config"
        ):
    """
    Identify the TANSPEC mode (XD or LR) of a frame.

    GRATING is used if it is grating1 or grating2. Otherwise (e.g. -1, when
    the grating wheel is disconnected) the frame is compared with the XD and
    LR star templates in the package. Vertical cuts at several columns are
    cross-correlated with the same cuts of each template, allowing a common
    shift along the slit, and the better match is selected.

    Input
    ------
    fname: name of the fits file. Dispersion should be along axis 1.
    instrument_config: config file with the TANSPEC_XD, TANSPEC_LR templates.
    Return
    ------
    'XD', 'LR', or None if neither template is a clearly better match.
    """

    header = read_fits_header(fname)
    grating = str(header["GRATING"]).strip()
    if grating in ('grating1', 'grating2'):
        return {'grating1': 'XD', 'grating2': 'LR'}[grating]

    # Extracted spectra have one row per aperture: 10 for XD, 1 for LR
    if header['NAXIS2'] in (1, 10):
        return {10: 'XD', 1: 'LR'}[header["NAXIS2"]]

    is_lamp = any(str(header.get(key)).strip() == '1'
                  for key in ('ARGONL', 'NEONL', 'CONT1L', 'CONT2L'))
    if is_lamp:
        # An arc has no light at many columns, so lamps need several cuts
        columns = range(400, 1700, 100)
        half_slits = (40, 120)  # Pixels, for 20" and 60" slits. Try both
        min_score, min_margin = 0.15, 0.10
    else:
        columns = [1000]
        half_slits = (None,)
        min_score, min_margin = 0.35, 0.15

    pkgpath = get_pkgpath()
    configs = read_config(pkgpath / instrument_config)
    template_key = 'ApertureLabel' if is_lamp else 'ContinuumFile'
    images = {'frame': np.nan_to_num(read_fits_data(fname))}
    for mode in ("XD", "LR"):
        path = pkgpath / configs['TANSPEC_' + mode][template_key]
        images[mode] = np.load(path) if is_lamp else read_fits_data(path)

    scores = {'XD': -1.0, 'LR': -1.0}
    for half_slit in half_slits:
        # Vertical cut. Median of 41 columns removes hot pixels and cosmic rays
        cuts = {}
        for name, image in images.items():
            cuts[name] = []
            for col in columns:
                block = np.nan_to_num(image[8:-8, col - 20:col+21])
                if not is_lamp:
                    # Median removes hot pixels and cosmic rays
                    cut = np.median(block, axis=1)
                elif name == 'frame':
                    # Median along the slit does the same, keeps arc lines
                    cut = median_filter(block, size=(15, 1)).mean(axis=1)
                    # Scale locally to 0-1, so that all orders count equally
                    width = 2 * half_slit + 60
                    low = minimum_filter1d(cut, width)
                    height = maximum_filter1d(cut, width) - low
                    noise = 2.5 * np.median(np.abs(np.diff(cut, 2)))
                    is_lit = height > max(10 * noise, 1e-12)
                    cut = np.where(is_lit, cut - low, 0)
                    cut = cut / np.where(is_lit, height, 1)
                else:
                    # The lamp fills the slit: a band around each aperture
                    cut = np.zeros(len(block))
                    label = block[:, 20]
                    for aperture in np.unique(label[label > 0]):
                        row = int(np.mean(np.where(label == aperture)))
                        cut[max(row - half_slit, 0):row + half_slit] = 1
                cut = gaussian_filter1d(np.asarray(cut, dtype=float), 2)
                cuts[name].append(cut - cut.mean())
            norm = np.sqrt(np.sum(np.square(cuts[name])))
            cuts[name] = np.array(cuts[name]) / max(norm, 1e-12)

        # Peak of the normalised cross correlation, for shifts up to half
        # the slit length
        for mode, max_shift in (('XD', 40), ('LR', 120)):
            corr = sum(np.correlate(cut, template, mode='full')
                       for cut, template in zip(cuts['frame'], cuts[mode]))
            zero = cuts[mode].shape[1] - 1
            peak = corr[zero - max_shift:zero + max_shift + 1].max()
            scores[mode] = max(scores[mode], peak)

    print(f"{fname}: GRATING={grating}, XD score={scores['XD']:.2f},"
          f"LR score={scores['LR']:.2f}")

    if (max(scores.values()) < min_score
            or abs(scores['XD'] - scores['LR']) < min_margin):
        return None
    return max(scores, key=scores.get)


def select_trace_spectanspec(
        dataframe,
        instrument_config="config/instrument_templates.config"):
    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    mode = identify_mode_spectanspec(dataframe)
    if mode is None:
        raise ValueError(
            f"Cannot identify the mode of {dataframe}. Edit its header and "
            "set GRATING to grating1 (XD) or grating2 (LR). Then run again.")

    grating_items = instrument_configs['TANSPEC_' + mode]
    star_trace = grating_items['ContinuumFile']
    aperture_label = grating_items['ApertureLabel']
    aperturetrace = grating_items['ApertureTraceFilename']

    star_trace = pkgpath / star_trace
    aperture_label = pkgpath / aperture_label
    aperturetrace = pkgpath / aperturetrace
    return star_trace, aperture_label, aperturetrace


def pixel_offset_spectanspec(lampspectra):
    mode = identify_mode_spectanspec(lampspectra)

    if mode == 'LR':
        return 0

    lamp_spec = fits.getdata(lampspectra, ext=0)
    arc_lamp = lamp_spec[7:9].flatten()
    arc_lamp = np.asarray(arc_lamp, dtype=np.float64)
    pkgpath = get_pkgpath()
    template_filename = pkgpath / \
        "data/TANSPEC/XD/pixeloffsettemplate/pixeloffsettemplate_s0.5.npy"
    template = np.load(template_filename)
    pixeloffset = get_pixel_shift(arc_lamp, template)
    return pixeloffset


def get_template_spectanspec(
        lampfname,
        index,
        instrument_config="config/instrument_templates.config"
):
    header = read_fits_header(lampfname)
    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    # if header["GRATING"] == 'grating1':
        # grating_items = instrument_configs['TANSPEC_XD']
        # mode = "XD"
    # elif header["GRATING"] == 'grating2':
        # grating_items = instrument_configs['TANSPEC_LR']
        # mode = "LR"
    mode = identify_mode_spectanspec(lampfname)
    slitwidth = header['SLIT'][2:]
    instrument_specs = instrument_configs['TANSPEC_'+mode]
    temp_path = instrument_specs['LampTrace_dict']
    trace_nameformat = instrument_specs['LampTrace_nameformat']
    if mode == "LR":
        trace_name = trace_nameformat.format("LR")
    elif mode == "XD":
        trace_name = trace_nameformat.format(index)
    template_path = pkgpath / temp_path / slitwidth / trace_name
    if not template_path.is_file():
        print(f"Wavelength template does not exist: {template_path}")
        return None
    return np.load(template_path)


def get_response_spectanspec(
        fname,
        instrument_config="config/instrument_templates.config"
):

    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    mode = identify_mode_spectanspec(fname)
    instrument_specs = instrument_configs['TANSPEC_'+mode]
    temp_path = pkgpath / instrument_specs['Response']
    return temp_path


def get_stdsky_spectanspec(
        fname,
        instrument_config="config/instrument_templates.config"
):
    # header = read_fits_header(fname)
    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    mode = identify_mode_spectanspec(fname)
    instrument_specs = instrument_configs['TANSPEC_' + mode]
    sky_fname = pkgpath / instrument_specs['StdSky']
    return sky_fname

#################################
#         TIRSPEC               #
#################################


def standardise_header_tirspec(fname: str) -> dict:
    header = read_fits_header(fname)
    # FNUM not in header. Extracting from filename.
    fnum = instruments['TIRSPEC']['sort_filename_key'](fname)
    header['FNUM'] = fnum
    return header


def frame_select_tirspec(fname: str) -> bool:
    return True


def catalog_flag_tirspec(flog_list: list, headers_list: list) -> list:
    filename = flog_list[0]
    flats_kws = ["flat", "cont"]
    arg_kws = ["ar", "arg"]
    flat_check = np.array([
        kw.lower() in filename.lower()
        for kw in flats_kws])
    arg_check = np.array([
        kw.lower() in filename.lower()
        for kw in arg_kws
        ])
    if np.sum(flat_check) > 0:
        flag = "FLAT"
    elif np.sum(arg_check) > 0:
        flag = "ARGON"
    else:
        flag = "OBJECT"
    flog_list.append(flag)
    return flog_list


def load_badpixelmask_tirspec(
        instrument_config="config/instrument_templates.config"
):
    path = read_config(
        get_pkgpath() / instrument_config
    )[
        'TIRSPEC'
    ][
        'BadPixelMask'
        ]

    mask_path = get_pkgpath() / path
    return mask_path


def select_trace_tirspec(
        dataframe,
        instrument_config="config/instrument_templates.config"):
    header = read_fits_header(dataframe)
    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    spec_filter = header["UPPER"]
    grating_items = instrument_configs['TIRSPEC']
    star_trace = grating_items['ContinuumFile'].format(spec_filter,
                                                       spec_filter)
    aperture_label = grating_items['ApertureLabel'].format(spec_filter,
                                                           spec_filter)
    aperturetrace = grating_items['ApertureTraceFilename'].format(spec_filter,
                                                                  spec_filter)

    star_trace = pkgpath / star_trace
    aperture_label = pkgpath / aperture_label
    aperturetrace = pkgpath / aperturetrace
    return star_trace, aperture_label, aperturetrace


def get_template_tirspec(
        lampfname,
        index,
        instrument_config="config/instrument_templates.config"
):
    header = read_fits_header(lampfname)
    pkgpath = get_pkgpath()
    instconfig = pkgpath / instrument_config
    instrument_config = read_config(instconfig)
    slit = header['SLIT']
    band = header['UPPER']
    instrument_specs = instrument_config['TIRSPEC']
    temp_path = instrument_specs['LampTrace_dir']
    template_name_format = instrument_specs['LampTrace_nameformat']
    if band in ["GYJX", "GHKX"]:
        sub_band = band[index+1]
        adding_format = f"{slit}_{band}_{sub_band}"

    elif band in ["YOS", "JOS", "H", "K"]:
        adding_format = f"{slit}_{band}"
    else:
        print(f"No wavelength template defined for TIRSPEC filter: {band}")
        return None

    trace_name = template_name_format.format(adding_format)
    template_path = pkgpath / temp_path / trace_name
    if not template_path.is_file():
        print(f"Wavelength template does not exist: {template_path}")
        return None
    return np.load(template_path)


def call_masterflat_tirspec(
        frame,
        instrument_config="config/instrument_templates.config"
        ):
    pkgpath = get_pkgpath()
    header = read_fits_header(frame)
    slit = header['SLIT']
    if slit.lower() == 'open':
        # Because if it is photometry, slit should be open always.
        method = 'P'
    else:
        # There will be a slit if you are taking spectra.
        method = 'S'
    instconfig = pkgpath / instrument_config
    instrument_configs = read_config(instconfig)
    instrument_items = instrument_configs['TIRSPEC']
    if method == 'P':
        masterflat = instrument_items['PhotFlats']
    else:
        masterflat = instrument_items['SpecFlats']
    band = header['UPPER']
    masterflat_band = masterflat.format(band)
    return pkgpath / masterflat_band


def spectra_post_processing_tirspec(filename):
    """
    Flip extracted 1D TIRSPEC spectra left-right, so blue is on the left.

    Every image extension is reversed along its last axis (the dispersion
    axis, NAXIS1), and the result is written back to the same file. Empty and
    table extensions are left unchanged.

    The LRFLIP keyword in the primary header marks a flipped file, so running
    this function again does not undo the flip.

    Parameters
    ----------
    filename : str or path-like
        FITS file with the extracted spectra. It is modified in place.
    """
    # memmap=False: the file being read is also the one being overwriten
    hdul = fits.open(filename, mode="update", memmap=False)

    if hdul[0].header.get("LRFLIP", False):
        print(f"{filename}: already flipped, skipping.")
        hdul.close()
        return

    n_flipped = 0
    for i, hdu in enumerate(hdul):
        if hdu.data is None:
            continue
        if not isinstance(hdu,
                          (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            print(f"{filename}: extension {i} is not an image, not flipped.")
            continue

        hdu.data = np.flip(hdu.data, axis=-1).copy()
        hdu.header["HISTORY"] = "Flux arrays flipped left-right (uTIRSPEC)"
        n_flipped += 1

    if n_flipped == 0:
        hdul.close()
        raise ValueError(f"{filename}: no image data found to flip.")

    hdul[0].header["LRFLIP"] = (True, "Spectra flipped left-right")
    hdul.flush()    # save the changes, repairinig non-standard header cards
    hdul.close()


# def get_badpixelmask_tirspec()

#################################
#    Function dictionaries      #
#################################


instruments = {
    'SpecTANSPEC':
    {'sort_filename_key': partial(sort_filename_key, regexp=r'(\d+)\.Z\.fits'),
     'standardise_header': standardise_header_spectanspec,
     'frame_select': frame_select_spectanspec,
     'catalog_flag': catalog_flag_spectanspec,
     'masterflat': masterflat_combination,
     'shift_flat': None,
     'select_trace': select_trace_spectanspec,
     'spectra_post_processing': None,
     'get_template': get_template_spectanspec,
     'pixel_offset': pixel_offset_spectanspec,
     'get_stdsky': get_stdsky_spectanspec,
     'inst_response': get_response_spectanspec,
     'badpixelmask': None,
     'fname_regexp': r"^(.*?)-\d{5}\.Z\.fits$",
     'ra': ['A_TRGTRA', 'deg'],
     'dec': ['A_TRGTDE', 'deg'],
     'grouping_keys': ['GRATING', 'SLIT',
                       'A_TRGTRA', 'A_TRGTDE'],
     'flat_kw': ['CONT1', 'CONT2'],
     'flat_grouping_keys': ['GRATING', 'SLIT'],
     'lamp_kw': ['ARGON', 'NEON'],
     'catalog_headers': [
            'FNUM', 'A_UTC', 'DATE_OBS',
            'ITIMEREQ', 'FILTER', 'GRATING', 'SLIT',
            'CALMIR', 'OBJECT',
            'ARGONL', 'NEONL', 'CONT1L', 'CONT2L',
            'A_TRGTRA', 'A_TRGTDE'
            ]
     },
    'TIRSPEC':
    {'sort_filename_key': partial(sort_filename_key, regexp=r'(\d+)\.Z\.fits'),
     'standardise_header': standardise_header_tirspec,
     'frame_select': frame_select_tirspec,
     'catalog_flag': catalog_flag_tirspec,
     'masterflat': call_masterflat_tirspec,
     'shift_flat': call_masterflat_tirspec,
     'select_trace': select_trace_tirspec,
     'spectra_post_processing': spectra_post_processing_tirspec,
     'get_template': get_template_tirspec,
     'pixel_offset': None,
     'get_stdsky': None,
     'inst_response': None,
     'badpixelmask': load_badpixelmask_tirspec,
     'fname_regexp': r"^(.*?)-\d{3}\.Z\.fits$",
     'ra': ['TCSRA', 'hourangle'],
     'dec': ['TCSDEC', 'deg'],
     'grouping_keys': ['UPPER', 'LOWER', 'SLIT',
                       'TCSRA', 'TCSDEC'
                       ],
     'flat_kw': ['FLAT'],
     'flat_grouping_keys': ['UPPER', 'LOWER'],
     'lamp_kw': ['ARGON'],
     'catalog_headers': [
            'FNUM', 'TIME', 'DATE', 'UPPER',
            'LOWER', 'SLIT', 'CALMIR', 'TARGET',
            'TCSRA', 'TCSDEC'
        ]
     },
}
# End
