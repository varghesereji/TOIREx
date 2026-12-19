#!/usr/bin/env python3

"""
Interactive inspection of science and calibration frames.

This module lets the user inspect, accept or reject the science, flat,
sky and lamp frames of each observing group, and writes the text files
that tell the later pipeline stages which frames to combine.

For dithered imaging, ``manual_inspection_obj`` also measures the shift
of each accepted science frame with ``dithering.find_shift`` and uses it
to group consecutive frames taken at the same dither position.
"""

import numpy as np
from pathlib import Path
from collections import defaultdict


from .setups import get_logger

from .utils import extract_number_from_fname
from .obscatalog import read_catalog
from .utils import open_in_editor
from .utils import read_txt_file
from .utils import combine_frames

from .plottings import imageplot
from .instrument import instruments
from .dithering import find_shift
from .dithering import fixed_pattern
from .dithering import resolve_badpixelmask


# Some helper functions


def ask_redo(out_fname, group, config, logger):
    """
    Decide whether to (re)make the output file of a group

    Parameters
    ----------
    out_fname : str or pathlib.Path
        Output file of the group.
    group : str or int
        Group number, used in the messages.
    config : dict or configparser.ConfigParser
        Pipeline configuration; ``config['inits']['MODE']`` is checked.
    logger : logging.Logger
        Logger that receives the decision.

    Returns
    -------
    bool
        True if the file does not exist yet or the user answers 'y' to
        redo it; False if the group should be skipped. Only an explicit
        'y' (or 'yes') redoes an existing group, so pressing Enter keeps
        the existing file.
    """
    out_fname = Path(out_fname)
    if not out_fname.is_file():
        return True
    if config['inits']['MODE'] == 'AUTO':
        redo = False
    else:
        answer = input(f"{out_fname.name} already exists."
                       f"Redo group {group}? y/[n]:")
        redo = answer.strip().lower() in ("y", "yes")
    if redo:
        msg = f"Redoing group {group}; {out_fname.name} will be overwritten"
    else:
        msg = f"Skipping group {group}; keeping {out_fname.name}"
    print(msg)
    logger.info(msg)


def making_title_for_frame(fname, dirname, config):
    """
    Build a plot title showing a frame's filename and header values.

    Parameters
    ----------
    fname : str
        Filename of the frame, as listed in the observation catalogue.
    dirname : str or pathlib.Path
        Directory whose observation catalogue is read with
        ``read_catalog``.
    config : dict or configparser.ConfigParser
        Pipeline configuration; ``config['inits']['DICTKW']`` selects the
        instrument whose ``grouping_keys`` are shown.

    Returns
    -------
    str
        Multi-line title with the filename, each grouping keyword and the
        ``FLAG`` column, formatted with bold Matplotlib mathtext.
        Underscores are escaped for mathtext.
    """
    dictkw = config['inits']['DICTKW']
    header_keys = instruments[dictkw]["grouping_keys"].copy()
    header_keys.append("FLAG")
    catalog_dict = read_catalog(dirname, config, showcatname=False)
    fnames_array = np.array(catalog_dict["FNAME"])
    fname_mask = fnames_array == fname
    title_str = [r"FNAME : $\bf{" + str(fname) + "}$\n"]
    for keys in header_keys:
        col = np.array(catalog_dict[keys])
        value = col[fname_mask][0]

        element = keys + r" : $\mathbf{" + str(value) + "}$\n"
        title_str.append(element)
    title_str = " ".join(title_str)
    # Escape underscores for mathtext
    title_str = title_str.replace("_", r"\_")
    return title_str


def inspect_frames(fnames, titles, logger, task3=False):
    """
    Show frames one at a time in one window and let the user mark them.

    The user moves between frames with 'n' / 'b' and marks frames with
    the keys below; pressing the same key again removes the mark. A
    marked frame shows its mark as a label on the image. Unmarked frames
    are accepted; with ``task3`` they are accepted for all the remaining
    science frames of the group (``aa``) and are not shown again. A
    summary of the marks is printed and logged when the window is closed.

    Keys:

    - ``u`` : reject the frame (with ``task3``: for this science frame
      only, ``r``).
    - ``U`` (Shift+u, ``task3`` only) : reject the frame for all the
      remaining science frames of the group (``ra``).
    - ``T`` (Shift+t, ``task3`` only) : close the window and accept every
      frame of the remaining science frames of the group (``acceptall``).

    Parameters
    ----------
    fnames : list of str or pathlib.Path
        FITS files to inspect.
    titles : list of str
        Plot title of each file.
    logger : logging.Logger
        Logger that receives the summary.
    task3 : bool, optional
        If True, enable the Task 3 keys ``U`` and ``T``.
        Default is False.

    Returns
    -------
    marks : list of str or None
        One entry per file: None (unmarked, i.e. accepted) or ``"reject"``,
        and with ``task3`` also ``"reject_all"``.
    accept_rest : bool
        True if the user pressed 'T'.
    """
    keys = {"u": "reject"}
    controls = ["u = reject"]
    if task3:
        keys.update({"U": "reject_all"})
        controls = ["u = reject", "U = reject for all",
                    "T = accept all remaining"]
    labels = {"reject": ("REJECTED", "red"),
              "reject_all": ("REJECTED FOR ALL", "red")}

    marks = [None] * len(fnames)
    state = {"accept_rest": False}

    def key_actions(key, i):
        if key in keys:
            marks[i] = None if marks[i] == keys[key] else keys[key]
            return "refresh"
        if task3 and key == "T":
            state["accept_rest"] = True
            return "close"
        return None

    def frame_status(i):
        return labels.get(marks[i])

    print("Keys:", " | ".join(controls), "| n = next | b = back")
    unmarked = ("accepted for all science frames" if task3
                else "accepted")
    print(f"Press a key again to undo it. Unmarked frames are {unmarked}.")
    print("Close the window when you are done.")
    imageplot(fnames, title=titles,
              key_actions=key_actions,
              frame_status=frame_status,
              extra_controls=controls)

    names = [Path(f).name for f in fnames]
    for mark, (label, _) in labels.items():
        chosen = [n for n, m in zip(names, marks) if m == mark]
        if chosen:
            msg = f"{label.capitalize()} ({len(chosen)}): {', '.join(chosen)}"
            print(msg)
            logger.info(msg)
    msg = (f"{marks.count(None)} of {len(marks)} frames unmarked,"
           f"so {unmarked}")
    print(msg)
    logger.info(msg)
    if state["accept_rest"]:
        msg = "User pressed 'T': accepting all remaining frames."
        print(msg)
        logger.info(msg)
    return marks, state["accept_rest"]


# Inspection


def manual_inspection_obj(config, dirname):
    """
    Interactively inspect science frames, select frames for combination,
    and generate grouping files for the later combination steps.

    This function reads the object lists (``Objects_flats_group*.txt``) in
    the output directory and writes a matching
    ``ObjectsToCombine_group*.txt`` file for each. Science frames may be
    inspected interactively and accepted or rejected individually, all
    remaining frames may be accepted with the ``acceptall`` command, or all
    frames are accepted automatically in AUTO or time-series mode.

    When dithering is enabled (``config['dither']['DITHERING'] == 'Y'``),
    the shift of each accepted frame from the current reference frame is
    measured with ``find_shift()``, and consecutive frames at the same
    dither position are grouped. A new group (a blank line in the output
    file) is started, with the current frame as the new reference, when
    either:

    - the shift is larger than ``config['dither']['GROUP_TOL']`` pixels
      (default 2), i.e. the telescope has moved to a new dither position,
      or
    - the match is unreliable: ``1 - NCC`` from ``find_shift`` is above
      ``config['dither']['MAX_ERR']`` (default 0.5) or not finite. Such a
      frame starts a new group rather than risk being combined with frames
      from another position, and a warning is logged.

    Before the shifts are measured, the detector-fixed pattern (thermal
    glow, residual dark current, flat-field errors) of the group is
    estimated once with ``fixed_pattern()`` and subtracted from every frame
    inside ``find_shift``. The frames at this stage are not sky-subtracted,
    so without this step the fixed pattern, which is strong in the K band,
    would pull the measured shifts toward zero.

    After the grouping file is written, it is opened in the user's editor
    for manual changes. Blank lines separate groups of frames that should
    **not** be combined.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration containing the initialization,
        visualization, dithering, input and output settings.
    dirname : str or pathlib.Path
        Data directory containing the science frames, which are read from
        ``dirname / <filename>``. The object lists and the grouping files
        written here are in ``config['outputs']['OP_DIR'] / dirname``.

    Notes
    -----
    - Configuration keys used for dithering:

      - ``config['dither']['DITHERING']``: ``'Y'`` to measure shifts.
      - ``config['dither']['GROUP_TOL']``: shift, in pixels, above which a
        new group starts. Optional; default 2. Set it below the smallest
        dither step.
      - ``config['dither']['MAX_ERR']``: largest ``1 - NCC`` accepted as a
        reliable match. Optional; default 0.5.
      - ``config['inputs']['BADPIXMASK']``: bad-pixel mask, see
        ``resolve_badpixelmask``.
      - ``config['dither']['CROP']`` and ``['UPSAMPLE']``: see
        ``find_shift``.

    - The flat used for the shift measurement is
      ``instruments[DICTKW]['shift_flat']``: a read-only function that
      returns the master flat for a frame. Instruments whose
      ``masterflat`` builds or modifies files (e.g. SpecTANSPEC) set it
      to None, and their frames are registered without a flat.
    - During interactive inspection, entering ``acceptall`` accepts the
      current frame and all remaining frames in the current object list.
    - In time-series mode (``config['inits']['TIMESERIES'] == 'Y'``), all
      frames are accepted automatically, each frame is placed in its own
      group, and dithering is disabled.
    - In AUTO mode, all frames are accepted automatically without user
      interaction.
    - When dithering is enabled, each output line contains::

          filename y_shift x_shift

      where the shifts, relative to the group's reference frame, are
      rounded to the nearest integer pixel.
    """
    logger = get_logger("inspect_obj")
    dictkw = config['inits']['DICTKW']
    txtfile_re = "Objects_flats_group*.txt"
    txt_path = Path(config['outputs']['OP_DIR']) / \
        dirname
    files_list = list(txt_path.glob(txtfile_re))
    Obj2CombFile = "ObjectsToCombine_group{}.txt"
    for txtf in files_list:
        number = extract_number_from_fname(txtf.name)
        Obj2Comb_fname = txt_path / Obj2CombFile.format(number[0])
        if Obj2Comb_fname.is_file():
            print(f"{Obj2Comb_fname} already exists")
            redo_decision = input(
                f"Group {number[0]} is already done. Redo? y/[n]:"
            )
            if redo_decision == 'n':
                print(f"Skipping group {number[0]}")
                continue
        Obj2Comb_txt = open(Obj2Comb_fname, 'w')
        print("Group number running:", int(number[0]), "\n")
        logger.info("Calling file " + txtf.name)
        txt_read_list = read_txt_file(txtf)
        # Selecting only the science frames.
        targets_name = [i[0] for i in txt_read_list]
        acceptall = False
        add_space = False
        reference_frame = None
        dithering = config['dither']['DITHERING'] == 'Y'
        if (config['inits']['TIMESERIES'] == 'Y'):
            acceptall = True
            add_space = True
            dithering = False
            print("Making dithering = N since timeseries data")
        elif config['inits']['MODE'] == 'AUTO':
            acceptall = True
            add_space = True

        badpixelmask = resolve_badpixelmask(config)

        # Read-only flat provider (never the flat-building function)
        flat = instruments[dictkw]['shift_flat']
        group_tol = float(config['dither'].get('GROUP_TOL', 2.0))
        max_err = float(config['dither'].get('MAX_ERR', 0.5))
        pattern = None
        if dithering:
            pattern = fixed_pattern(
                [Path(dirname) / t for t in targets_name], flat)

        # Browse all science frames of the group in one window
        browse = not acceptall and config['visual']['SCIENCE'] == 'Y'
        rejected = set()
        if browse:
            titles = [making_title_for_frame(t, dirname, config)
                      for t in targets_name]
            marks, _ = inspect_frames(
                [Path(dirname) / t for t in targets_name], titles, logger)
            rejected = {t for t, m in zip(targets_name, marks) if m}

        for target in targets_name:
            target_fname = Path(dirname) / target
            if browse:
                UserInput = 'r' if target in rejected else 'aa'
            elif acceptall:
                UserInput = 'aa'
            else:
                UserInput = input(
                    'Enter "r" to reject and "aa" to accept:'
                )
            if UserInput == "acceptall":
                acceptall = True
                print("Accepting every single remaining images of this night")
                logger.info("User entered 'acceptall'.")
                logger.info("Accepting everything")
                UserInput = "aa"
            if UserInput == 'r':
                print("Removing", target)
                logger.info(f"Removed: {target}")
                continue
            elif UserInput == 'aa':
                print("Accepting", target)
                logger.info(f"Accepted: {target}")
                line_to_txt = target

                if dithering:
                    logger.info("Finding dithers")
                    if reference_frame is None:
                        reference_frame = target_fname
                        line_to_txt += " 0 0"
                    else:
                        logger.info(f"{reference_frame} vs {target_fname}")

                        shift, err, _ = find_shift(
                            reference_frame, target_fname,
                            config,
                            flatframe=flat,
                            badpixelmask=badpixelmask,
                            fixedpattern=pattern
                        )
                        shift = np.asarray(shift, dtype=float)
                        moved = np.hypot(*shift) > group_tol
                        shift_int = np.rint(shift).astype(int)
                        line_to_txt += " " + " ".join(map(str, shift_int))

                        unreliable = not np.isfinite(err) or err > max_err
                        if unreliable:
                            logger.warning(
                                f"Poor match (1-NCC = {err:.2f}); "
                                "starting a new group to be safe")
                        if moved or unreliable:
                            reference_frame = target_fname
                            Obj2Comb_txt.write("\n")
                        logger.info(f"Shift found {shift}, "
                                    f"1-NCC = {err:.2f}")
                Obj2Comb_txt.write(line_to_txt+"\n")
            if add_space:
                Obj2Comb_txt.write("\n")
        Obj2Comb_txt.close()
        print("Selected filenames are entered into", Obj2Comb_fname)
        print("Add space between the lines which you do not want to group")
        print("Remove the space if you want to combine")
        open_in_editor(Obj2Comb_fname, config)
        logger.info(f"Targets to combine saved in {Obj2Comb_fname}")


def manual_inspection_flats(config, dirname, framecat="FLATS"):
    """
    Interactively inspect and combine the flat or sky frames of each
    science frame.

    For every SCIENCE frame in the object lists, the user accepts or rejects
    each candidate flat (or sky) frame. The accepted frames are combined
    with a biweight estimator, using the bad-pixel mask selected by
    ``config['inputs']['BADPIXMASK']``, and the combined frame's name is
    written to an output list. If every candidate is rejected, the master
    flat is used instead.

    During inspection, the following commands are available:

    - ``r`` : Reject the frame for the current SCIENCE frame only.
    - ``ra`` : Reject the frame for all remaining SCIENCE frames in the
      current group.
    - ``a`` (or any other input): Accept the frame for the current SCIENCE
      frame only.
    - ``aa`` : Accept the frame for all remaining SCIENCE frames in the
      current group.
    - Press Enter without typing anything to accept the current frame and
      all remaining frames in the group without further inspection.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration containing the input, output, instrument and
        visualisation settings. Frames are displayed only if
        ``config['visual']['FLAT']`` is ``'Y'``.
    dirname : str or pathlib.Path
        Directory containing the observation files, relative to
        ``config['outputs']['OP_DIR']``.
    framecat : {'FLATS', 'SKY'}, optional
        Category of frames to inspect. ``'FLATS'`` reads
        ``Objects_flats_group*.txt`` and writes
        ``Objects_finalflats_group*.txt``; ``'SKY'`` reads
        ``Objects_sky_group*.txt`` and writes
        ``Objects_finalsky_group*.txt``. Default is ``'FLATS'``.

    Raises
    ------
    ValueError
        If ``framecat`` is not ``'FLATS'`` or ``'SKY'``.

    Notes
    -----
    Each line of the output file contains the SCIENCE frame name followed by
    the combined frame's name (prefix ``Comb_flats_`` or ``Comb_sky_``), or
    by ``MasterFlat`` when no frame was accepted.
    """
    logger = get_logger("inspect_flat")
    dictkw = config['inits']['DICTKW']

    if framecat == "FLATS":
        txtfile_re = "Objects_flats_group*.txt"
    elif framecat == "SKY":
        txtfile_re = "Objects_sky_group*.txt"
    else:
        raise ValueError(f"Unknown frame category: {framecat}")

    op_path = Path(config['outputs']['OP_DIR']) / \
        dirname
    files_list = list(op_path.glob(txtfile_re))

    print("Use the following instructions to select the frames")
    print("'r': Reject the frame for currect SCIENCE frame")
    print("'ra': Reject the frame from the analysis")
    print("'a': Accept the frame for current SCIENCE frame")
    print("'aa': Accept the frame for the analysis")
    print("Press Enter without anything: Accept all frames without inspection")

    for f in files_list:

        number = extract_number_from_fname(f.name)

        print(f"Group number running: {int(number[0])}\n")
        logger.info(f"Calling file {f.name}")

        read_file = read_txt_file(f)

        always_accept_list = []
        always_reject_list = []
        acceptall = False

        if framecat == "FLATS":
            finalframe_txtfname = "Objects_finalflats_group{}.txt".format(
                number[0]
            )
        elif framecat == "SKY":
            finalframe_txtfname = "Objects_finalsky_group{}.txt".format(
                number[0]
            )
        finalframe_txt = open(op_path / finalframe_txtfname, "w")
        for line in read_file:
            object_name = line[0]
            flats_list = line[1:]
            if not acceptall:
                print("*" * 30)
                print(
                    f"Inspecting {framecat.lower()} for {object_name}"
                )

            selected_flats = []

            # Browse this science frame's flats in one window.
            # Flats already accepted or rejected for all are not shown again.
            browse = not acceptall and config['visual']['FLAT'] == 'Y'
            rejected = set()
            to_show = [t for t in flats_list
                       if t not in always_reject_list
                       and t not in always_accept_list]
            if browse and to_show:
                titles = [making_title_for_frame(t, dirname, config)
                          for t in to_show]
                marks, accept_rest = inspect_frames(
                    [Path(dirname) / t for t in to_show], titles, logger,
                    task3=True)
                for t, m in zip(to_show, marks):
                    if m == "reject":
                        rejected.add(t)
                    elif m == "reject_all":
                        always_reject_list.append(t)
                    else:   # unmarked: accepted for all science frames
                        always_accept_list.append(t)
                if accept_rest:
                    acceptall = True

            for target in flats_list:

                # Permanently rejected
                if target in always_reject_list:
                    # flats_list.remove(target)
                    continue

                # Permanently accepted
                if target in always_accept_list:
                    # print(target, "Is always accepted")
                    selected_flats.append(target)
                    continue
                if browse:
                    if target not in rejected:
                        selected_flats.append(target)
                    continue
                if acceptall:
                    selected_flats.append(target)
                    continue

                UserInput = input(
                    'Enter according to above instruction:'
                ) or 'acceptall'

                if UserInput == 'ra':
                    print("Completely Removing", target)
                    # flats_list.remove(target)
                    always_reject_list.append(target)

                elif UserInput == 'aa':
                    print("Always Accepting", target)
                    always_accept_list.append(target)
                    selected_flats.append(target)

                elif UserInput == 'r':
                    # flats_list.remove(target)
                    print("Rejecting", target)
                    logger.info(f"Rejected: {target}")
                elif UserInput == 'acceptall':
                    acceptall = True
                    print(
                        "Accepting every single remaining images of this night"
                    )
                    logger.info("User entered 'acceptall'.")
                    logger.info("Accepting everything")
                    selected_flats.append(target)
                else:
                    # 'a' or any other input
                    print("Accepting", target)
                    logger.info(f"Accepting {target}")
                    selected_flats.append(target)

            flats_list = selected_flats

            fluxexts = list(config['inputs']['FLUXEXT'])
            varexts = list(config['inputs']['VAREXT'])
            logger.info("Flux extensions: {}".format(fluxexts))
            logger.info("Variance extensions: {}".format(varexts))
            # logger.info("Combining {} by biweight".format(targets_path))

            op_fname = framecat.lower()

            if len(flats_list) > 0:
                mask = resolve_badpixelmask(config)
                logger.info("Combining flat frames")
                logger.info(f"Bad Pixel Mask: {mask}")
                comb_framename = combine_frames(
                    flats_list, op_path,
                    instruments[dictkw]['sort_filename_key'],
                    method='biweight',
                    op_prefix=f"Comb_{op_fname}_",
                    fluxext=fluxexts,
                    varext=varexts,
                    mask=mask)
                logger.info(f"Combined file name: {comb_framename}")
                object_frame_list = (
                    f"{object_name} {comb_framename}\n"
                    )
            else:
                print("No flats available in the night")
                print("Using master flat instead")
                logger.info("No flats available in the night")
                logger.info("Using MasterFlat")
                object_frame_list = (
                    f"{object_name} MasterFlat\n"
                    )
            finalframe_txt.write(object_frame_list)
        finalframe_txt.close()


def manual_inspection_cals(config, dirname):
    """
    Interactively inspect and combine the lamp calibration frames of each
    science frame.

    For every SCIENCE frame in the lamp lists (``Objects_lamps_group*.txt``),
    the candidate lamp frames are split by lamp type with
    ``separate_lamps``. The user accepts or rejects each frame, and the
    accepted frames of each lamp type are combined with a biweight estimator
    into ``Comb_lamp_<lamp>_*`` files. The SCIENCE frame name and the
    combined lamp frame names are written to
    ``Objects_finalcals_group*.txt``.

    During inspection, the following commands are available:

    - ``r`` : Reject the frame for the current SCIENCE frame only.
    - ``ra`` : Reject the frame for all remaining SCIENCE frames in the
      current group.
    - ``aa`` : Accept the frame for all remaining SCIENCE frames in the
      current group.
    - Any other input: accept the frame for the current SCIENCE frame only.
    - Press Enter without typing anything to accept the current frame and
      all remaining frames in the group without further inspection.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration containing the input, output, instrument and
        visualisation settings. Frames are displayed only if
        ``config['visual']['LAMP']`` is ``'Y'``.
    dirname : str or pathlib.Path
        Directory containing the observation files, relative to
        ``config['outputs']['OP_DIR']``.
    """

    logger = get_logger("inspect_cal")
    dictkw = config['inits']['DICTKW']
    txtfile_re = "Objects_lamps_group*.txt"
    op_path = Path(config['outputs']['OP_DIR']) / \
        dirname
    files_list = list(op_path.glob(txtfile_re))
    print("Use the following instructions to select the frames")
    print("'r': Reject the frame for current SCIENCE frame")
    print("'ra': Reject the frame from the analysis")
    print("'a': Accept the frame for current SCIENCE frame")
    print("'aa': Accept the frame for the analysis")
    print("Press Enter without anything: Accept all frames without inspection")

    for f in files_list:
        number = extract_number_from_fname(f.name)

        print("Group number running:", int(number[0]), "\n")
        logger.info(f"Calling file {f.name}")
        read_file = read_txt_file(f)
        always_accept_list = []
        always_reject_list = []
        acceptall = False
        finalcals_txtfname = "Objects_finalcals_group{}.txt".format(number[0])
        finalcals_txt = open(op_path / finalcals_txtfname, "w")
        for line in read_file:
            object_name = line[0]
            txtfile_line = [object_name]
            cals_list = line[1:]
            if not acceptall:
                print("*" * 30)
                print("Inspecting cals for {}".format(object_name))
            lamps_dict = separate_lamps(config, dirname, cals_list)

            # Browse all lamp frames of this science frame (every lamp
            # type) in one window. The lamp type is the FLAG in the title.
            browse = not acceptall and config['visual']['LAMP'] == 'Y'
            rejected = set()
            to_show = [t for filenames in lamps_dict.values()
                       for t in filenames
                       if t not in always_reject_list
                       and t not in always_accept_list]
            if browse and to_show:
                titles = [making_title_for_frame(t, dirname, config)
                          for t in to_show]
                marks, accept_rest = inspect_frames(
                    [Path(dirname) / t for t in to_show], titles, logger,
                    task3=True)
                for t, m in zip(to_show, marks):
                    if m == "reject":
                        rejected.add(t)
                    elif m == "reject_all":
                        always_reject_list.append(t)
                    else:   # unmarked: accepted for all science frames
                        always_accept_list.append(t)
                if accept_rest:
                    acceptall = True

            for lamp, filenames in lamps_dict.items():
                for target in list(filenames):
                    if target in always_reject_list:
                        filenames.remove(target)
                        continue
                    if target in always_accept_list:
                        # print(target, "Is always accepted")
                        continue
                    if browse:
                        if target in rejected:
                            filenames.remove(target)
                            logger.info(f"Removed: {target}")
                        continue

                    if acceptall:
                        UserInput = 'aa'
                    else:
                        UserInput = input(
                            'Enter "r" to reject and "aa" to accept:'
                        ) or 'acceptall'
                    if UserInput == 'ra':
                        print("Completely Removing", target)
                        logger.info(f"Removed: {target}")
                        filenames.remove(target)
                        always_reject_list.append(target)
                    elif UserInput == 'aa':
                        print("Always Accepting", target)
                        logger.info(f"Accepting {target}")
                        always_accept_list.append(target)
                    elif UserInput == 'r':
                        filenames.remove(target)
                        logger.info(f"Removed: {target}")
                    elif UserInput == 'acceptall':
                        acceptall = True
                        print(
                            "Accepting every remaining images of this night"
                        )
                    else:
                        print("Accepting", target)
                fluxexts = list(config['inputs']['FLUXEXT'])
                varexts = list(config['inputs']['VAREXT'])
                logger.info("Flux extensions: {}".format(fluxexts))
                logger.info("Variance extensions: {}".format(varexts))

                logger.info("Combining lamp frames")
                comb_filename = combine_frames(
                    filenames, op_path,
                    instruments[dictkw]['sort_filename_key'],
                    method='biweight',
                    op_prefix="Comb_lamp_"+lamp.lower() + "_",
                    fluxext=fluxexts,
                    varext=varexts)
                logger.info(f"Combined file name: {comb_filename}")

                txtfile_line.append(comb_filename)
            object_cal_list = " ".join(txtfile_line) + "\n"
            finalcals_txt.write(object_cal_list)
        finalcals_txt.close()


def separate_lamps(config, dir_path, lamps_list):
    """
    Group lamp frames by lamp type, using the observation catalogue.

    Parameters
    ----------
    config : dict or configparser.ConfigParser
        Pipeline configuration, passed to ``read_catalog``.
    dir_path : str or pathlib.Path
        Directory whose observation catalogue is read.
    lamps_list : list of str
        Filenames of the lamp frames to group.

    Returns
    -------
    collections.defaultdict
        Mapping from lamp type (the catalogue's ``FLAG`` value) to the list
        of filenames of that type, in catalogue order.
    """
    # Opening the catalogue
    # catalogue = dir_path / config['outputs']['CATALOGUE_NAME']
    catalogue_entries = read_catalog(dir_path, config, showcatname=False)
    catalogue_names = catalogue_entries['FNAME']  # Filenames form catalogue
    catalogue_flags = catalogue_entries['FLAG']  # Flags from catalogue

    # Mask to find position of file in the catalogue
    # Grouping the files based on flag.
    lamps_dict = defaultdict(list)
    for index, filename in enumerate(catalogue_names):
        if filename in lamps_list:
            flag = catalogue_flags[index]
            lamps_dict[flag].append(filename)
    return lamps_dict

# End
