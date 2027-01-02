Executing TOIREx
================

This page explains how to run the full reduction pipeline with the ``toirex``
command. To display a FITS file or perform photometry on a single frame without
running the pipeline, see :doc:`standalone`.

Running the pipeline
--------------------

Before starting, back up your raw data and set up the configuration file
(see :doc:`setup`). ``OP_DIR`` must be set.

Go to the directory that contains your data directories and run

.. code-block:: bash

   toirex <config file name>

For example

.. code-block:: bash

   toirex TOIREX_config.config

If ``DATA`` is blank in the configuration file, TOIREx lists the available
directories and asks which ones to reduce. Separate multiple directories with
commas. The selection is saved in ``dirconfig.config`` inside the output
directory and reused in later runs. To select different directories, delete
that file.

TOIREx then shows the list of tasks and asks which ones to run. Enter one or
more task numbers separated by spaces:

.. code-block:: text

   Enter the tasks you want to run:0 1 2

Run the tasks in order the first time, since each task uses the files written
by the earlier ones. You can stop after any task and continue later with the
same command. The tasks already finished are shown at startup.

If ``MODE = AUTO`` is set in the configuration file, all tasks run in sequence
without asking for task numbers. Some tasks may still ask for input.

Pipeline tasks
--------------

.. list-table::
   :header-rows: 1
   :widths: 10 45 45

   * - Task
     - What it does
     - What you do
   * - 0
     - Creates a catalogue of the FITS files
     - Nothing
   * - 1
     - Groups the frames by instrument setup
     - Choose the groups to reduce
   * - 2
     - Displays the science frames
     - Reject bad frames and check the grouping
   * - 3
     - Displays and combines the flat and lamp frames
     - Reject bad frames
   * - 4
     - Combines frames and applies the flat correction
     - Nothing
   * - 5
     - Combines or subtracts the dithered frames
     - Align the frames, or enter the pairs to subtract
   * - 6
     - Extracts the photometry or spectra
     - Select the sources, if manual selection is enabled

All output files are written to ``<OP_DIR>/<data directory>/``. In the file
names below, ``N`` is the group number.

Several tasks open a text file in the editor set by ``EDITOR``. Check the file,
edit it if needed, then save and close it to continue.

Task 0: Create the catalogue
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Reads the headers of the FITS files and writes the catalogue file named by
``CATALOGUE_NAME``. Files matching ``EXCLUDE_REG`` are left out. If the
catalogue already exists, this task is skipped. Delete the catalogue to create
it again.

Task 1: Select the frames
^^^^^^^^^^^^^^^^^^^^^^^^^

Groups the frames and opens the summary, ``Grouped_txtfile.txt``. Note the
numbers of the groups you want, close the file, and enter them separated by
spaces. Enter ``n`` to select the frames by regular expression instead.

The science frames and their calibration frames are then written to
``Objects_flats_groupN.txt`` and, for spectroscopy,
``Objects_lamps_groupN.txt``. Remove any frame you do not want to use.

Task 2: Inspect the science frames
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Displays all science frames of a group in one window.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Action
   * - ``n`` / ``b``
     - Next / previous frame
   * - ``u``
     - Reject the frame. Press again to undo.

Close the window when you are done. Frames that are not marked are accepted.

The accepted frames are written to ``ObjectsToCombine_groupN.txt``. Frames on
consecutive lines are combined. A blank line separates frames that should not
be combined, such as those at different dither positions. Add or remove blank
lines to change the grouping.

To inspect a group again, delete its ``ObjectsToCombine_groupN.txt`` and run
Task 2.

Task 3: Inspect the flat and lamp frames
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Works like Task 2, with two additional keys:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Action
   * - ``u``
     - Reject the frame for the current science frame only
   * - ``U``
     - Reject the frame for all science frames in the group
   * - ``T``
     - Accept all remaining frames and close the window

The accepted frames are combined. If no flat is accepted, the master flat of
the instrument is used. Lamp frames are inspected only for spectroscopy.

Task 4: Clean the frames
^^^^^^^^^^^^^^^^^^^^^^^^

Combines the science frames at each dither position and applies the flat
correction. Cosmic rays are removed if ``REMOVECR = Y``. For photometry, a
median sky frame made from the dithered frames is also subtracted.

Task 5: Process the dithered frames
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

TOIREx asks for an output filename prefix. Press Enter to accept the suggested
one.

**Photometry.** The dithered frames are aligned, combined into one image, and
given a WCS solution. If ``AUTODITHER = N``, a window opens to align the frames
by hand:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - Action
   * - Click a small frame
     - Select the frame to move
   * - Arrow keys
     - Move by 1 pixel
   * - Shift + arrow keys
     - Move by 10 pixels
   * - ``d``
     - Show the difference from the reference frame
   * - ``r``
     - Reset the shift of the selected frame

Close the window to continue. The WCS method is set by ``MODE`` in the
``[wcs]`` section. If the ``LOCAL`` or ``AUTO`` method fails, TOIREx continues
with the manual method.

**Spectroscopy.** Enter the dither pairs to subtract, separated by spaces. For
example, ``AB BA`` produces A-B and B-A. A single letter, such as ``A``, keeps
that position without subtraction.

Task 6: Extract the data
^^^^^^^^^^^^^^^^^^^^^^^^

**Photometry.** Finds the sources and measures them using the settings in the
``[photometry]`` section. See :ref:`tophot` for selecting sources and for the
contents of the output table. The results are saved as
``<frame>.phot.fits`` and, with RA and Dec added, ``<frame>.phot.wcs.fits``.

**Spectroscopy.** Extracts the spectra and applies the wavelength calibration.
Flux calibration and combination of the spectra are applied if ``FLUX_CALIB``
and ``SCOMBINE`` are ``Y``.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Output file
     - Contents
   * - ``*.ms.fits``
     - Extracted spectra
   * - ``*.ms.wlc.fits``
     - Wavelength-calibrated spectra
   * - ``*.ms.wlc.flc.fits``
     - Flux-calibrated spectra
   * - ``*.avg.fits``
     - Combined spectra
