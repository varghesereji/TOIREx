Standalone Tools
================

TOIREx provides two commands that work without running any pipeline task:

* ``toview`` displays FITS images and spectra.
* ``tophot`` performs photometry on a single frame.

Add ``--help`` to either command to list its options. To run the full reduction
pipeline, see :doc:`running`.

.. _toview:

Viewing images and spectra: ``toview``
--------------------------------------

Use ``toview`` to display a FITS file. No configuration file is needed.

.. code-block:: bash

   toview image.fits

The window has controls for the display range, stretch and colormap. Click two
points on the image to plot the counts along the line between them, with a
Gaussian fit and its FWHM.

.. figure:: _static/linecut_plot_toview.png
   :width: 80%
   :align: center
   :alt: The toview window showing a FITS image

   The ``toview`` window with the display controls, and line cut plot.

To browse several files in one window, give all the names. Press ``n`` for the
next file and ``b`` for the previous one.

.. code-block:: bash

   toview image1.fits image2.fits image3.fits

To examine the radial profile of a source, use the aperture mode:

.. code-block:: bash

   toview image.fits --aperture aperture
   
.. figure:: _static/apertureplot_toview.png
   :width: 80%
   :align: center
   :alt: The toview window showing a FITS image

   The ``toview`` window in aperture mode with the display controls, and aperture profile plots.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Control
     - Action
   * - Ctrl + click
     - Select a source
   * - Shift + click
     - Remove the nearest selected source
   * - ``a``
     - Plot the radial profile of the last selected source

The mouse controls do not work while the zoom or pan tool of the window is
active.

To plot a spectrum, give the extension containing the wavelength with
``--xext``:

.. code-block:: bash

   toview spectrum.fits --ext 0 --xext 1

In the wavelength-calibrated files written by TOIREx, the wavelength is in the
extension named ``Wavelength``. Run ``fitsinfo spectrum.fits`` to find its
number.

.. list-table:: Options of ``toview``
   :header-rows: 1
   :widths: 25 60 15

   * - Option
     - Description
     - Default
   * - ``--ext``
     - Extension to display
     - ``0``
   * - ``--xext``
     - Extension to use as the x axis. If not given, the file is displayed as
       an image. Enter "pix" to plot the spectra in pixel unit.
     - None
   * - ``--aperture``
     - Mouse mode for images: ``drawline`` or ``aperture``
     - ``drawline``

.. _tophot:

Photometry on a single frame: ``tophot``
----------------------------------------

Use ``tophot`` to perform aperture or PSF photometry directly on a reduced
frame:

.. code-block:: bash

   tophot <frame> <config file name> <output file>

For example

.. code-block:: bash

   tophot image.fits TOIREX_config.config image_phot.fits --var 1

The configuration file is the same one used by the pipeline (see
:doc:`setup`). The main settings
in its ``[photometry]`` section are:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Use
   * - ``METHOD``
     - ``Aperture`` or ``PSF``
   * - ``FINDSOURCE``
     - ``AUTO`` to detect sources, ``MANUAL`` to select them on the image
   * - ``EDITSOURCE``
     - ``YES`` to check and edit the detected sources
   * - ``FWHM``, ``THRESHOLD``
     - Source detection settings
   * - ``RADIUS``, ``BKGWINDOWS``
     - Aperture radius and background annulus, in pixels

**Selecting sources.** With ``FINDSOURCE = MANUAL`` or ``EDITSOURCE = YES``,
the image opens in a window. Use Ctrl + click to add a source and Shift + click
to remove one, then close the window to start the photometry. At least one
source must be selected. The positions are saved in the file named by
``SOURCELIST``, in the same directory as the frame. With
``FINDSOURCE = MANUAL``, they are loaded again the next time.

.. list-table:: Options of ``tophot``
   :header-rows: 1
   :widths: 20 60 20

   * - Option
     - Description
     - Default
   * - ``--flux``
     - Extension containing the image. This is used instead of ``FLUXEXT`` in
       the configuration file.
     - ``0``
   * - ``--var``
     - Extension containing the variance
     - ``VAREXT`` in the configuration file

If the frame has no variance extension, set ``VAREXT = None`` in the
configuration file. The flux array is then used as the variance.

.. note::

   Sources are always detected and displayed using extension 0, whatever the
   value of ``--flux``. The image should therefore be in extension 0.

**Output.** For the example above, the following files are written:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``image_phot.fits``
     - Photometry table, in the ``PHOTOMETRY`` extension
   * - ``image_phot.wcs.fits``
     - The same table with RA and Dec. Written only if the frame has a WCS.
   * - ``Photometry_plots/``
     - Plots of the selected sources and, for PSF photometry, the residuals.
       Created in the directory of the frame.
   * - ``tophot.log``
     - Log file, in the directory of the output file

The table contains the position, flux and signal-to-noise ratio (``snr``) of
each source. The net flux is in ``flux_net`` for aperture photometry and
``flux_fit`` for PSF photometry. If ``SAVE_MAGNITUDE = Y``, the instrumental
magnitude and its uncertainty are added as ``mag`` and ``mag_err``.

An existing output file with the same name is overwritten.
