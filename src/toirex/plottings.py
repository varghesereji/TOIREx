import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from matplotlib.patches import Circle
from astropy.wcs import WCS
import warnings

from matplotlib.backends.backend_pdf import PdfPages

from matplotlib.widgets import RadioButtons
from matplotlib.widgets import RangeSlider
from astropy.visualization import ImageNormalize
from astropy.visualization import ZScaleInterval
from astropy.visualization import LinearStretch
from astropy.visualization import LogStretch
from astropy.visualization import SqrtStretch


from .utils import read_fits_data
from .utils import read_fits_header
from .utils import fit_gaussian_profile
from .image_utils import select_source
from .image_utils import get_radial_profile
from .image_utils import make_cutout
from .io_utils import launch_simbad_gui


def plot_epsf(epsf, fitted_stars, plot_fname="epsf_plot.pdf",
              show_plot=True):
    """
    Create diagnostic plots for the generated effective PSF (ePSF).

    This function generates a two-page PDF containing the constructed ePSF
    and the stellar cutouts used to build it. Optionally, the figures can
    also be displayed interactively.

    Parameters
    ----------
    epsf : `photutils.psf.ImagePSF` or `photutils.psf.EPSFModel`
        Effective PSF model produced by the ePSF builder.
    fitted_stars : `photutils.psf.EPSFStars`
        Collection of fitted stellar cutouts used to construct the ePSF.
    plot_fname : str or pathlib.Path, optional
        Full path and filename for the output PDF. If the filename does not
        have a ``.pdf`` extension (case-insensitive), it is added
        automatically. Default is ``"epsf_plot.pdf"``.
    show_plot : bool, optional
        If `True`, display the generated figures after saving them to the
        PDF. If `False`, close the figures without displaying them.
        Default is `True`.

    Notes
    -----
    The generated PDF contains two pages:

    1. The effective PSF image.
    2. The stellar cutouts used to construct the ePSF, annotated with their
       index and fitted center coordinates.
    """
    plot_fname = Path(plot_fname)
    if plot_fname.suffix.lower() != ".pdf":
        plot_fname = plot_fname.with_suffix(".pdf")

    pdf = PdfPages(plot_fname)

    # Plotting epsf, page 1
    fig1, ax = plt.subplots(figsize=(12, 12))
    axim = ax.imshow(epsf.data, origin="lower")
    fig1.colorbar(axim)
    fig1.suptitle("Effective PSF")
    fig1.tight_layout(rect=[0, 0, 1, 0.97])
    pdf.savefig(fig1, bbox_inches="tight")

    # Plotting stars used
    n = len(fitted_stars)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig2, axes = plt.subplots(nrows, ncols,
                              figsize=(2*ncols, 2*nrows))
    axes = np.atleast_1d(axes).ravel()

    for i, (ax, star) in enumerate(zip(axes, fitted_stars), start=1):
        ax.imshow(star.data, origin="lower", cmap="gray")
        x, y = star.center
        ax.set_title(f"{i}\n{x:.1f},{y:.1f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for x in axes[n:]:
        x.axis("off")
    fig2.suptitle("Stars used to make ePSF")
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    pdf.savefig(fig2, bbox_inches="tight")
    pdf.close()

    if show_plot:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)

    print("ePSF saved as:", plot_fname)


def save_residualimg(data, residual, fname="Residual_plot.pdf",
                     show_plot=True):
    """
    Save a comparison plot of the data, model, and residual image.

    The figure contains three panels showing the original data, the fitted
    model (computed as ``data - residue``), and the residual image. All
    panels are displayed using the same intensity scale for direct
    comparison, with a shared colourbar.

    Parameters
    ----------
    data : ndarray
        Original image data.
    residual : ndarray
        Residual image, defined as the difference between the data and the
        fitted model.
    fname : str or pathlib.Path, optional
        Filename for the output figure. The default is
        ``"Residue_plot.pdf"``.
    show_plot : bool, optional
        If `True`, display the figure after saving. Otherwise, close the
        figure without displaying it.

    Returns
    -------
    None
    """
    vmin = np.nanmean(data) - 2.0 * np.nanstd(data)
    vmax = np.nanmean(data) + 2.0 * np.nanstd(data)

    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 5))
    fig.subplots_adjust(right=0.88)
    im = ax[0].imshow(data, vmin=vmin, vmax=vmax, origin='lower')
    ax[1].imshow(data - residual, vmin=vmin, vmax=vmax, origin='lower')
    ax[2].imshow(residual, vmin=vmin, vmax=vmax, origin='lower')
    ax[0].set_title("Data")
    ax[1].set_title("Model")
    ax[2].set_title("Residual Image")

    # Create a dedicated axis for the colorbar
    cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
    fig.colorbar(im, cax=cax)

    # fig.tight_layout()
    plt.savefig(fname)
    print(f"Saving the residual image as {fname}")
    if show_plot:
        plt.show()
    else:
        plt.close()


def imageplot(fname, ext=0, title=None, line_profile='drawline',
              get_target=False, centroid_list=None,
              aperture_radii=(10, 15, 20),
              save_plot=None,
              show_plot=True,
              key_actions=None,
              frame_status=None,
              extra_controls=None,
              **kwargs):
    """
    Display one or more FITS image with interactive visualization tools.

    The displayed image includes controls for adjusting the intensity
    range, image stretch, and colormap. Depending on the selected
    interactive mode, line profiles can be drawn or source apertures can
    be selected directly on the image.

    When several files are given, they are shown one at a time in the same
    window: press 'n' for the next file and 'b' to go back to the previous
    one (the list wraps around at both ends). The vmin/vmax, stretch,
    colormap and zoom/pan of the current frame are carried over to the
    next one.

    Parameters
    ----------
    fname : str, or pathlib.Path, or list of these
        Path to the FITS image, or a list of paths to browse.
    ext : int, optional
        FITS extension containing the image data. Default is 0.
    title : str or pathlib.Path, or list of these, optional
        Title displayed above the image, or one title per file. If a
        `Path` object is supplied, only its filename is displayed.
    line_profile : {'drawline', 'aperture'}, optional
        Interactive mode to enable. ``'drawline'`` enables interactive
        line-profile measurements, while ``'aperture'`` enables
        interactive aperture selection. Default is ``'drawline'``.
    get_target : bool, optional
        If `True`, query SIMBAD for target information after selecting a
        source in aperture mode. Default is `False`.
    centroid_list : list, optional
        Initial list of source centroids for the first file. Existing
        apertures are displayed when aperture mode is enabled. If `None`,
        an empty list is used.
    aperture_radii : tuple of float, optional
        Tuple specifying the source aperture radius, background inner
        radius, and background outer radius as
        ``(source_radius, bkg_inner, bkg_outer)``. Used only when
        ``line_profile='aperture'``. Default is ``(10, 15, 20)``.
    save_plot : str or pathlib.Path, optional
        Filename to save the displayed figure. If `None`, the figure is
        not saved. Default is `None`.
    show_plot : bool, optional
        If `True`, display the winow sources overlaid on the image.
        Default is `True`.
    key_actions : callable, optional
        ``key_actions(key, i)`` is called for every key press, with the
        key name and the index of the file on screen. Return ``"close"``
        to close the window, any other true value to redraw the status
        label (see ``frame_status``), or None to do nothing. Default is
        None.
    frame_status : callable, optional
        ``frame_status(i)`` returns ``(text, color)`` to show as a label
        on file ``i``, or None for no label. Default is None.
    extra_controls : list of str, optional
        Extra entries for the controls help line at the bottom of the
        window, e.g. ``["u = reject"]``. Default is None.

    **kwargs
        Additional keyword arguments passed to
        `matplotlib.axes.Axes.imshow`.

    Returns
    -------
    ndarray or list of ndarray
        Array containing the selected source centroids. If
        ``get_target=True``, additional target information returned by
        the SIMBAD query is included for each selected source. When
        several files are given, a list with one such array per file.

    Raises
    ------
    ValueError
        If ``aperture_radii`` does not contain exactly three values or if
        the radii do not satisfy
        ``source_radius < bkg_inner < bkg_outer``.

    Notes
    -----
    In aperture mode, the following mouse interactions are available:

    - **Ctrl + Left Click** : Add a source after centroid refinement.
    - **Shift + Left Click** : Remove the nearest selected source.
    """
    fnames = list(fname) if isinstance(fname, (list, tuple)) else [fname]
    n_files = len(fnames)

    if line_profile == 'aperture':
        if len(aperture_radii) != 3:
            raise ValueError(
                "'aperture_radii' must contain "
                "(source_radius, bkg_inner, bkg_outer)."
                )
        radius, bkg_in, bkg_out = aperture_radii
        if not (radius < bkg_in < bkg_out):
            raise ValueError(
                "Expected source_radius < bkg_inner < bkg_outer."
                )
    # One list of selected apertures per file, kept while browsing
    centroids = [[] for _ in fnames]
    if centroid_list is not None:
        centroids[0] = centroid_list

    def make_title(i):
        t = title[i] if isinstance(title, (list, tuple)) else title
        if isinstance(t, Path):
            t = t.name
        if n_files > 1:
            t = f"[{i + 1} / {n_files}] {t or Path(fnames[i]).name}"
        if t is not None:
            t += f" (ext {ext})"
        return t

    first_data = read_fits_data(fnames[0], ext=ext)
    # Starting limits from ZScale (as in ds9/IRAF); a vmin/vmax passed
    # in by the caller still takes priority
    z_lo, z_hi = ZScaleInterval().get_limits(first_data)
    kwargs.setdefault("vmin", z_lo)
    kwargs.setdefault("vmax", z_hi)
    if "origin" not in kwargs:
        kwargs["origin"] = "lower"
    if "cmap" not in kwargs:
        kwargs["cmap"] = "gray"

    # --- Initial normalization ---
    interval = ZScaleInterval()

    fig = plt.figure(figsize=(9, 9))
    gs = GridSpec(
        nrows=1,
        ncols=3,
        width_ratios=[1.2, 6, 0.25],  # controls | image | colorbar
        wspace=0.05,
        figure=fig
        )

    # --- Sliders for vmin/vmax ---
    ax_range = plt.axes([0.25, 0.05, 0.5, 0.035])
    s_range = RangeSlider(
        ax=ax_range,
        label='vmin/vmax',
        valmin=np.nanpercentile(first_data, 1),
        valmax=np.nanpercentile(first_data, 99.9),
        valinit=(kwargs['vmin'], kwargs['vmax']),
        )

    # --- Radio buttons for stretch ---
    ax_stretch = fig.add_axes([0.005, 0.55, 0.12, 0.25])
    stretch_buttons = RadioButtons(ax_stretch, ('linear', 'sqrt', 'log'))

    # --- Radio buttons for colormap ---
    ax_cmap = fig.add_axes([0.005, 0.25, 0.12, 0.25])
    cmap_buttons = RadioButtons(ax_cmap, ('gray', 'viridis', 'inferno'))

    # --- Controls help at the bottom, like the dither aligner ---
    controls = []
    if line_profile == 'aperture':
        controls += ["Ctrl + Click = select aperture",
                     "Shift + Click = remove aperture",
                     "a = radial profile of last source"]

    controls += list(extra_controls or [])
    if n_files > 1:
        controls += ["n = next", "b = back"]
    if controls:
        fig.text(0.5, 0.01, " | ".join(controls), ha="center", fontsize=9)

    # What is shown right now; replaced by load() on 'n' / 'b'
    current = {"data": None,
               "ax": None,
               "im": None,
               "cax": None,
               "cids": [],
               "index": 0,
               "status": None}

    def show_status():
        """
        Draw the label from ``frame_status`` on the image.
        """
        if frame_status is None:
            return
        if current["status"] is not None:
            current["status"].remove()
            current["status"] = None
        status = frame_status(current["index"])
        if status:
            text, color = status
            current["status"] = current["ax"].text(
                0.02, 0.98, text, transform=current["ax"].transAxes,
                color=color, fontsize=16, fontweight="bold",
                ha="left", va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor=color))

    def apply_norm():
        stretch = {
            'linear': LinearStretch(),
            'sqrt': SqrtStretch(),
            'log': LogStretch()
        }[stretch_buttons.value_selected]
        vmin, vmax = s_range.val
        norm = ImageNormalize(current["data"],
                              interval=interval,
                              stretch=stretch,
                              vmin=vmin, vmax=vmax)
        current["im"].set_norm(norm)

    # --- Update function ---
    def update(_):
        apply_norm()
        current["im"].set_cmap(cmap_buttons.value_selected)

    # --- Connect the widgets ---
    s_range.on_changed(update)
    stretch_buttons.on_clicked(update)
    cmap_buttons.on_clicked(update)

    def load(i):
        """
        Draw file ``i`` in the image panel of the same window.
        """
        current["index"] = i
        data = first_data if i == 0 else read_fits_data(fnames[i], ext=ext)
        wcs = WCS(read_fits_header(fnames[i], ext=ext))
        old_ax, old_im = current["ax"], current["im"]

        # Click/key handlers of the previous image must stop firing
        for cid in current["cids"]:
            fig.canvas.mpl_disconnect(cid)

        if old_ax is not None:
            # Remember zoom/pan so the next frame shows the same region
            xlim, ylim = old_ax.get_xlim(), old_ax.get_ylim()
            old_ax.remove()

        # A new axes each time, because each file can have its own WCS
        if wcs.is_celestial:
            ax = fig.add_subplot(gs[0, 1], projection=wcs)
            ax.coords[0].set_axislabel('RA')
            ax.coords[1].set_axislabel('Dec')
        else:
            ax = fig.add_subplot(gs[0, 1])

        im = ax.imshow(data, **kwargs)
        current.update(data=data, ax=ax, im=im)

        if old_ax is not None:
            im.set_cmap(old_im.get_cmap())
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        lo = min(np.nanpercentile(data, 1), s_range.val[0])
        hi = max(np.nanpercentile(data, 99.9), s_range.val[1])
        s_range.valmin, s_range.valmax = lo, hi
        s_range.ax.set_xlim(lo, hi)
        apply_norm()

        # A fresh colorbar axes: reusing the old one would keep
        # every previous image (and its data) alive in memory
        if current["cax"] is not None:
            current["cax"].remove()
        current["cax"] = fig.add_subplot(gs[0, 2])
        cbar = fig.colorbar(im, cax=current["cax"])
        cbar.set_label("Counts")

        t = make_title(i)
        if t is not None:
            ax.set_title(t, loc="left")

        # The old label went away with the old axes
        current["status"] = None
        show_status()

        if line_profile == 'drawline':
            current["cids"] = [enable_line_profile(fig, ax, data)]
        elif line_profile == 'aperture':
            current["cids"] = []
            select_aperture(fig, ax, data,
                            radius=radius,
                            bkgs=(bkg_in, bkg_out),
                            get_target=get_target,
                            centroids_list=centroids[i],
                            cids=current["cids"])
        else:
            current["cids"] = []

        # The toolbar's zoom history points at the removed axes
        if old_ax is not None and fig.canvas.toolbar is not None:
            fig.canvas.toolbar.update()

    load(0)
    plt.tight_layout()

    connect_navigation(fig, n_files, load)

    if key_actions is not None:
        def on_action_key(event):
            if event.key is None:
                return
            result = key_actions(event.key, current["index"])
            if result == "close":
                plt.close(fig)
            elif result:
                show_status()
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("key_press_event", on_action_key)

    if show_plot:
        plt.show()
    if save_plot is not None:
        print("Plot saved", save_plot)
        fig.savefig(save_plot)

    if not show_plot:
        plt.close(fig)

    def to_array(rows):
        # Coordinate-only rows: let NumPy infer the numeric dtype, as before,
        # so callers like targetfind_manual can pass them to photutils.
        # Rows with SIMBAD metadata mix strings and numbers: keep as objects.
        has_meta = any(len(row) > 2 for row in rows)
        return np.array(rows, dtype=object if has_meta else None)

    if n_files == 1:
        return to_array(centroids[0])
    return [to_array(c) for c in centroids]


def enable_line_profile(fig, ax, image):
    line_coords = []
    # plt.show()
    # annotation = None

    def onclick(event):
        nonlocal line_coords

        toolbar = fig.canvas.toolbar

        if toolbar.mode != '':
            return

        if event.inaxes != ax:
            return
        xdata, ydata = event.xdata, event.ydata
        line_coords.append((xdata, ydata))
        # if len(line_coords) == 1:
        # ax.plot(xdata, ydata, 'o', color='red')
        if len(line_coords) == 2:
            (x0, y0), (x1, y1) = line_coords

            # Draw the ine
            ax.plot([x0, x1], [y0, y1], color='red')
            fig.canvas.draw()

            # Sample pixels along the line
            length = int(np.hypot(x1-x0, y1-y0))
            x, y = np.linspace(x0, x1, length), np.linspace(y0, y1, length)
            counts = image[y.astype(int), x.astype(int)]  # nearest neighbor
            x, counts, fitted_counts, g_fit = fit_gaussian_profile(counts)
            # Show counts plot
            plt.figure()
            plt.plot(x, counts, label="Profile")
            plt.plot(x, fitted_counts, label="Gaussian fit", linestyle='--')
            plt.xlabel("Pixel index along line")
            plt.ylabel("Counts")
            plt.title("Counts along line")
            plt.annotate(
                f"fwhm : {2.355*g_fit.stddev.value:.3f}",
                xy=(0, 1),
                xycoords='axes fraction',
                xytext=(10, 10),
                textcoords='offset points',
                color='black',
                fontsize=9,
                bbox=dict(boxstyle='round, pad=0.3', fc='white', alpha=0.5)
                )

            plt.show()

            line_coords = []  # Reset for next line

    # Return the connection id so the caller can disconnect it
    return fig.canvas.mpl_connect("button_press_event", onclick)


def mark_source(ax, center,
                radius=10,
                bkgs=(15, 20)):
    """
    Draw the source aperture and background annulus on an axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which the apertures are drawn.
    center : tuple of float
        ``(x, y)`` coordinates of the source centre in pixel units.
    radius : float, optional
        Radius of the source aperture in pixels. Default is 10.
    bkgs : tuple of float, optional
        Inner and outer radii of the background annulus in pixels, given
        as ``(inner_radius, outer_radius)``. Default is ``(15, 20)``.

    Returns
    -------
    source : matplotlib.patches.Circle
        Circle representing the source aperture.
    bkg_in : matplotlib.patches.Circle
        Circle representing the inner boundary of the background annulus.
    bkg_out : matplotlib.patches.Circle
        Circle representing the outer boundary of the background annulus.

    Raises
    ------
    ValueError
        If ``bkgs`` does not contain exactly two radii or if the inner
        radius is greater than or equal to the outer radius.
    """

    common = dict(facecolor="none", linewidth=2)

    # source aperture
    source = Circle(center,
                    radius=radius,
                    edgecolor='red',
                    **common)

    # bkg circles
    if len(bkgs) != 2:
        raise ValueError(
            "'bkgs' must contain (inner_radius, outer_radius)."
        )

    if bkgs[0] >= bkgs[1]:
        raise ValueError(
            "Background inner radius must be smaller than outer radius."
        )

    bkg_in = Circle(center, bkgs[0],
                    edgecolor='green',
                    **common)

    bkg_out = Circle(center, bkgs[1],
                     edgecolor='green',
                     **common)

    for patch in (source, bkg_in, bkg_out):
        ax.add_patch(patch)

    return source, bkg_in, bkg_out


def select_aperture(fig,
                    ax,
                    image,
                    radius=10,
                    bkgs=(15, 20),
                    get_target=False,
                    centroids_list=None,
                    cids=None):
    """
    Interactively select source apertures on an image.

    Existing sources are displayed using a circular source aperture and
    background annulus. Additional sources can be selected by holding the
    Ctrl key and clicking near a source, while the nearest selected source
    can be removed by holding the Shift key and clicking near it. The
    clicked position is refined by centroiding within a small region
    around the click location.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing the displayed image.
    ax : matplotlib.axes.Axes
        Axes on which the image is displayed.
    image : ndarray
        Two-dimensional image array.
    radius : float, optional
        Radius of the source aperture in pixels. Default is 10.
    bkgs : tuple of float, optional
        Inner and outer radii of the background annulus in pixels, given
        as ``(inner_radius, outer_radius)``. Default is ``(15, 20)``.
    get_target : bool, optional
        If `True`, prompt for SIMBAD target information after selecting a
        source and store the returned metadata together with the source
        coordinates. Default is `False`.
    centroids_list : list, optional
        Initial list of source centroids. Each element must contain at
        least the source coordinates as ``[y, x]``. If `None`, an empty
        list is created.
    cids: list, optional
        If given, the ids of the event connections made here are appended
        to it, so the caller can disconnect them later.

    Returns
    -------
    list
        Updated list of source centroids. If ``get_target=True``, each
        entry additionally contains the target name, equatorial
        coordinates, and proper motions returned by the SIMBAD query.

    Notes
    -----
    The following mouse interactions are supported:

    - **Ctrl + Left Click**: Add a source after centroid refinement.
    - **Shift + Left Click**: Remove the nearest selected source.

    The display is updated interactively as sources are added or removed.
    """
    if centroids_list is None:
        centroids_list = []

    aperture_patches = []

    # Draw existing apertures
    for c in centroids_list:
        y_center, x_center = c[:2]

        source, bkg_in, bkg_out = mark_source(
            ax,
            (x_center, y_center),
            radius=radius,
            bkgs=bkgs
        )

        aperture_patches.append(
            (source, bkg_in, bkg_out)
        )

    fig.canvas.draw_idle()

    def add_source(xdata, ydata):
        """Add a source near the clicked position"""

        half_box = 10

        y0 = max(0, int(ydata) - half_box)
        y1 = min(image.shape[0], int(ydata) + half_box)
        x0 = max(0, int(xdata) - half_box)
        x1 = min(image.shape[1], int(xdata) + half_box)
        sel_reg = image[y0:y1, x0:x1]

        centroid = select_source(sel_reg)

        x_center = centroid[1] + x0
        y_center = centroid[0] + y0

        source, bkg_in, bkg_out = mark_source(
            ax,
            (x_center, y_center),
            radius=radius,
            bkgs=bkgs
        )

        aperture_patches.append(
            (source, bkg_in, bkg_out)
        )

        if get_target:
            coords = launch_simbad_gui()
            centroids_list.append([
                int(y_center),
                int(x_center),
                coords["name"],
                coords["ra"],
                coords["dec"],
                coords["pmra"],
                coords["pmdec"],
            ])
        else:
            centroids_list.append(
                [
                    y_center,
                    x_center
                ]
            )

    def remove_source(xdata, ydata):
        """Remove the nearest selected source."""

        if not centroids_list:
            return
        points = np.asarray([c[:2] for c in centroids_list], dtype=float)

        distances = np.sqrt(
            (points[:, 0] - ydata)**2 +
            (points[:, 1] - xdata)**2
        )
        idx = np.argmin(distances)
        centroids_list.pop(idx)
        # aperture_patches.pop(idx).remove()
        source, bkg_in, bkg_out = aperture_patches.pop(idx)

        for patch in (source, bkg_in, bkg_out):
            patch.remove()

    def show_profile():
        """Display the radial profile of the most recently selected source."""

        if not centroids_list:
            print("No source selected.")
            return

        y_center, x_center = centroids_list[-1][:2]

        edge_radii = np.arange(bkgs[1] + 10)
        rp_raw = get_radial_profile(
            image,
            (x_center, y_center),
            edge_radii=edge_radii,
        )

        ring = (rp_raw.radius > bkgs[0]) & (rp_raw.radius <= bkgs[1])
        bkg = np.nanmedian(rp_raw.profile[ring])

        # Source statistic: first finite (central) bin minus bkg
        finite = np.flatnonzero(np.isfinite(rp_raw.profile))
        if finite.size == 0 or not np.isfinite(bkg):
            print("Profle or bkg is not finite; cannot fit.")
            return

        source_signal = rp_raw.profile[finite[0]] - bkg
        sign = 1 if source_signal >= 0 else -1

        rp = get_radial_profile(
            (image - bkg) * sign,
            (x_center, y_center),
            edge_radii=edge_radii,
        )

        fig_profile, ax = plt.subplots(1, 2, figsize=(10, 5))

        # Plotting profile
        ax_profile = ax[0]

        ax_profile.axvline(x=radius, color='red', label="Radius",
                           alpha=0.5)
        ax_profile.axvline(x=bkgs[0], color='green', label="Background",
                           alpha=0.5)
        ax_profile.axvline(x=bkgs[1], color='green',
                           alpha=0.5)
        ax_profile.axvline(x=rp.gaussian_fwhm/2, linestyle='--',
                           color='crimson', alpha=0.5)
        rp.plot(ax=ax_profile, label="Radial Profile", color='k')
        rp.plot_error(ax=ax_profile)

        gwidth = rp.gaussian_fwhm / 2
        mwidth = rp.moffat_fwhm / 2
        ax_profile.plot(rp.radius,
                        rp.gaussian_profile,
                        label=f"Gaussian Fit\n gFWHM={gwidth:.3f}",
                        color='teal')
        ax_profile.plot(rp.radius,
                        rp.moffat_profile,
                        label=f"Moffat Fit\n mFWHM={mwidth:.3f}",
                        color='magenta')

        ax_profile.grid(alpha=0.3)

        # Plotting the cutout image
        ax_cutout = ax[1]
        cutout_size = int(2 * (bkgs[1] + 10))
        cutout = make_cutout(
            image,
            (x_center, y_center),
            (cutout_size, cutout_size)
        )

        cutout_frame = cutout.data
        ax_cutout.imshow(cutout_frame, origin='lower',
                         cmap='gray')

        mark_source(ax_cutout,
                    (cutout_size//2, cutout_size//2),
                    radius=radius,
                    bkgs=bkgs)

        ax_profile.legend()
        plt.tight_layout()
        plt.show()

    def onclick(event):
        # nonlocal line_coords
        toolbar = fig.canvas.toolbar

        if toolbar.mode != '':
            return

        if event.inaxes != ax:
            return

        if event.key == "control":
            add_source(event.xdata, event.ydata)

        elif event.key == "shift":
            remove_source(event.xdata, event.ydata)

        else:
            return

        fig.canvas.draw_idle()

    def onkeypress(event):
        """Handle keyboard shortcuts."""

        toolbar = fig.canvas.toolbar

        if toolbar.mode != "":
            return

        if event.key is None:
            return

        if event.key.lower() == "a":
            show_profile()

    cid_click = fig.canvas.mpl_connect("button_press_event", onclick)
    cid_key = fig.canvas.mpl_connect("key_press_event", onkeypress)
    if cids is not None:
        cids.extend([cid_click, cid_key])

    return centroids_list


def read_spectra(fname, ext=0, wlext=1):
    flux = np.atleast_2d(read_fits_data(fname, ext=ext))
    if wlext == "pix":
        wl = np.broadcast_to(np.arange(flux.shape[-1]), flux.shape)
    else:
        wl = np.atleast_2d(read_fits_data(fname, ext=int(wlext)))
        if wl.shape[0] == 1:
            wl = np.broadcast_to(wl, flux.shape)
        elif wl.shape != flux.shape:
            raise ValueError(
                f"wavelength {wl.shape} and flux {flux.shape} do not match"
            )
    return wl, flux


def specplot(fname, ext=0, wlext=1, title=None, **kwargs):
    fnames = list(fname) if isinstance(fname, (list, tuple)) else [fname]
    n_files = len(fnames)

    def pick_title(i):
        return title[i] if isinstance(title, (list, tuple)) else title

    ext_label = f"(ext {ext}, wl ext {wlext})"

    if n_files == 1:
        wl, flux = read_spectra(fnames[0], ext=ext, wlext=wlext)
        t = pick_title(0)
        plot_arrays(wl, flux, title=None if t is None else f"{t} {ext_label}",
                    **kwargs)
        return

    fig = plt.figure()

    def load(i):
        """
        Redraw the same window with the spectra of file ``i``.
        """
        wl, flux = read_spectra(fnames[i], ext=ext, wlext=wlext)
        n = len(wl)
        ncols = 1 if n <= 5 else 2
        nrows = int(np.ceil(n / ncols))
        if not fig.axes:  # first file: size the window once
            fig.set_size_inches(6 * ncols, 3 * nrows)
        fig.clf()
        axs = np.atleast_1d(fig.subplots(nrows, ncols)).ravel()
        t = (f"[{i + 1} / {n_files}] {pick_title(i) or Path(fnames[i]).name}"
             f"  {ext_label}")
        plot_arrays(wl, flux, title=t, fig_axs=(fig, axs), show=False,
                    **kwargs)
        # fig.clf() removed the help line, so draw it again and leave
        # room for it below the plots
        fig.text(0.5, 0.01, "n = next | b = back", ha="center", fontsize=9)
        fig.tight_layout(rect=[0, 0.03, 1, 1])
    load(0)
    connect_navigation(fig, n_files, load)
    plt.show()


def plot_arrays(wl_array, flux_array, title=None,
                fig_axs=None, clear=False, show=True,
                **kwargs):
    n = len(wl_array)
    ncols = 1 if n <= 5 else 2
    nrows = int(np.ceil(n / ncols))
    if fig_axs is None:
        fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3 * nrows))
        axs = np.atleast_1d(axs).ravel()  # flatten even if it's 1D
    else:
        fig, axs = fig_axs
        if clear:
            for ax in axs:
                ax.clear()

    for i, wlarr in enumerate(wl_array):
        axs[i].plot(wlarr, flux_array[i], **kwargs)
        axs[i].set_ylim(bottom=-5)
        axs[i].legend()
    # Hide any unused subplots
    for j in range(i + 1, len(axs)):
        axs[j].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    if show:
        plt.show()
    else:
        return fig, axs


def connect_navigation(fig, n_files, load):
    """
    Make 'n'/'b' on ``fig`` call ``load(i)`` to draw the next / previous
    file in the same window. The list wraps around: 'n' on the last file
    goes to the first, 'b' on the first goes to the last. Does nothing
    when there is only one file. ``load(0)`` must already have been
    called.
    """

    if n_files < 2:
        return

    nav_keys = {"n": +1, "b": -1}
    state = {"index": 0}

    def on_key(event):
        step = nav_keys.get(event.key)
        if step is None:
            return
        state["index"] = (state["index"] + step) % n_files
        load(state["index"])
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)


def xext_type(value):
    if value.lower() == "pix":
        return "pix"
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "must be an extension number or 'pix'"
        )


def plot_main():
    parser = argparse.ArgumentParser(
        description="Plotting the fits frame(s). With several files, "
        "press 'n' for the next file and 'b' to go back.")
    parser.add_argument("fnames", type=str, nargs="+", metavar="fname",
                        help="Filename(s) to display")
    parser.add_argument("--ext", type=int, help="Extension to display",
                        default=0)
    parser.add_argument("--xext",
                        type=xext_type,
                        help="Extension to be added in x axis. \
                        If 'pix', plot with pixels \
                        If None, make imshow.",
                        default=None)
    parser.add_argument("--aperture",
                        type=str,
                        help="Draw line and fit gaussian or select circular \
                        aperture (drawline, aperture)",
                        default='drawline')
    args = parser.parse_args()
    titles = ["file : " + f for f in args.fnames]
    if args.xext is not None:
        specplot(args.fnames, args.ext, args.xext, title=titles)
    else:
        imageplot(args.fnames, ext=args.ext,
                  title=titles, line_profile=args.aperture)


# ======== Manually shifting dithered frames ================= #


# Keymaps

def free_arrow_keys():
    """
    Remove left/right from matplotlib's back/forward shortcuts.
    Returns the previous settings so they can be restored with
    restore_keymaps().
    """
    names = ("keymap.back", "keymap.forward")
    old = {name: list(plt.rcParams[name]) for name in names}

    for name in names:
        plt.rcParams[name] = [
            k
            for k in old[name]
            if k not in ("left", "right")
        ]

    return old


def restore_keymaps(old):
    """
    Restore keymap settings returned by free_arrow_keys().
    """
    for name, keys in old.items():
        plt.rcParams[name] = keys


# Computation

def shift_image(img,
                dy,
                dx):
    """
    Shift a 2D image by integer (dy, dx);
    empty area is filled with NaN.
    """

    out = np.full(img.shape, np.nan, dtype=float)
    h, w = img.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out

    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        img[max(-dy, 0):h + min(-dy, 0), max(-dx,  0):w + min(-dx, 0)]

    return out


def shifted_frame(state,
                  i):
    dy, dx = state["shifts"][i]
    return shift_image(state["frames"][i], dy, dx)


def average_frames(state):
    stack = np.stack(
        [shifted_frame(
            state, i)
         for i in range(state["n"])])

    # all-NaN pixels at edges
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=0)


# Drawing
def refresh_thumb(state, i):
    state["thumb_ims"][i].set_data(shifted_frame(state, i))
    ax = state["thumb_axes"][i]
    dy, dx = state["shifts"][i]

    if i == 0:
        label = "REF"
        color = "green"
        lw = 2.5
        tcolor = "green"

    elif i == state["selected"]:
        label = f"d{i} dy={dy:+d} dx={dx:+d}"
        color = "red"
        lw = 1
        tcolor = "red"

    else:
        label = f"d{i} dy={dy:+d} dx={dx:+d}"
        color = "lightgray"
        lw = 1
        tcolor = "black"

    ax.set_title(label, fontsize=12, color=tcolor)
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def refresh_big(state):
    im, sel = state["big_im"], state["selected"]
    if state["show_diff"]:
        diff = shifted_frame(state, sel) - state["frames"][0]
        lim = max((state["vmax"] - state["vmin"]) / 2, 1e-9)
        im.set_data(diff)
        im.set_cmap("RdBu_r")
        im.set_clim(-lim, lim)
        title = f"Difference: frame d{sel} - reference"

    else:
        im.set_data(average_frames(state))
        im.set_cmap(state["cmap"])
        im.set_clim(state["vmin"], state["vmax"])
        title = f"Average of {state['n']} frames"
    dy, dx = state["shifts"][sel]
    state["big_ax"].set_title(
        f"{title}\nselected d{sel}: dy={dy:+d}, dx={dx:+d}",
        fontsize=12
        )


def refresh_all(state):
    for i in range(state["n"]):
        refresh_thumb(state, i)
    refresh_big(state)
    state["fig"].canvas.draw_idle()


def print_shifts(shifts):
    print("Frame     dy     dx")
    for i, (dy, dx) in enumerate(shifts):
        label = f"d{i}"
        tag = "    (ref)" if i == 0 else ""
        print(
            f"{label:>5} {dy:+5d} {dx:+5d}{tag}")


def print_controls():
    print("\nDither aligner: click a small frame to select it\n"
          + "shift+arrows 10 px\n"
          + "arrows = 1 px\n"
          + "d = diff view\n"
          + "r = reset\n"
          + "Enter = print shifts\n"
          + "Close the window to finish")


# Events

def on_click(event, state):
    if event.inaxes not in state["thumb_axes"]:
        return
    i = state["thumb_axes"].index(event.inaxes)
    if i == 0:
        print("Frame 0 is the reference and cannot be moved.")
        return
    state["selected"] = i
    refresh_all(state)


def on_key(event, state):
    key = event.key or ""
    step = 10 if key.startswith("shift+") else 1
    base = key.replace("shift+", "")
    # origin = "lower": row index increases upward on screen.
    moves = {
        "up": (step, 0),
        "down": (-step, 0),
        "left": (0, -step),
        "right": (0, step)
    }

    if base in moves:
        state["shifts"][state["selected"]] += moves[base]
        refresh_thumb(state, state["selected"])
        refresh_big(state)
        state["fig"].canvas.draw_idle()

    elif base == "d":
        state["show_diff"] = not state["show_diff"]
        refresh_all(state)

    elif base == "r":
        state["shifts"][state["selected"]] = 0
        refresh_all(state)

    elif base == "enter":
        print_shifts(state["shifts"])


# Set up
def build_aligner(frames,
                  initial_shifts=None,
                  cmap="gray",
                  # percentiles=(1, 99.5)
                  ):
    """
    Create the figure and return the state dict
    (does not show the window).
    """

    frames = [np.asarray(f, dtype=float) for f in frames]
    n = len(frames)

    if n < 2:
        raise ValueError("Need at least 2 frames (reference + 1).")

    if len({f.shape for f in frames}) != 1 or frames[0].ndim != 2:
        raise ValueError("All frames must be 2D arrays of the same shape.")

    shifts = (np.array(initial_shifts, dtype=int).reshape(n, 2)
              if initial_shifts is not None else np.zeros((n, 2), dtype=int))
    shifts[0] = 0  # Reference never moves

    vmin = np.nanmean(frames[0]) - 2.0 * np.nanstd(frames[0])
    vmax = np.nanmean(frames[0]) + 2.0 * np.nanstd(frames[0])

    state = {"frames": frames,
             "n": n,
             "shifts": shifts,
             "selected": 1,
             "show_diff": False,
             "cmap": cmap,
             "vmin": vmin,
             "vmax": vmax,
             "old_keymaps": free_arrow_keys()}

    try:
        create_figure(state)

    except BaseException:
        restore_keymaps(state["old_keymaps"])

        if state.get("fig") is not None:
            plt.close(state["fig"])

        raise
    return state


def create_figure(state):
    """
    Build the aligner window and store its
    parts in `state`.
    """

    frames, n, cmap = state["frames"], state["n"], state["cmap"]
    vmin, vmax = state["vmin"], state["vmax"]

    # layout: thumbnails in 1-3 columns on the left,
    # big image on the right

    n_cols = 1 if n <= 4 else 2 if n <= 12 else 3
    n_rows = int(np.ceil(n / n_cols))

    fig = plt.figure(figsize=(13, 7))
    state["fig"] = fig

    gs = fig.add_gridspec(
        n_rows, n_cols + 1,
        width_ratios=[1] * n_cols + [3.2 * n_cols],
        wspace=0.08, hspace=0.35)

    thumb_axes, thumb_ims = [], []
    for i in range(n):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
        thumb_ims.append(ax.imshow(frames[i], cmap=cmap, vmin=vmin, vmax=vmax,
                                   origin="lower"))
        ax.set_xticks([])
        ax.set_yticks([])
        thumb_axes.append(ax)

    big_ax = fig.add_subplot(gs[:, n_cols])
    big_im = big_ax.imshow(frames[0], cmap=cmap,
                           vmin=vmin, vmax=vmax,
                           origin="lower")

    fig.colorbar(big_im,
                 ax=big_ax,
                 fraction=0.046, pad=0.02)
    fig.text(0.5, 0.01,
             ("Click thumbnail = select "
              "| Arrows = 1 px "
              "| Shift+Arrows = 10 px "
              "| d = diff view "
              "| r = reset "
              "| Enter = print shifts"),
             ha="center",
             fontsize=9)

    state.update(fig=fig, thumb_axes=thumb_axes, thumb_ims=thumb_ims,
                 big_ax=big_ax, big_im=big_im)

    fig.canvas.mpl_connect("button_press_event",
                           lambda ev: on_click(ev, state))
    fig.canvas.mpl_connect("key_press_event", lambda ev: on_key(ev, state))

    refresh_all(state)
    # return state


def align_dithers(frames,
                  initial_shifts=None,
                  cmap="gray",
                  verbose=True):

    """Align dither frames by eye and return the shift of each frame.

    Parameters
    ----------
    frames         : list of 2D arrays (same shape); frames[0] is
       the reference.
    initial_shifts : optional (N, 2) starting shifts (dy, dx).
    cmap           : matplotlib colormap for the images.
    verbose        : print the controls and the final shifts to the terminal.

    Returns
    -------
    shifts : (N, 2) int array; shifts[i] = (dy, dx) that aligns frame i to the
             reference. shifts[0] is always (0, 0).

    Opens a window and waits until it is closed.
    """

    state = build_aligner(frames,
                          initial_shifts,
                          cmap)
    if verbose:
        print_controls()

    try:
        state["fig"].canvas.manager.set_window_title("Dither aligner")
        # raise_window(state["fig"])
        plt.show(block=True)  # wait until the window is closed

    finally:
        restore_keymaps(state["old_keymaps"])
        plt.close(state["fig"])
    if verbose:
        print_shifts(state["shifts"])
    return state["shifts"].copy()


if __name__ == "__main__":
    plot_main()

# End
