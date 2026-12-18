"""
Tests for ``toirex.dithering``.

The image-registration tests use synthetic star fields with known shifts,
hot pixels, bad columns and fixed detector patterns, so the expected
answers are exact. FITS input/output is replaced by an in-memory store
(``fits_store`` fixture), and file-processing helpers from other modules
are replaced by recorders, so the tests need no data files and no
interactive input.

Masking uses the real ``ariastrotools.masking_frame``. Its mask
convention (whether True marks a bad or a good pixel) is detected once at
import, and the synthetic masks are built to match, so the tests work with
either convention. ``test_instrument_mask_masks_few_pixels`` loads each
instrument's own bad-pixel mask and checks that ``masking_frame`` blanks
only a small fraction of the detector, which catches an inverted mask.

Run with::

    pytest tests/test_dithering.py -v
"""

import io
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from toirex import dithering


# ------------------------------------------------------------------ #
# Synthetic data                                                     #
# ------------------------------------------------------------------ #

SHAPE = (200, 200)
CONFIG = {'dither': {'CROP': '0 200 0 200', 'UPSAMPLE': '100',
                     'REF_FRAME': ''},
          'inputs': {'BADPIXMASK': 'N', 'FLUXEXT': [0], 'VAREXT': [1]},
          'inits': {'DICTKW': 'TEST'}}


def _star_catalog(n=120, seed=1):
    """Star positions spread beyond the frame, so shifted frames stay full."""
    rng = np.random.default_rng(seed)
    yx = rng.uniform(-40, 240, (n, 2))
    flux = 10 ** rng.uniform(1.5, 3.0, n)
    return yx, flux


STARS, FLUXES = _star_catalog()
YY, XX = np.mgrid[:SHAPE[0], :SHAPE[1]]


def make_frame(shift=(0.0, 0.0), noise=3.0, seed=0, sigma=1.5,
               background=True):
    """Star field whose stars are moved by ``shift`` = (dy, dx) pixels."""
    rng = np.random.default_rng(seed)
    im = np.zeros(SHAPE)
    for (y, x), f in zip(STARS, FLUXES):
        im += f * np.exp(-((YY - y - shift[0]) ** 2 + (XX - x - shift[1]) ** 2)
                         / (2 * sigma ** 2))
    if background:
        im += 100.0 + 0.05 * XX
    return im + rng.normal(0, noise, SHAPE)


def detector_defects(seed=7):
    """Hot pixels, cold pixels and a bad column, fixed on the detector."""
    rng = np.random.default_rng(seed)
    hot = rng.random(SHAPE) < 0.01
    cold = rng.random(SHAPE) < 0.005
    hot_values = rng.uniform(500, 3000, SHAPE)

    def apply(im):
        im = im.copy()
        im[hot] += hot_values[hot]
        im[cold] = 0.0
        im[:, 120] += 400.0
        return im

    known = cold.copy()
    known[:, 120] = True          # a mask that misses the hot pixels
    return apply, hot, known


def fixed_glow():
    """Medium-scale fixed pattern, like thermal glow or sky-subtraction
    rings, that survives the background removal in ``_prep``."""
    r = np.hypot(YY - 90, XX - 110)
    return 300.0 * np.exp(-((r - 25) ** 2) / (2 * 4.0 ** 2))


def expected(shift):
    """``find_shift`` returns the correction, i.e. minus the star motion."""
    return -np.asarray(shift, dtype=float)


# ------------------------------------------------------------------ #
# Bad-pixel mask convention of the real masking_frame                #
# ------------------------------------------------------------------ #

REAL_MASKING = dithering.masking_frame


def _probe_mask_convention():
    """Return True if True marks a bad pixel, False if it marks a good
    pixel, or None if masking_frame behaves like neither."""
    mask = np.zeros((3, 3), bool)
    mask[1, 1] = True
    out = np.asarray(REAL_MASKING(np.ones((3, 3)), mask, method='nan'),
                     dtype=float)
    nan = np.isnan(out)
    if nan[1, 1] and nan.sum() == 1:
        return True
    if not nan[1, 1] and nan.sum() == 8:
        return False
    return None


TRUE_IS_BAD = _probe_mask_convention()
needs_masking = pytest.mark.skipif(
    TRUE_IS_BAD is None,
    reason="masking_frame convention unknown; see "
           "test_masking_frame_convention")


def as_mask(bad):
    """Turn a boolean 'bad pixel' map into masking_frame's convention."""
    bad = np.asarray(bad, bool)
    return bad if TRUE_IS_BAD else ~bad


# ------------------------------------------------------------------ #
# Fixtures                                                           #
# ------------------------------------------------------------------ #

@pytest.fixture
def fits_store(monkeypatch):
    """In-memory replacement for ``read_fits_data``: path -> array."""
    store = {}

    def fake_read(fname, *args, **kwargs):
        return np.array(store[str(fname)], dtype=float)

    monkeypatch.setattr(dithering, "read_fits_data", fake_read)
    return store


@pytest.fixture(autouse=True)
def plain_logger(monkeypatch):
    """The pipeline logger needs setup_logger_from_config; use a plain
    logger in the tests instead."""
    monkeypatch.setattr(dithering, "get_logger",
                        lambda name=None: logging.getLogger(name))


# ------------------------------------------------------------------ #
# resolve_badpixelmask                                               #
# ------------------------------------------------------------------ #

def _cfg_mask(value):
    return {'inputs': {'BADPIXMASK': value}, 'inits': {'DICTKW': 'TEST'}}


def test_resolve_badpixelmask_none():
    assert dithering.resolve_badpixelmask(_cfg_mask('N')) is None


def test_resolve_badpixelmask_instrument_loader(monkeypatch):
    mask = np.zeros((4, 4), bool)
    calls = []

    def loader():
        calls.append(1)
        return mask

    monkeypatch.setattr(dithering, "instruments",
                        {'TEST': {'badpixelmask': loader}})
    assert dithering.resolve_badpixelmask(_cfg_mask('Y')) is mask
    assert calls == [1]             # loaded exactly once


def test_resolve_badpixelmask_instrument_without_mask(monkeypatch):
    monkeypatch.setattr(dithering, "instruments",
                        {'TEST': {'badpixelmask': None}})
    assert dithering.resolve_badpixelmask(_cfg_mask('Y')) is None


def test_resolve_badpixelmask_filename():
    cfg = _cfg_mask('  /data/bpm.fits ')
    assert dithering.resolve_badpixelmask(cfg) == '/data/bpm.fits'


# ------------------------------------------------------------------ #
# Low-level helpers                                                  #
# ------------------------------------------------------------------ #

def test_nan_gauss_does_not_spread_nan():
    im = np.full((50, 50), 5.0)
    im[10, 10] = np.nan
    im[30, 5] = np.inf
    out = dithering._nan_gauss(im, 2.0)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, 5.0)


def test_nan_gauss_empty_region_is_nan():
    im = np.ones((60, 60))
    im[20:40, 20:40] = np.nan
    out = dithering._nan_gauss(im, 1.0)
    assert np.isnan(out[30, 30])         # no valid pixel nearby
    assert np.isfinite(out[5, 5])


def test_flag_spikes_flags_hot_pixel_not_star():
    rng = np.random.default_rng(0)
    im = rng.normal(0, 1, (60, 60))
    im += 1000 * np.exp(-((YY[:60, :60] - 30) ** 2
                          + (XX[:60, :60] - 30) ** 2) / (2 * 1.5 ** 2))
    im[10, 45] += 500                    # isolated hot pixel
    im[50, 12] = np.nan                  # already invalid
    flags = dithering._flag_spikes(im)
    assert flags[10, 45]
    assert not flags[30, 30]             # star peak kept
    assert not flags[50, 12]             # NaN never flagged again


def test_prep_keeps_bad_pixels_and_removes_background():
    rng = np.random.default_rng(0)
    im = 100.0 + 0.05 * XX + rng.normal(0, 1, SHAPE)   # sky only
    im[50, 60] = np.nan
    out = dithering._prep(im)
    assert np.isnan(out[50, 60])
    core = out[30:170, 30:170]             # away from the edges
    assert abs(np.nanmedian(core)) < 0.2   # level and gradient removed
    assert np.nanstd(core) < 1.0           # smoothing reduced the noise


def test_masked_integer_shift_recovers_integer_shift():
    a = dithering._prep(make_frame(seed=1))
    b = dithering._prep(make_frame((4, -6), seed=2))
    m1, m2 = np.isfinite(a), np.isfinite(b)
    shift = dithering._masked_integer_shift(
        np.where(m1, a, 0), np.where(m2, b, 0), m1, m2, 0.5)
    np.testing.assert_array_equal(shift, [-4, 6])
    assert shift.dtype == float


@pytest.mark.parametrize("returned", [
    np.array([3, -2]),                         # scikit-image <= 0.21
    (np.array([3, -2]), np.nan, np.nan),       # scikit-image >= 0.22
])
def test_masked_integer_shift_handles_both_return_forms(monkeypatch,
                                                        returned):
    fake = SimpleNamespace(phase_cross_correlation=lambda *a, **k: returned)
    monkeypatch.setattr(dithering, "registration", fake)
    z = np.zeros((5, 5))
    m = np.ones((5, 5), bool)
    shift = dithering._masked_integer_shift(z, z, m, m, 0.5)
    np.testing.assert_array_equal(shift, [3.0, -2.0])


def test_masked_ncc_identical_images():
    f = np.random.default_rng(0).normal(size=(40, 40))
    m = np.ones_like(f, bool)
    ncc, n = dithering._masked_ncc(f, m, f, m, (0.0, 0.0))
    assert ncc == pytest.approx(1.0)
    assert n == f.size


def test_masked_ncc_ignores_masked_pixels():
    f1 = np.random.default_rng(0).normal(size=(40, 40))
    f2 = f1.copy()
    m2 = np.ones_like(f1, bool)
    f2[20, 20] = 1e6                     # garbage, but masked
    m2[20, 20] = False
    ncc, n = dithering._masked_ncc(f1, np.ones_like(m2), f2, m2, (0, 0))
    assert ncc == pytest.approx(1.0)
    assert n == f1.size - 1


def test_masked_ncc_too_few_pixels_is_nan():
    f = np.ones((10, 10))
    m = np.zeros_like(f, bool)
    m[:3, :3] = True                     # 9 valid pixels < min_pixels
    ncc, n = dithering._masked_ncc(f, m, f, m, (0, 0))
    assert np.isnan(ncc)
    assert n == 9


# ------------------------------------------------------------------ #
# fixed_pattern                                                      #
# ------------------------------------------------------------------ #

def test_fixed_pattern_needs_three_frames(fits_store):
    fits_store['a'] = make_frame()
    fits_store['b'] = make_frame((5, 5))
    assert dithering.fixed_pattern(['a', 'b']) is None


def test_fixed_pattern_recovers_glow_without_stars(fits_store):
    glow = fixed_glow()
    shifts = [(0, 0), (15, -12), (-14, 10), (12, 14), (-10, -15)]
    names = []
    for i, s in enumerate(shifts):
        names.append(f"f{i}")
        fits_store[names[-1]] = make_frame(s, seed=i) + glow
    pattern = dithering.fixed_pattern(names)

    assert pattern.shape == SHAPE
    r = np.corrcoef(pattern.ravel(), glow.ravel())[0, 1]
    assert r > 0.95
    # A bright star of the first frame must not be in the pattern
    star = np.argmax(FLUXES * ((STARS[:, 0] > 10) & (STARS[:, 0] < 190)
                               & (STARS[:, 1] > 10) & (STARS[:, 1] < 190)))
    y, x = np.round(STARS[star]).astype(int)
    assert pattern[y, x] - np.median(pattern) < 0.1 * FLUXES[star]


def test_fixed_pattern_rejects_stars_when_frames_repeat_position(fits_store):
    """Several frames per dither position, as in the grouping step."""
    shifts = [(0, 0)] * 3 + [(15, -12)] * 2 + [(-14, 10)] * 2
    names = []
    for i, s in enumerate(shifts):
        names.append(f"r{i}")
        fits_store[names[-1]] = make_frame(s, seed=i)
    pattern = dithering.fixed_pattern(names)
    # No stars left: nothing much above the noise
    assert np.max(pattern - np.median(pattern)) < 50


def test_fixed_pattern_applies_flat_per_file(fits_store):
    flat = np.full(SHAPE, 2.0)
    seen = []

    def flat_for(fname):
        seen.append(fname)
        return flat

    names = [f"g{i}" for i in range(4)]
    for i, n in enumerate(names):
        fits_store[n] = make_frame((5 * i, -5 * i), seed=i) * flat
    pattern = dithering.fixed_pattern(names, flatframe=flat_for)
    assert seen == names
    assert np.isfinite(pattern).all()


def test_fixed_pattern_respects_nmax(fits_store):
    names = [f"n{i}" for i in range(20)]
    reads = []
    for i, n in enumerate(names):
        fits_store[n] = make_frame((i % 5 * 6, -(i % 4) * 7), seed=i)

    original = dithering.read_fits_data

    def counting_read(fname, *a, **k):
        reads.append(fname)
        return original(fname)

    dithering.read_fits_data = counting_read
    try:
        dithering.fixed_pattern(names, nmax=6)
    finally:
        dithering.read_fits_data = original
    assert len(reads) == 6
    assert reads[0] == names[0] and reads[-1] == names[-1]


# ------------------------------------------------------------------ #
# find_shift                                                         #
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("shift", [
    (7.3, -12.6),          # typical dither
    (0.4, -0.3),           # sub-pixel, close to zero
    (25.45, 31.8),         # large
    (-18.0, 0.0),          # exact integer, one axis
])
def test_find_shift_clean_frames(shift):
    a, b = make_frame(seed=1), make_frame(shift, seed=2)
    got, err, diffphase = dithering.find_shift(a, b, CONFIG)
    np.testing.assert_allclose(got, expected(shift), atol=0.05)
    assert 0 <= err < 0.1
    assert np.isnan(diffphase)


def test_find_shift_sign_convention():
    """ndimage.shift(frame_2, shift) must line frame_2 up with frame_1."""
    true = (6.0, -9.0)
    a = make_frame(seed=1, noise=0, background=False)
    b = make_frame(true, seed=1, noise=0, background=False)
    got, _, _ = dithering.find_shift(a, b, CONFIG)
    aligned = ndi.shift(b, got, order=1)
    core = (slice(30, 170), slice(30, 170))
    resid = np.abs(aligned[core] - a[core]).sum() / np.abs(a[core]).sum()
    assert resid < 0.05


@needs_masking
@pytest.mark.parametrize("shift", [(7.3, -12.6), (0.4, -0.3)])
def test_find_shift_with_full_mask(shift):
    apply, hot, known = detector_defects()
    a = apply(make_frame(seed=1))
    b = apply(make_frame(shift, seed=2))
    got, err, _ = dithering.find_shift(a, b, CONFIG,
                                       badpixelmask=as_mask(known | hot))
    np.testing.assert_allclose(got, expected(shift), atol=0.05)


@needs_masking
@pytest.mark.parametrize("shift", [(7.3, -12.6), (0.4, -0.3)])
def test_find_shift_auto_mask_catches_missing_hot_pixels(shift):
    """Mask misses the hot pixels; auto_mask must stop a (0, 0) answer."""
    apply, hot, known = detector_defects()
    a = apply(make_frame(seed=1))
    b = apply(make_frame(shift, seed=2))
    got, _, _ = dithering.find_shift(a, b, CONFIG,
                                     badpixelmask=as_mask(known))
    np.testing.assert_allclose(got, expected(shift), atol=0.05)


def test_find_shift_without_any_mask():
    apply, _, _ = detector_defects()
    a = apply(make_frame(seed=1))
    b = apply(make_frame((7.3, -12.6), seed=2))
    got, _, _ = dithering.find_shift(a, b, CONFIG)
    np.testing.assert_allclose(got, expected((7.3, -12.6)), atol=0.05)


def test_find_shift_flat_with_zeros():
    rng = np.random.default_rng(3)
    flat = rng.uniform(0.8, 1.2, SHAPE)
    flat[rng.random(SHAPE) < 0.002] = 0.0      # dead pixels -> inf
    a = make_frame(seed=1) * flat
    b = make_frame((3.2, 4.7), seed=2) * flat
    got, _, _ = dithering.find_shift(a, b, CONFIG, flatframe=flat)
    np.testing.assert_allclose(got, expected((3.2, 4.7)), atol=0.05)


def test_find_shift_flat_callable_gets_frame_1():
    seen = []
    flat = np.ones(SHAPE)

    def flat_for(frame):
        seen.append(frame)
        return flat

    a, b = make_frame(seed=1), make_frame((2, 3), seed=2)
    dithering.find_shift(a, b, CONFIG, flatframe=flat_for)
    assert len(seen) == 1 and seen[0] is a


def test_find_shift_with_fixed_pattern(fits_store):
    glow = fixed_glow()
    shifts = [(0, 0), (15, -12), (-14, 10), (12, 14), (-10, -15)]
    names = []
    for i, s in enumerate(shifts):
        names.append(f"k{i}")
        fits_store[names[-1]] = make_frame(s, seed=i) + glow
    pattern = dithering.fixed_pattern(names)
    for name, s in zip(names[1:], shifts[1:]):
        got, err, _ = dithering.find_shift(names[0], name, CONFIG,
                                           fixedpattern=pattern)
        np.testing.assert_allclose(got, expected(s), atol=0.05)


def test_find_shift_fixed_pattern_from_callable(fits_store):
    glow = fixed_glow()
    fits_store['a'] = make_frame(seed=1) + glow
    fits_store['b'] = make_frame((8, -5), seed=2) + glow
    got, _, _ = dithering.find_shift('a', 'b', CONFIG,
                                     fixedpattern=lambda: glow)
    np.testing.assert_allclose(got, expected((8, -5)), atol=0.05)


def test_find_shift_reads_files(fits_store):
    fits_store['ref.fits'] = make_frame(seed=1)
    fits_store['mov.fits'] = make_frame((4.5, 2.0), seed=2)
    got, _, _ = dithering.find_shift('ref.fits', 'mov.fits', CONFIG)
    np.testing.assert_allclose(got, expected((4.5, 2.0)), atol=0.05)


@needs_masking
def test_find_shift_does_not_modify_inputs():
    apply, hot, known = detector_defects()
    a = apply(make_frame(seed=1))
    b = apply(make_frame((3, 3), seed=2))
    a0, b0 = a.copy(), b.copy()
    dithering.find_shift(a, b, CONFIG, badpixelmask=as_mask(known))
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)


def test_find_shift_uses_crop():
    cfg = {'dither': {'CROP': '20 180 30 170', 'UPSAMPLE': '100'}}
    a, b = make_frame(seed=1), make_frame((5.5, -3.25), seed=2)
    got, _, _ = dithering.find_shift(a, b, cfg)
    np.testing.assert_allclose(got, expected((5.5, -3.25)), atol=0.05)


def test_find_shift_falls_back_to_integer(monkeypatch):
    """If the refinement fails, the integer shift is returned with NaNs."""
    failed = SimpleNamespace(success=False, x=np.array([0.0, 0.0]),
                             fun=0.0)
    monkeypatch.setattr(dithering, "minimize", lambda *a, **k: failed)
    a, b = make_frame(seed=1), make_frame((7.3, -12.6), seed=2)
    got, err, diffphase = dithering.find_shift(a, b, CONFIG)
    np.testing.assert_array_equal(got, [-7.0, 13.0])
    assert np.isnan(err) and np.isnan(diffphase)


def test_find_shift_poor_match_has_high_error():
    """Unrelated frames must not look like a good match."""
    a = make_frame(seed=1)
    rng = np.random.default_rng(9)
    b = 100 + rng.normal(0, 3, SHAPE)          # no stars at all
    _, err, _ = dithering.find_shift(a, b, CONFIG)
    assert np.isnan(err) or err > 0.5


# ------------------------------------------------------------------ #
# masking_frame convention (real ariastrotools function)             #
# ------------------------------------------------------------------ #

def test_masking_frame_convention():
    """masking_frame must blank exactly the pixels its mask marks bad.

    Run with ``-s`` to see which convention your installation uses.
    """
    assert TRUE_IS_BAD is not None, (
        "masking_frame blanked neither only the True pixel nor all the "
        "other pixels; check how it reads the mask")
    meaning = "BAD" if TRUE_IS_BAD else "GOOD"
    print(f"\nmasking_frame convention: True / 1 marks a {meaning} pixel")
    for dtype in (bool, int):              # boolean and 0/1 integer masks
        bad = np.zeros((4, 4), bool)
        bad[1, 2] = True
        mask = as_mask(bad).astype(dtype)
        out = np.asarray(REAL_MASKING(np.ones((4, 4)), mask, method='nan'),
                         dtype=float)
        np.testing.assert_array_equal(np.isnan(out), bad)


def _instrument_masks():
    out = []
    for name, entry in getattr(dithering, "instruments", {}).items():
        if isinstance(entry, dict) and entry.get("badpixelmask") is not None:
            out.append(name)
    return out


def _mask_shape(mask):
    """Shape of a mask given as an array or as a .npy / FITS filename."""
    if isinstance(mask, (str, Path)):
        if str(mask).endswith(".npy"):
            return np.load(mask, mmap_mode="r").shape
        return np.shape(dithering.read_fits_data(mask))
    return np.shape(mask)


@pytest.mark.parametrize("name", _instrument_masks())
def test_instrument_mask_masks_few_pixels(name):
    """An instrument mask read with the wrong convention would blank most
    of the detector; a correct one blanks well under half of it. (Masks
    may also cover unilluminated or vignetted areas, so the fraction can
    be far above the true bad-pixel fraction.)

    The mask is passed to masking_frame in exactly the form the pipeline
    passes it (resolve_badpixelmask's result, e.g. a .npy filename), so
    this also checks that masking_frame can read that form.
    """
    loader = dithering.instruments[name]["badpixelmask"]
    mask = loader() if callable(loader) else loader
    print(f"\n{name}: mask given to masking_frame as {type(mask).__name__}"
          f" {mask if isinstance(mask, (str, Path)) else ''}")
    out = np.asarray(REAL_MASKING(np.ones(_mask_shape(mask)), mask,
                                  method='nan'), dtype=float)
    fraction = np.isnan(out).mean()
    print(f"\n{name}: masking_frame blanks {fraction:.2%} of the pixels")
    assert 0 < fraction < 0.5, (
        f"{fraction:.0%} blanked: the mask looks inverted relative to "
        "masking_frame")


# ------------------------------------------------------------------ #
# get_dither_shift_auto                                              #
# ------------------------------------------------------------------ #

def _dither_set(tmp_path, fits_store, shifts, extra=None):
    dither_dict = {}
    for i, s in enumerate(shifts):
        name = f"d{i}.fits"
        (tmp_path / name).touch()               # is_file() needs a file
        im = make_frame(s, seed=i)
        if extra is not None:
            im = im + extra
        fits_store[str(tmp_path / name)] = im
        dither_dict[f"d{i}"] = name
    return dither_dict


def test_get_dither_shift_auto_first_frame_reference(tmp_path, fits_store):
    shifts = [(0, 0), (15, -12), (-14, 10), (12, 14)]
    dd = _dither_set(tmp_path, fits_store, shifts, extra=fixed_glow())
    result = dithering.get_dither_shift_auto(dd, tmp_path, CONFIG)
    assert list(result) == list(dd)
    np.testing.assert_array_equal(result['d0'], [0.0, 0.0])
    for i, s in enumerate(shifts[1:], start=1):
        np.testing.assert_allclose(result[f"d{i}"], expected(s), atol=0.05)


def test_get_dither_shift_auto_ref_frame_from_config(tmp_path, fits_store):
    shifts = [(0, 0), (15, -12), (-14, 10)]
    dd = _dither_set(tmp_path, fits_store, shifts)
    cfg = {'dither': dict(CONFIG['dither'], REF_FRAME='d1.fits')}
    result = dithering.get_dither_shift_auto(dd, tmp_path, cfg)
    # Every frame, including d0, is measured against d1
    for i, s in enumerate(shifts):
        rel = np.subtract(s, shifts[1])
        np.testing.assert_allclose(result[f"d{i}"], expected(rel),
                                   atol=0.05)


def test_get_dither_shift_auto_without_pattern(tmp_path, fits_store,
                                               monkeypatch):
    calls = []
    monkeypatch.setattr(dithering, "fixed_pattern",
                        lambda *a, **k: calls.append(1))
    dd = _dither_set(tmp_path, fits_store, [(0, 0), (5, 5), (-5, 5)])
    dithering.get_dither_shift_auto(dd, tmp_path, CONFIG,
                                    remove_fixed=False)
    assert calls == []


# ------------------------------------------------------------------ #
# Bookkeeping functions                                              #
# ------------------------------------------------------------------ #

def test_dithers_and_groups():
    out = dithering.dithers_and_groups([[1, 0], [1, 1], [2, 0]])
    assert dict(out) == {1: [0, 1], 2: [0]}


def test_get_dithers_both_modes(tmp_path):
    for name in ["Clean_frame_group1_d0.txt", "Clean_frame_group1_d1.txt",
                 "Clean_frame_group2_d0.txt",
                 "Clean_frame_group1_dFull.txt"]:
        (tmp_path / name).touch()
    # extract_number_from_fname may return the numbers as str or int
    spec = dithering.get_dithers(tmp_path, mode="S")
    spec = {str(k): sorted(str(d) for d in v) for k, v in spec.items()}
    assert spec == {'1': ['0', '1'], '2': ['0']}
    photo = dithering.get_dithers(tmp_path, mode="P")
    assert [str(g) for g in photo] == ['1']


def test_show_ditherpos_rounds_and_reads_back(tmp_path):
    txt = tmp_path / "ditherpos.txt"
    cfg = {'dither': {'SHOW_DITHERPOS': 'N'}}
    dd = {'d0': 'a.fits', 'd1': 'b.fits'}
    sd = {'d0': [0.0, 0.0], 'd1': np.array([-7.36, 12.62])}
    new_dd, new_sd = dithering.show_ditherpos(dd, sd, txt, cfg)
    assert new_dd == dd
    assert new_sd == {'d0': [0, 0], 'd1': [-7, 13]}   # rounded, not cut
    assert txt.read_text().splitlines()[1] == "d1 b.fits -7 13"


def test_show_ditherpos_user_edits(tmp_path, monkeypatch):
    """Deleted lines drop frames; edited shifts and blank lines are read."""
    def fake_editor(fname, config):
        fname.write_text("d0 a.fits 0 0\n\nd2 c.fits 4.6 -1\n\n")

    monkeypatch.setattr(dithering, "open_in_editor", fake_editor)
    cfg = {'dither': {'SHOW_DITHERPOS': 'Y'}}
    dd = {'d0': 'a.fits', 'd1': 'b.fits', 'd2': 'c.fits'}
    sd = {k: [0, 0] for k in dd}
    new_dd, new_sd = dithering.show_ditherpos(dd, sd, tmp_path / "t.txt",
                                              cfg)
    assert new_dd == {'d0': 'a.fits', 'd2': 'c.fits'}
    assert new_sd == {'d0': [0, 0], 'd2': [5, -1]}


def test_show_ditherpos_no_editor_when_disabled(tmp_path, monkeypatch):
    def fail(*a, **k):
        raise AssertionError("editor must not open")

    monkeypatch.setattr(dithering, "open_in_editor", fail)
    dithering.show_ditherpos({'d0': 'a.fits'}, {'d0': [0, 0]},
                             tmp_path / "t.txt",
                             {'dither': {'SHOW_DITHERPOS': 'N'}})


def test_read_dither_txtfile_letter_and_number(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(dithering, "read_txt_file",
                        lambda f: seen.append(f.name) or [["x"]])
    dithering.read_dither_txtfile('C', 4, tmp_path)
    dithering.read_dither_txtfile(2, 4, tmp_path)
    assert seen == ["Clean_frame_group4_d2.txt"] * 2


@pytest.mark.parametrize("lines, outputs", [
    ([["a.fits", "L1"]], ["base.fits"]),
    ([["a.fits", "L1"], ["b.fits", "L2"]], ["base0.fits", "base1.fits"]),
])
def test_copy_nopair_frames_names(tmp_path, monkeypatch, lines, outputs):
    for line in lines:
        (tmp_path / line[0]).write_text(line[0])
    monkeypatch.setattr(dithering, "read_txt_file",
                        lambda f: [list(x) for x in lines])
    log = io.StringIO()
    dithering.copy_nopair_frames('A', 1, tmp_path, "base", log)
    for out, line in zip(outputs, lines):
        assert (tmp_path / out).read_text() == line[0]
    assert log.getvalue().splitlines() == [
        f"{out} {line[1]}" for out, line in zip(outputs, lines)]


def test_pairsubtraction_names_and_paths(tmp_path, monkeypatch):
    files = {"Clean_frame_group1_d0.txt": [["a0.fits", "L1"],
                                           ["a1.fits", "L2"]],
             "Clean_frame_group1_d1.txt": [["b0.fits", "L3"]]}
    monkeypatch.setattr(dithering, "read_txt_file",
                        lambda f: [list(x) for x in files[f.name]])
    calls = []
    monkeypatch.setattr(dithering, "operate_process",
                        lambda f1, f2, out, op, **k: calls.append(
                            (f1, f2, out.name, op)))
    log = io.StringIO()
    dithering.pairsubtraction("AB", 1, tmp_path, "pre", log)
    assert calls == [
        (tmp_path / "a0.fits", tmp_path / "b0.fits", "pre_A0-B.fits", "-"),
        (tmp_path / "a1.fits", tmp_path / "b0.fits", "pre_A1-B.fits", "-"),
    ]
    assert log.getvalue().splitlines() == ["pre_A0-B.fits L1",
                                           "pre_A1-B.fits L2"]


def test_align_frames_calls(tmp_path, monkeypatch):
    shifted, blanked = [], []
    monkeypatch.setattr(dithering, "shifting_frame",
                        lambda src, dst, **k: shifted.append(
                            (src.name, dst.name, k)))
    monkeypatch.setattr(dithering, "blank_wrapped_edges",
                        lambda f, s, exts: blanked.append((f.name, s, exts)))
    dd = {'d0': 'a.fits', 'd1': 'b.fits'}
    sd = {'d0': [0, 0], 'd1': [-7, 13]}
    out = dithering.align_frames(dd, sd, tmp_path, CONFIG)
    assert [p.name for p in out] == ["Shifted_a.fits", "Shifted_b.fits"]
    assert shifted[1] == ("b.fits", "Shifted_b.fits",
                          {'shifttoapply': [-7, 13], 'fluxext': [0],
                           'varext': [1]})
    assert blanked[1] == ("Shifted_b.fits", [-7, 13], [0, 1])
