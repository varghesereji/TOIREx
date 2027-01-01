"""
Tests for obscatalog.py

Run with: pytest test_obscatalog.py

Small FITS files are written to a temporary directory and only the logger
is replaced, so no data files or configuration files are needed.
"""
import logging

import numpy as np
import pytest
from astropy.io import fits

from toirex import obscatalog as oc


# Header values which the instrument functions need to read a frame.
HEADERS = {
    "TIRSPEC": {"CALMIR": "out"},
    "SpecTANSPEC": {"FNUM": 1, "GRATING": "grating1", "CALMIR": "out",
                    "ARGONL": 0, "NEONL": 0, "CONT1L": 0, "CONT2L": 0},
}
# SpecTANSPEc selects only the 2048 x 2048 frames.
SHAPES = {"TIRSPEC": (2, 2), "SpecTANSPEC": (2048, 2048)}


@pytest.mark.parametrize("dictkw", ["TIRSPEC", "SpecTANSPEC"])
def test_create_catalog_multiple_nights(dictkw, tmp_path, monkeypatch):
    """Every night in one session gets the same, correct columns."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(oc, "get_logger", logging.getLogger)

    # Use a copy of the headers, so that a failure here cannot change the
    # list which the other tests use.
    original = tuple(oc.instruments[dictkw]["catalog_headers"])
    monkeypatch.setitem(oc.instruments[dictkw], "catalog_headers",
                        list(original))

    config = {
        "inits": {"DICTKW": dictkw},
        "inputs": {"SKY": "N"},
        "outputs": {"OP_DIR": "output", "CATALOGUE_NAME": "catalog.txt",
                    "EXCLUDE_REG": "exclude"},
        }

    for night in ["night1", "night2", "night3"]:
        fname = f"{night}-000001.Z.fits"
        (tmp_path / night).mkdir()
        (tmp_path / "output" / night).mkdir(parents=True)
        fits.PrimaryHDU(
            np.zeros(SHAPES[dictkw], dtype=np.uint8),
            header=fits.Header(HEADERS[dictkw])
            ).writeto(tmp_path / night / fname)

        oc.create_catalog(night, config)

        catalog = oc.read_catalog(night, config, showcatname=False)
        assert catalog.colnames == ["FNAME", *original, "FLAG"]
        assert list(catalog["FNAME"]) == [fname]
        assert list(catalog["FLAG"]) == ["OBJECT"]

    # The shared instrument settings must not be modified.
    assert tuple(oc.instruments[dictkw]["catalog_headers"]) == original

# End
