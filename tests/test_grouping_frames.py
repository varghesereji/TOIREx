"""
Tests for grouping_frames.py

Run with:  pytest test_grouping_frames.py

The catalogue, instrument settings, logger and editor are replaced with
simple stand-ins, so no data files or configuration files are needed.
"""
import builtins

import numpy as np
import pytest

from toirex import grouping_frames as gf
from toirex.instrument import instruments


COLUMNS = ["FNAME", "FLAG", "RA", "GRATING", "SLIT"]

INSTRUMENTS = {
    "TEST": {
        "flat_kw": ["FLAT"],
        "lamp_kw": ["ARGON", "NEON"],
        "ra": ["RA", "deg"],
        "dec": ["DEC", "deg"],
        "grouping_keys": ["RA", "GRATING", "SLIT"],
        "flat_grouping_keys": ["GRATING", "SLIT"],
        "fname_regexp": "",
        "suffix_keys": ["GRATING", "SLIT"],
        "suffix_names": {"G1": "XD"},
    }
}

# One target (RA 10) with its own flat and lamps.
SCIENCE = [("M31-1", "OBJECT", "10", "G1", "S1"),
           ("M31-2", "OBJECT", "10", "G1", "S1")]
FLAT = [("flat-1", "FLAT", "99", "G1", "S1")]
ARGON = [("argon-1", "ARGON", "10", "G1", "S1")]
NEON = [("neon-1", "NEON", "10", "G1", "S1")]

ALL_RE = ["M31", "flat", "argon", "neon"]


def make_catalogue(rows):
    """Catalogue of numpy arrays. FNUM is 1, 2, 3... in the row order."""
    catalogue = {key: np.array(values)
                 for key, values in zip(COLUMNS, zip(*rows))}
    # DEC is not a grouping key here. RA is enough to change the pointing.
    catalogue["DEC"] = np.full(len(rows), "0")
    catalogue["FNUM"] = np.arange(1, len(rows) + 1)
    return catalogue


def plain(groups):
    """Convert the grouped dictionary to plain str and list."""
    return {order: {str(flag): [str(f) for f in fnames]
                    for flag, fnames in subgroups.items()}
            for order, subgroups in groups.items()}


class FakeLogger:
    def __init__(self):
        self.warnings = []

    def info(self, message):
        pass

    def warning(self, message):
        self.warnings.append(message)


class Pipeline:
    """Runs the grouping functions on a mock catalogue."""

    def __init__(self, tmp_path, monkeypatch):
        self.monkeypatch = monkeypatch
        self.logger = FakeLogger()
        self.opened = []
        self.opdir = tmp_path / "night"
        self.opdir.mkdir()
        self.config = {
            "inits": {"DICTKW": "TEST", "TODO": "S",
                      "MODE": "MANUAL", "TIMESERIES": "N"},
            "outputs": {"OP_DIR": str(tmp_path)},
        }
        monkeypatch.setattr(gf, "instruments", INSTRUMENTS)
        monkeypatch.setattr(gf, "get_logger", lambda name: self.logger)
        monkeypatch.setattr(gf, "extract_fname_prefix",
                            lambda fname, regexp: fname.split("-")[0])
        monkeypatch.setattr(gf, "open_in_editor",
                            lambda fname, config: self.opened.append(fname))

    def _set_catalogue(self, rows):
        self.monkeypatch.setattr(gf, "read_catalog",
                                 lambda *args: make_catalogue(rows))

    def auto(self, rows, **kwargs):
        self._set_catalogue(rows)
        return plain(gf.grouping_items(self.config, "night", **kwargs))

    def regex(self, rows, answers):
        """Run grouping_with_re, typing `answers` at the prompts."""
        self._set_catalogue(rows)
        replies = iter(answers)
        self.monkeypatch.setattr(builtins, "input",
                                 lambda prompt: next(replies))
        return plain(gf.grouping_with_re(self.config, "night"))

    @property
    def text(self):
        return (self.opdir / "Grouped_txtfile.txt").read_text()


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    return Pipeline(tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# remove_repeated_values
# ---------------------------------------------------------------------------

def test_remove_repeated_values_keeps_first_and_order():
    assert gf.remove_repeated_values(["b", "a", "b", "c", "a"]) == \
        ["b", "a", "c"]


def test_remove_repeated_values_compares_array_contents():
    result = gf.remove_repeated_values(
        [np.array([1, 2]), np.array([1, 2]), np.array([2, 1])])
    assert [r.tolist() for r in result] == [[1, 2], [2, 1]]


def test_remove_repeated_values_empty():
    assert gf.remove_repeated_values([]) == []


# ---------------------------------------------------------------------------
# select_flats and ordered_keys
# ---------------------------------------------------------------------------

def test_select_flats_groups_by_setup():
    catalogue = make_catalogue(SCIENCE + [
        ("flat-1", "FLAT", "1", "G1", "S1"),
        ("flat-2", "FLAT", "2", "G2", "S1"),
        ("flat-3", "FLAT", "3", "G1", "S1")])
    result = gf.select_flats(catalogue, ["GRATING", "SLIT"], ["FLAT"])
    assert {key: val.tolist() for key, val in result.items()} == {
        "G1 S1": ["flat-1", "flat-3"], "G2 S1": ["flat-2"]}


def test_select_flats_without_flats():
    catalogue = make_catalogue(SCIENCE)
    assert gf.select_flats(catalogue, ["GRATING", "SLIT"], ["FLAT"]) == {}


def order_groups(rows):
    settings = INSTRUMENTS["TEST"]
    result = gf.ordered_keys(
        make_catalogue(rows), {}, settings["grouping_keys"],
        settings["flat_grouping_keys"], settings["flat_kw"])
    return {order: fnames.tolist() for order, fnames in result.items()}


def test_ordered_keys_appends_flat_with_same_setup_only():
    groups = order_groups(SCIENCE + FLAT
                          + [("flat-2", "FLAT", "99", "G2", "S1")])
    assert groups[0] == ["M31-1", "M31-2", "flat-1"]


def test_ordered_keys_separates_targets():
    groups = order_groups(SCIENCE + [("M33-1", "OBJECT", "20", "G1", "S1")])
    assert groups == {0: ["M31-1", "M31-2"], 1: ["M33-1"]}


# ---------------------------------------------------------------------------
# boxed_criteria and summary_table
# ---------------------------------------------------------------------------

def test_boxed_criteria():
    assert gf.boxed_criteria([("OBJECT", "StarA"), ("SLIT", "S1")]) == (
        "-----------------\n"
        "| OBJECT: StarA |\n"
        "| SLIT  : S1    |\n"
        "-----------------\n")


def test_summary_table():
    table = gf.summary_table(
        ["SLIT"], {0: ["S1"], 2: ["S2"]},
        {0: {"OBJECT": ["a", "b"], "FLAT": ["f"]}, 2: {"OBJECT": ["c"]}},
        {0: "M31", 2: "M33"})
    lines = table.splitlines()
    cells = [[cell.strip() for cell in line.strip("|").split("|")]
             for line in lines]
    assert cells[0] == ["Group", "Filename", "SLIT", "#OBJECT", "#FLAT"]
    assert set(lines[1]) == {"-"}
    assert cells[2] == ["0", "M31", "S1", "2", "1"]
    assert cells[3] == ["2", "M33", "S2", "1", "0"]
    assert len({len(line) for line in lines}) == 1


# ---------------------------------------------------------------------------
# reading_re
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entered, expected", [
    (".*M31.*", (".*M31.*", [0, 10000000])),
    ("  .*M31.* ", (".*M31.*", [0, 10000000])),
    (".*M31.* 10 25", (".*M31.*", [10, 25])),
    ("  .*M31.*   10  25 ", (".*M31.*", [10, 25])),
    ("", ("", [0, 10000000])),
])
def test_reading_re(entered, expected):
    assert gf.reading_re(entered) == expected


@pytest.mark.parametrize("entered", [
    ".*M31.* 10", ".*M31.* 10 x", ".*M31.* 10 20 30"])
def test_reading_re_rejects_wrong_input(entered):
    with pytest.raises(ValueError):
        gf.reading_re(entered)


# ---------------------------------------------------------------------------
# grouping_items (automatic grouping)
# ---------------------------------------------------------------------------

def test_auto_complete_group(pipeline):
    groups = pipeline.auto(SCIENCE + FLAT + ARGON + NEON)
    assert groups == {0: {"OBJECT": ["M31-1", "M31-2"], "FLAT": ["flat-1"],
                          "ARGON": ["argon-1"], "NEON": ["neon-1"]}}
    assert pipeline.logger.warnings == []


def test_auto_does_not_take_unmatched_cals(pipeline):
    rows = SCIENCE + [("flat-1", "FLAT", "99", "G2", "S1"),
                      ("argon-1", "ARGON", "20", "G1", "S1")]
    groups = pipeline.auto(rows)
    assert groups == {0: {"OBJECT": ["M31-1", "M31-2"]}}
    assert pipeline.logger.warnings == [
        "Group 0: no FLAT, ARGON, NEON in this group"]


def test_auto_photometry_does_not_need_lamps(pipeline):
    pipeline.config["inits"]["TODO"] = "P"
    pipeline.auto(SCIENCE + FLAT)
    assert pipeline.logger.warnings == []


@pytest.mark.parametrize("dictkw, prefix, values, expected", [
    ("SpecTANSPEC", "M31", ("grating1", "s-1.0"), "M31_XD_s-1.0"),
    ("SpecTANSPEC", "M31", ("grating2", "s-1.0"), "M31_LR_s-1.0"),
    # Already in the filename: not repeated
    ("SpecTANSPEC", "M31_lr", ("grating2", "s-1.0"), "M31_lr_s-1.0"),
    # Setup not known: no suffix
    ("SpecTANSPEC", "M31", ("None", "s-1.0"), "M31_s-1.0"),
    ("SpecTANSPEC", "M31", (-1, "s-1.0"), "M31_s-1.0"),
    ("TIRSPEC", "M31", ("H", "L2"), "M31_H_L2"),
    ("TIRSPEC", "M31", ("H", "Open"), "M31_H"),
    ("TIRSPEC", "M31", ("H", "None"), "M31_H"),
    ])
def test_add_setup_suffix(dictkw, prefix, values, expected):
    instrument = instruments[dictkw]
    criteria = list(zip(instrument["suffix_keys"], values))
    assert gf.add_setup_suffix(prefix, criteria, instrument) == expected


def test_auto_output_files(pipeline):
    pipeline.auto(SCIENCE + FLAT + ARGON + NEON)
    assert pipeline.text.startswith("| Group | Filename ")
    assert "**********Group 0 **********" in pipeline.text
    assert "OBJECT (2): \nM31-1\nM31-2\n" in pipeline.text
    # The flat has another RA, so it also forms a group without object.
    assert "No object in this group" in pipeline.text
    suggestions = pipeline.opdir / "Filename_suggestions.txt"
    assert suggestions.read_text() == "0 : M31_XD_S1\n"


@pytest.mark.parametrize("mode, timeseries, open_editor, opened", [
    ("MANUAL", "N", True, True),
    ("MANUAL", "N", False, False),
    ("AUTO", "N", True, False),
    ("AUTO", "Y", True, True),
])
def test_auto_opens_editor(pipeline, mode, timeseries, open_editor, opened):
    pipeline.config["inits"].update(MODE=mode, TIMESERIES=timeseries)
    pipeline.auto(SCIENCE, open_editor=open_editor)
    assert bool(pipeline.opened) == opened


# ---------------------------------------------------------------------------
# grouping_with_re: calibration frames from outside the group
# ---------------------------------------------------------------------------

def test_re_matching_cals_give_no_warning(pipeline):
    groups = pipeline.regex(SCIENCE + FLAT + ARGON + NEON, ALL_RE)
    assert groups[0]["ARGON"] == ["argon-1"]
    assert pipeline.logger.warnings == []


def test_re_takes_lamp_with_wrong_coordinates(pipeline, capsys):
    rows = SCIENCE + FLAT + NEON + [("argon-1", "ARGON", "20", "G1", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    assert groups[0]["ARGON"] == ["argon-1"]
    warning = ("no ARGON in this group, taking selected frames with "
               "different pointing: argon-1 (RA)")
    assert pipeline.logger.warnings == ["Group 0: " + warning]
    assert "WARNING: " + warning in pipeline.text
    assert "WARNING: Group 0: " + warning in capsys.readouterr().out


def test_re_takes_flat_with_different_setup(pipeline):
    rows = SCIENCE + ARGON + NEON + [("flat-1", "FLAT", "10", "G2", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    assert groups[0]["FLAT"] == ["flat-1"]
    assert pipeline.logger.warnings == [
        "Group 0: no FLAT in this group, taking selected frames with "
        "different INSTRUMENT SETUP: flat-1 (GRATING)"]


def test_re_prefers_lamp_with_same_setup(pipeline):
    rows = SCIENCE + FLAT + NEON + [
        ("argon-1", "ARGON", "20", "G2", "S1"),
        ("argon-2", "ARGON", "20", "G1", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    assert groups[0]["ARGON"] == ["argon-2"]


def test_re_warns_once_per_cal_type(pipeline):
    """Several frames of one lamp must give one warning, not one each."""
    rows = SCIENCE + FLAT + NEON + [
        ("argon-1", "ARGON", "20", "G1", "S1"),
        ("argon-2", "ARGON", "30", "G1", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    assert groups[0]["ARGON"] == ["argon-1", "argon-2"]
    assert pipeline.logger.warnings == [
        "Group 0: no ARGON in this group, taking selected frames with "
        "different pointing: argon-1 (RA), argon-2 (RA)"]


def test_re_warns_when_cal_was_not_selected_at_all(pipeline):
    groups = pipeline.regex(SCIENCE + FLAT + ARGON, ALL_RE)
    assert "NEON" not in groups[0]
    assert pipeline.logger.warnings == ["Group 0: no NEON in this group"]


def test_re_group_with_own_lamp_does_not_take_others(pipeline):
    rows = SCIENCE + FLAT + ARGON + NEON + [
        ("argon-2", "ARGON", "20", "G1", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    assert groups[0]["ARGON"] == ["argon-1"]


def test_re_two_science_groups_share_one_lamp(pipeline):
    rows = SCIENCE + FLAT + ARGON + NEON + [
        ("M31b-1", "OBJECT", "30", "G1", "S1")]
    groups = pipeline.regex(rows, ALL_RE)
    science = [g for g in groups.values() if "OBJECT" in g]
    assert len(science) == 2
    assert all(g["ARGON"] == ["argon-1"] for g in science)


def test_re_photometry_asks_only_science_and_flat(pipeline):
    pipeline.config["inits"]["TODO"] = "P"
    groups = pipeline.regex(SCIENCE + FLAT + ARGON, ["M31", "flat"])
    assert groups == {0: {"OBJECT": ["M31-1", "M31-2"], "FLAT": ["flat-1"]}}


def test_re_does_not_open_editor(pipeline):
    pipeline.regex(SCIENCE + FLAT + ARGON + NEON, ALL_RE)
    assert pipeline.opened == []


# ---------------------------------------------------------------------------
# grouping_with_re: frame selection with FNUM
# ---------------------------------------------------------------------------

# FNUM:  1, 2 science | 3, 4 flat | 5, 6 argon | 7 neon
NUMBERED = [("f-1", "OBJECT", "10", "G1", "S1"),
            ("f-2", "OBJECT", "10", "G1", "S1"),
            ("f-3", "FLAT", "10", "G1", "S1"),
            ("f-4", "FLAT", "10", "G1", "S1"),
            ("f-5", "ARGON", "20", "G1", "S1"),
            ("f-6", "ARGON", "20", "G1", "S1"),
            ("f-7", "NEON", "10", "G1", "S1")]


def test_re_without_fnum_uses_regex_only(pipeline):
    groups = pipeline.regex(NUMBERED, ["f-[12]", "f-[34]", "f-[56]", "f-7"])
    assert groups[0] == {"OBJECT": ["f-1", "f-2"], "FLAT": ["f-3", "f-4"],
                         "ARGON": ["f-5", "f-6"], "NEON": ["f-7"]}


def test_re_same_regex_with_different_fnum_ranges(pipeline):
    """The range limits the frames, also those taken from other groups."""
    groups = pipeline.regex(
        NUMBERED, ["f.* 2 2", "f.* 3 4", "f.* 6 6", "f.* 7 7"])
    assert groups[0] == {"OBJECT": ["f-2"], "FLAT": ["f-3", "f-4"],
                         "ARGON": ["f-6"], "NEON": ["f-7"]}


def test_re_frame_matching_two_rules_is_listed_once(pipeline):
    groups = pipeline.regex(NUMBERED, ["f.*", "f.*", "f.*", "f.*"])
    assert groups[0]["OBJECT"] == ["f-1", "f-2"]
    assert groups[0]["ARGON"] == ["f-5", "f-6"]


def test_re_empty_input_selects_nothing(pipeline):
    groups = pipeline.regex(NUMBERED, ["f-[12]", "", "", "f-7"])
    assert groups == {0: {"OBJECT": ["f-1", "f-2"], "NEON": ["f-7"]}}


def test_re_asks_again_after_wrong_input(pipeline):
    groups = pipeline.regex(
        NUMBERED, ["f.* 1", "f.* 1 x", "f.* 1 2", "f-[34]", "f-[56]", "f-7"])
    assert groups[0]["OBJECT"] == ["f-1", "f-2"]


@pytest.mark.parametrize("answers", [["x"] * 4, [""] * 4])
def test_re_matching_nothing_gives_no_groups(pipeline, answers):
    assert pipeline.regex(NUMBERED, answers) == {}


# ---------------------------------------------------------------------------
# Known problems. Remove the xfail mark once the module is fixed.
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True,
                   reason="ordered_keys splits the flat values at spaces")
def test_flat_matches_when_key_value_has_a_space():
    groups = order_groups([("M31-1", "OBJECT", "10", "G1", "S 1"),
                           ("flat-1", "FLAT", "99", "G1", "S 1")])
    assert groups[0] == ["M31-1", "flat-1"]


@pytest.mark.xfail(strict=True,
                   reason="ordered_keys ignores which key a value is from")
def test_flat_is_not_matched_by_value_of_another_key():
    groups = order_groups([("M31-1", "OBJECT", "10", "OPEN", "OPEN"),
                           ("flat-1", "FLAT", "99", "G1", "OPEN"),
                           ("flat-2", "FLAT", "99", "OPEN", "S1")])
    assert groups[0] == ["M31-1"]
