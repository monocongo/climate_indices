"""Tests for the matched-input Palmer study: PE rule, reader, and the claims of the stored records.

The full comparison needs NCEI's files, which the repository does not hold. It runs when
``CLIMATE_INDICES_NCEI_ARCHIVE`` names the directory that has them.
"""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_STUDY = _ROOT / "intercomparison/studies/palmer-matched-inputs"
_ARCHIVE = os.environ.get("CLIMATE_INDICES_NCEI_ARCHIVE")
_INDEXES = ("pdsi", "phdi", "pmdi", "z")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"palmer_matched_{name}", _STUDY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


matched = _load("matched")
sys.modules["matched"] = matched
programs = _load("ncei_programs")


def _soil(b: float = 1.6432, h: float = 72.7011, tla: float = -0.6899) -> np.ndarray:
    return np.array([[5.0, b, h, tla]])


# --- potential evapotranspiration -------------------------------------------


@pytest.mark.parametrize("temperature", [-10.0, 31.9, 32.0])
def test_pe_is_zero_at_or_below_freezing(temperature):
    pe = matched.potential_evapotranspiration(np.full((1, 12), temperature), _soil())
    np.testing.assert_array_equal(pe, 0.0)


def test_pe_between_freezing_and_eighty_is_thornthwaite_in_fahrenheit():
    # July of 1895 at 79.9 F, one division, worked from the formula with scalar arithmetic
    b, h, tla = 1.6432, 72.7011, -0.6899
    daylight = math.atan(math.sqrt(1 - (0.3916645 * tla) ** 2) / (0.3916645 * tla)) + 3.141593
    daylight = (daylight + 0.0157) / 1.57
    expected = math.exp(-3.863233 + b * 1.715598 - b * math.log(h) + b * math.log(79.9 - 32)) * daylight * 31
    pe = matched.potential_evapotranspiration(np.full((1, 12), 79.9), _soil(b, h, tla))
    assert pe[0, 6] == pytest.approx(expected, rel=1e-12)


def test_pe_from_eighty_up_uses_the_sine_curve_and_not_the_constants():
    temperatures = np.full((1, 12), 80.0)
    pe = matched.potential_evapotranspiration(temperatures, _soil())
    np.testing.assert_array_equal(pe, matched.potential_evapotranspiration(temperatures, _soil(b=9.9, h=1.0)))
    dum = 0.3916645 * -0.6899
    daylight = (math.atan(math.sqrt(1 - dum * dum) / dum) + 3.141593 + 0.0157) / 1.57
    assert pe[0, 6] == pytest.approx((math.sin(80 / 57.3 - 0.166) - 0.76) * daylight * 31, rel=1e-12)


def test_pe_february_follows_the_gregorian_calendar_unless_told_otherwise():
    temperatures = np.full((1, 12 * 106), 60.0)  # 1895 to 2000
    february = matched.potential_evapotranspiration(temperatures, _soil()).reshape(-1, 12)[:, 1]
    julian = matched.potential_evapotranspiration(temperatures, _soil(), julian_1900=True).reshape(-1, 12)[:, 1]
    days = {1895: 28, 1896: 29, 1900: 28, 1904: 29, 2000: 29}
    ratio = {year: february[year - 1895] / february[0] * 28 for year in days}
    assert ratio == pytest.approx(days)
    assert julian[5] / february[5] == pytest.approx(29 / 28)
    np.testing.assert_array_equal(np.delete(julian, 5), np.delete(february, 5))


def test_pe_keeps_missing_temperatures_missing():
    temperatures = np.full((1, 12), 60.0)
    temperatures[0, 11] = np.nan
    pe = matched.potential_evapotranspiration(temperatures, _soil())
    assert np.isnan(pe[0, 11])
    assert np.isfinite(pe[0, :11]).all()


# --- the reader -------------------------------------------------------------


def _nclimdiv(path: Path, rows: dict[tuple[str, int], list[float]], element: str = "01") -> Path:
    lines = [f"{d}{element}{year}" + "".join(f"{v:7.2f}" for v in values) + "   " for (d, year), values in rows.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_reader_returns_the_requested_divisions_in_order_and_trims_the_missing_end(tmp_path):
    rows = {
        (d, y): [float(d) / 100 + y - 1895 + m / 100 for m in range(12)]
        for d in ("0101", "0102", "5001")
        for y in (1895, 1896)
    }
    for d in ("0101", "0102"):
        rows[d, 1896][11] = -9.99
    path = _nclimdiv(tmp_path / "pcpndv", rows)
    values = matched.read_nclimdiv(path, element="01", missing=-9.99, divisions=["0102", "0101"])
    assert values.shape == (2, 23)
    assert values[0, 0] == pytest.approx(1.02)
    assert values[1, 13] == pytest.approx(2.02)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows.pop(("0101", 1896)), "do not run from 1895"),
        (lambda rows: rows["0101", 1896].__setitem__(3, -9.99), "missing before the end"),
        (lambda rows: rows["0101", 1897].__setitem__(11, -9.99), "end in different months"),
    ],
)
def test_reader_refuses_a_record_with_a_gap(tmp_path, change, message):
    rows = {(d, y): [1.0] * 12 for d in ("0101", "0102") for y in (1895, 1896, 1897)}
    change(rows)
    path = _nclimdiv(tmp_path / "pcpndv", rows)
    with pytest.raises(SystemExit, match=message):
        matched.read_nclimdiv(path, element="01", missing=-9.99, divisions=["0101", "0102"])


def test_reader_refuses_another_element(tmp_path):
    path = _nclimdiv(tmp_path / "pcpndv", {("0101", 1895): [1.0] * 12}, element="02")
    with pytest.raises(SystemExit, match="element 02, expected 01"):
        matched.read_nclimdiv(path, element="01", missing=-9.99, divisions=["0101"])


def test_archive_check_names_the_file_that_differs(tmp_path):
    with pytest.raises(SystemExit, match="is absent"):
        matched.check_archive(tmp_path)
    for relative, _ in matched.INPUTS.values():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("not the file\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        matched.check_archive(tmp_path)


def test_soil_reader_takes_the_division_rows_and_skips_the_other_series(tmp_path):
    path = tmp_path / "soil"
    path.write_text("101 0  6.0000  1.4278 58.7591  -.7819     \n  101  5.0000  1.7600 79.0000  -.6899     \n")
    np.testing.assert_allclose(matched.read_soil(path, divisions=["0101"], skip=1), [[5.0, 1.76, 79.0, -0.6899]])
    with pytest.raises(SystemExit, match="9999"):
        matched.read_soil(path, divisions=["9999"], skip=1)


# --- measures ---------------------------------------------------------------


def test_difference_counts_use_the_stated_limits():
    published = np.array([[0.0, 1.0, 2.0, 3.0, np.nan]])
    library = published + np.array([[0.005, 0.0052, 0.06, -1.5, 0.0]])
    summary = matched.difference(library, published)
    assert summary["months"] == 4
    assert (summary["over_0.0051"], summary["over_0.05"], summary["over_1"]) == (3, 2, 1)
    assert summary["max_abs"] == pytest.approx(1.5)


def test_same_category_counts_a_rounded_value_on_an_edge_as_the_product_does():
    # -1.996 rounds to -2.00: another class for the unrounded value, the same one after rounding
    summary = matched.same_category(np.array([[-1.996, 0.2]]), np.array([[-2.0, 0.2]]))
    assert summary == {"as_computed": 0.5, "after_rounding": 1.0}


def test_one_block_equals_one_call_per_division():
    rng = np.random.default_rng(seed=1644)
    precips = rng.gamma(shape=2.0, scale=1.5, size=(3, 12 * 100 - 1))
    pet = np.tile(np.array([0.1, 0.3, 1.0, 2.2, 3.9, 5.5, 6.4, 5.7, 3.8, 1.9, 0.7, 0.2]), 100)[:-1] * np.ones((3, 1))
    awc = np.array([5.0, 6.0, 9.0])
    block = matched.run_library(precips, pet, awc)
    for row in range(3):
        single = matched.run_library(precips[row : row + 1], pet[row : row + 1], awc[row : row + 1])
        for name in _INDEXES:
            np.testing.assert_array_equal(block[name][row], single[name][0])


# --- NCEI's programs --------------------------------------------------------


def test_control_files_name_the_period_and_every_output_the_program_reads_back():
    files = programs.control_files(last_year=2026, last_month=11)
    assert files["meta/control.status"] == "2026 11\n"
    parameters = files["input/pdinew.parameter"].splitlines()
    assert parameters[:7] == ["1931", "1990", "1895", "1895", "2026", "-99.99", "10"]
    assert parameters[7:] == ["1"] * 23
    names = files["meta/pdinew.outputfiles"].splitlines()
    assert len(names) == 24
    assert {name[:12] for name in names} == {"../metadata/"}  # the program skips twelve columns
    assert {"pdsi.index.div", "phdi.index.div", "pmdi.index.div", "z.index.div"} <= {name[12:] for name in names}


def test_element_rows_match_the_columns_that_pdi_v2_reads():
    values = np.arange(24, dtype=float).reshape(1, 24) - 1
    values[0, 23] = np.nan
    first, last = programs.element_rows(values, divisions=["4110"], element=1, missing=-9.99).splitlines()
    assert first[:7] == "TX04110"  # what the program greps for: state letters, i3.3 state, i2.2 division
    assert (first[7:9], first[9:13], len(first)) == ("01", "1895", 13 + 13 * 7)
    assert float(first[13:20]) == -1.0
    assert first[17] == "."  # the program tells two decimals from one by this column
    assert float(last[13 + 11 * 7 : 13 + 12 * 7]) == -9.99


def test_pdi_f_rows_match_the_columns_that_pdi_f_reads():
    values = np.arange(12, dtype=float).reshape(1, 12)
    assert programs.fortran_rows(values, divisions=["0101"], missing=-9.99, supplied=False) == [
        " 101 1895" + "".join(f"{v:7.2f}" for v in range(12)) + "\n"
    ]
    (row,) = programs.fortran_rows(values, divisions=["0101"], missing=-9.99, supplied=True)
    assert len(row) == 9 + 12 * 20 + 1


def test_period_edit_fails_when_a_statement_is_not_found_once():
    source = "nendyr=2000, nendmo= 9, iouteyr=2000)"
    assert programs.set_period(source, last_year=2026, last_month=11) == "nendyr=2026, nendmo=11, iouteyr=2026)"
    with pytest.raises(SystemExit, match="matches 0 times"):
        programs.set_period("nendyr=2000,", last_year=2026, last_month=11)


def test_process_comparison_counts_which_run_matches_the_product():
    product = np.array([[1.0, 2.0, 3.0]])
    found = programs.compare_processes(
        one_process=np.array([[1.0, 2.5, 3.0]]), per_division=np.array([[1.0, 2.0, 3.0]]), product=product
    )
    assert found == {
        "months": 1,
        "max_abs": 0.5,
        "one_process_matches": 0,
        "per_division_matches": 1,
        "one_process_share": 0.0,
        "per_division_share": 1.0,
    }


# --- the stored record ------------------------------------------------------


@pytest.mark.skipif(_ARCHIVE is None, reason="CLIMATE_INDICES_NCEI_ARCHIVE is not set")
@pytest.mark.validation
def test_full_comparison_reproduces_the_stored_record(tmp_path):
    stored = json.loads(matched.RECORD.read_text())
    document = matched.study_document(Path(_ARCHIVE), work=tmp_path)
    for key in ("matched", "attribution", "published_z", "x2_at_establishment", "nearer_recursion"):
        _assert_close(json.loads(json.dumps(document[key])), stored[key], key)


def _assert_close(actual, expected, path):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-9), path
    else:
        assert actual == expected, path
