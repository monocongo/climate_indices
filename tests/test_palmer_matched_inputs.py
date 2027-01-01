"""Tests for the matched-input Palmer study: PE rule, reader, and the claims of the stored records.

The full comparison needs the scPDSI recursion that #1765 removed, and NCEI's files, which the repository does
not hold. It runs only at the v3.4.1 tag, when ``CLIMATE_INDICES_NCEI_ARCHIVE`` names the directory that has them.
"""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests import conftest

_ROOT = Path(__file__).resolve().parents[1]
_STUDY = _ROOT / "intercomparison/studies/palmer-matched-inputs"
_RESULTS = _STUDY / "results"
_ARCHIVE = os.environ.get("CLIMATE_INDICES_NCEI_ARCHIVE")
_INDEXES = ("pdsi", "phdi", "pmdi", "z")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"palmer_matched_{name}", _STUDY / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


matched = _load("matched")
sys.modules["matched"] = matched
programs = _load("ncei_programs")
calibration = _load("calibration")
posthoc = _load("posthoc")


def _soil(b: float = 1.6432, h: float = 72.7011, tla: float = -0.6899) -> np.ndarray:
    return np.array([[5.0, b, h, tla]])


# --- potential evapotranspiration -------------------------------------------


@pytest.mark.parametrize("temperature", [-10.0, 31.9, 32.0])
def test_pe_is_zero_at_or_below_freezing(temperature):
    pe = matched.potential_evapotranspiration(np.full((1, 12), temperature), _soil())
    np.testing.assert_array_equal(pe, 0.0)


# the day length's arc tangent is positive in winter, and pi is added when it is negative
@pytest.mark.parametrize(("month", "phi", "pi"), [(1, -0.3865982, 0.0), (7, 0.3916645, 3.141593)])
def test_pe_between_freezing_and_eighty_is_thornthwaite_in_fahrenheit(month, phi, pi):
    # 1895 at 79.9 F, one division, worked from the formula with scalar arithmetic
    b, h, tla = 1.6432, 72.7011, -0.6899
    daylight = math.atan(math.sqrt(1 - (phi * tla) ** 2) / (phi * tla)) + pi
    daylight = (daylight + 0.0157) / 1.57
    expected = math.exp(-3.863233 + b * 1.715598 - b * math.log(h) + b * math.log(79.9 - 32)) * daylight * 31
    pe = matched.potential_evapotranspiration(np.full((1, 12), 79.9), _soil(b, h, tla))
    assert pe[0, month - 1] == pytest.approx(expected, rel=1e-12)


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


def test_an_input_that_changes_while_it_is_read_stops_the_run(tmp_path, monkeypatch):
    for name in matched.INPUTS:
        (tmp_path / name).write_text(name)
        monkeypatch.setitem(matched.INPUTS, name, (name, matched.contract.sha256_file(tmp_path / name)))
    capacities = json.loads((_ROOT / "tests/fixture/palmer_awc.json").read_text())
    soil = np.array([[capacities[division] - 1.0] for division in matched.study.all_divisions()])
    monkeypatch.setattr(matched, "read_nclimdiv", lambda path, **_: np.zeros((344, 12)))
    monkeypatch.setattr(matched, "read_soil", lambda path, **_: soil)
    assert matched.load_archive(tmp_path)[0].shape == (344, 12)

    def read_and_change(path, **_):
        path.write_text("another file")
        return soil

    monkeypatch.setattr(matched, "read_soil", read_and_change)
    with pytest.raises(SystemExit, match="has SHA-256"):
        matched.load_archive(tmp_path)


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


def test_a_gap_of_exactly_the_limit_is_not_over_it() -> None:
    """The published pdi.f run and nClimDiv both have two decimals, and 1.05 - 1.00 is above 0.05 in binary."""
    published = np.array([[1.05, 0.05, 2.10, 1.06, 2.11]])
    reference = np.array([[1.00, 0.00, 1.10, 1.00, 1.10]])
    assert (np.abs(published - reference)[0, [0, 2]] > [0.05, 1]).tolist() == [True, False]
    summary = matched.difference(published, reference)
    assert (summary["over_0.05"], summary["over_1"]) == (3, 1)


def test_same_category_counts_a_rounded_value_on_an_edge_as_the_product_does():
    # -1.996 rounds to -2.00: another class for the unrounded value, the same one after rounding
    summary = matched.same_category(np.array([[-1.996, 0.2]]), np.array([[-2.0, 0.2]]))
    assert summary == {"as_computed": 0.5, "after_rounding": 1.0}


def test_same_category_is_the_share_of_the_median_division():
    product = np.zeros((3, 2))
    library = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])  # over all months the share is 2/3
    assert matched.same_category(library, product) == {"as_computed": 1.0, "after_rounding": 1.0}


def test_periods_count_only_their_own_months():
    # one month to 2022, two after it and before the last 24 months, and four in those
    months = matched.PAPER_MONTHS + 12 + matched.TAIL
    product = {name: np.zeros((1, months)) for name in _INDEXES}
    library = {name: values.copy() for name, values in product.items()}
    for index in (0, matched.PAPER_MONTHS, matched.PAPER_MONTHS + 1, -4, -3, -2, -1):
        library["pmdi"][0, index] = 0.00505  # over half a hundredth, within the published precision
    found = matched.by_period(library, product)
    counts = {
        period: {name: row["rounded_to_another_hundredth"] for name, row in rows.items()}
        for period, rows in found.items()
    }
    none = {"pdsi": 0, "phdi": 0, "z": 0}
    assert counts == {
        "1895-2022": none | {"pmdi": 1},
        "whole_record": none | {"pmdi": 7},
        "without_last_24_months": none | {"pmdi": 3},
    }
    assert all(row["over_0.0051"] == 0 for rows in found.values() for row in rows.values())
    assert [rows["pmdi"]["months"] for rows in found.values()] == [months - 36, months, months - 24]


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
    # the instrumented build reads 12f20.12
    (row,) = programs.fortran_rows(values + 0.123456789012, divisions=["0101"], missing=-9.99, supplied=True)
    assert row == " 101 1895" + "".join(f"{v:7d}.123456789012" for v in range(12)) + "\n"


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


def test_each_program_run_has_its_own_scratch_directory(tmp_path, monkeypatch):
    used = []

    def document(archive, *, work):
        assert work.is_dir()
        used.append(work)

    monkeypatch.setattr(matched, "HERE", tmp_path)
    monkeypatch.setattr(programs, "programs_document", document)
    monkeypatch.setattr(matched, "write_record", lambda path, content, *, allow_dirty: content())
    monkeypatch.setattr(programs.structlog, "configure", lambda **_: None)  # it would leak into other tests
    (tmp_path / "work").mkdir()
    for _ in range(2):
        programs.main(["--inputs", str(tmp_path)])
    assert used[0] != used[1]
    assert list((tmp_path / "work").iterdir()) == []


def _snapshots(monkeypatch, *states):
    """The checkout's states: at the start, in environment(), and after the documents are made."""
    remaining = iter(states)
    monkeypatch.setattr(matched._provenance, "snapshot", lambda repo: next(remaining))


def test_records_of_one_run_have_one_environment(tmp_path, monkeypatch):
    _snapshots(monkeypatch, "a", "a", "a")
    paths = [tmp_path / "one.json", tmp_path / "two.json"]
    matched.write_records({path: lambda path=path: {"name": path.stem} for path in paths}, allow_dirty=False)
    one, two = (json.loads(path.read_text()) for path in paths)
    assert (one["name"], two["name"]) == ("one", "two")
    assert one["environment"] == two["environment"]
    assert one["environment"]["git_commit"] == "a"


def test_a_checkout_that_changes_during_a_run_leaves_no_record(tmp_path, monkeypatch):
    _snapshots(monkeypatch, "a", "a", "b")
    with pytest.raises(SystemExit, match="changed during the comparison"):
        matched.write_records({tmp_path / "one.json": dict, tmp_path / "two.json": dict}, allow_dirty=False)
    assert list(tmp_path.iterdir()) == []


# --- post hoc additions (issue 2049) ----------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.49, 0), (0.5, 1), (-0.5, -1), (1.99, 2), (2.0, 3), (-2.0, -3), (4.0, 5), (-4.0, -5), (0.0, 0)],
)
def test_a_value_on_a_class_boundary_belongs_to_the_class_farther_from_zero(value, expected):
    assert posthoc.palmer_class(np.array([value])).tolist() == [expected]


def test_a_february_of_28_days_changes_no_other_month_of_the_registered_pe():
    pet = np.random.default_rng(seed=2049).uniform(0.1, 6.0, size=(2, 120))
    changed = posthoc.february_1900_of_28_days(pet)
    february_1900 = (1900 - 1895) * 12 + 1
    np.testing.assert_allclose(changed[:, february_1900], pet[:, february_1900] * 28 / 29, rtol=1e-15)
    np.testing.assert_array_equal(np.delete(changed, february_1900, axis=1), np.delete(pet, february_1900, axis=1))


def test_crossings_separate_resolved_months_from_new_ones():
    registered = np.array([[True, True, True, False, False]])
    over = np.array([[True, False, False, True, False]])
    assert posthoc.crossings(over, registered) == {"remaining": 1, "resolved": 2, "new": 1}


def test_latest_months_list_the_differences_and_the_class_changes_of_both_roundings():
    # over the limit: -1.996 against -1.50 (another class only once rounded), 1.2 against 0.3, and -3.1 against -2.5
    published = np.array([[-1.50, 0.30, 1.00], [0.00, -2.50, 0.10]])
    library = np.array([[-1.996, 1.20, 1.05], [0.004, -3.10, 0.10]])
    found = posthoc.latest_months(library, published, divisions=["0101", "0102"])
    assert [(row["division"], row["month"]) for row in found["months"]] == [
        ("0101", "1895-01"),
        ("0101", "1895-02"),
        ("0102", "1895-02"),
    ]
    assert found["months"][0]["class"] == {"as_computed": -2, "after_rounding": -3, "published": -2}
    assert found["class_changes"] == {
        "as_computed": {"library_drier": 1, "library_wetter": 1, "same": 1},
        "after_rounding": {"library_drier": 2, "library_wetter": 1, "same": 0},
    }


def test_the_run_refuses_a_library_other_than_the_tagged_one(tmp_path):
    # the checkout's own package is later than v3.4.1
    with pytest.raises(SystemExit, match="is not the source of v3.4.1"):
        posthoc.main(["--inputs", str(tmp_path), "--results", str(tmp_path)])


def test_the_run_refuses_to_write_inside_the_checkout(tmp_path):
    with pytest.raises(SystemExit, match="is inside the checkout"):
        posthoc.main(["--inputs", str(tmp_path), "--results", str(_RESULTS)])


def test_the_run_refuses_a_results_directory_that_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(posthoc, "require_tagged_library", lambda: None)
    with pytest.raises(SystemExit, match="exists; name a new directory"):
        posthoc.main(["--inputs", str(tmp_path), "--results", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_a_record_is_named_as_written_only_when_all_are(tmp_path, monkeypatch, capsys):
    def write_json(path, content):
        if path.name == "two.json":
            raise OSError("no space left")

    _snapshots(monkeypatch, "a", "a", "a")
    monkeypatch.setattr(matched.contract, "write_json", write_json)
    with pytest.raises(OSError, match="no space left"):
        matched.write_records({tmp_path / name: dict for name in ("one.json", "two.json")}, allow_dirty=False)
    assert "wrote" not in capsys.readouterr().out


def test_a_run_that_fails_leaves_no_series_without_its_record(tmp_path, monkeypatch):
    def document(archive, *, results):
        (results / "series.csv").write_text("a series\n")
        return {}

    monkeypatch.setattr(posthoc, "require_tagged_library", lambda: None)
    monkeypatch.setattr(posthoc, "posthoc_document", document)
    monkeypatch.setattr(posthoc, "extract_document", document)
    arguments = ["--inputs", str(tmp_path), "--results", str(tmp_path / "run")]
    _snapshots(monkeypatch, "a", "a", "b")
    with conftest.preserved_logging_state(), pytest.raises(SystemExit, match="nothing written"):
        posthoc.main(arguments)
    assert list(tmp_path.iterdir()) == []

    _snapshots(monkeypatch, "a", "a", "a")
    with conftest.preserved_logging_state():
        posthoc.main(arguments)
    complete = {"series.csv", posthoc.RECORD, posthoc.EXTRACT_PROVENANCE}
    assert {path.name for path in (tmp_path / "run").iterdir()} == complete

    def closed_output(*_):
        raise BrokenPipeError

    _snapshots(monkeypatch, "a", "a", "a")
    monkeypatch.setattr(matched, "print", closed_output, raising=False)
    with conftest.preserved_logging_state(), pytest.raises(BrokenPipeError):
        posthoc.main([*arguments[:-1], str(tmp_path / "unnamed")])
    assert {path.name for path in (tmp_path / "unnamed").iterdir()} == complete


# --- the stored records -----------------------------------------------------


def test_extension_counts_what_the_longer_record_confirms():
    library = {name: np.zeros((2, 4)) for name in ("pdsi", "phdi")}
    cut = {"pdsi": np.array([[0, 0, 2.0, -1.0], [0, 0, 0, 3.0]]), "phdi": np.zeros((2, 4))}
    # the added months settle the first difference as the library had it, keep the second, and move the third
    extended = {"pdsi": np.array([[0, 0, 0.0, -1.0, 9], [0, 0, 0, 1.0, 9]]), "phdi": np.zeros((2, 5))}
    found = programs.after_extension(cut=cut, library_cut=library, extended=extended, limit=0.0101)
    assert found["pdsi"] == {"months": 3, "divisions": 2, "max_abs": 3.0, "returned_to_the_library": 1, "kept": 1}
    assert found["phdi"]["months"] == 0


def test_calibration_comparison_gives_the_line_and_what_calibration_leaves():
    change = np.array([-2.0, -1.0, 0.0, 1.0])
    assert calibration.against_grid(change, 0.5 * change + 0.25) == {
        "pearson_r": 1.0,
        "slope_of_grid_on_calibration": 0.5,
        "intercept": 0.25,
        "median_abs_grid": 0.5,  # of 0.75, 0.25, 0.25 and 0.75
        "median_abs_calibration": 1.0,
        "median_abs_grid_minus_calibration": 0.5,  # of 1.25, 0.75, 0.25 and 0.25
    }


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(matched.RECORD.read_text())


@pytest.fixture(scope="module")
def programs_record() -> dict:
    return json.loads(programs.RECORD.read_text())


@pytest.fixture(scope="module")
def calibration_record() -> dict:
    return json.loads(calibration.RECORD.read_text())


@pytest.fixture(scope="module")
def posthoc_record() -> dict:
    return json.loads((_RESULTS / posthoc.RECORD).read_text())


@pytest.fixture(scope="module")
def tagged_record() -> dict:
    """The record of matched.py at the same release as the post hoc one."""
    return json.loads((_RESULTS / "matched-v3.4.1.json").read_text())


@pytest.mark.parametrize("name", ["record", "programs_record", "calibration_record", "posthoc_record"])
def test_records_come_from_a_clean_commit_and_the_named_files(name, request):
    stored = request.getfixturevalue(name)
    assert stored["environment"]["git_dirty"] is False
    assert stored["inputs"] == {
        key: {"path": relative, "sha256": digest} for key, (relative, digest) in matched.INPUTS.items()
    }


def test_program_record_names_the_pinned_sources(programs_record):
    assert programs_record["programs"] == {
        key: {"path": relative, "sha256": digest} for key, (relative, digest) in programs.PROGRAMS.items()
    }


@pytest.mark.parametrize("index", _INDEXES)
def test_library_gives_the_product_to_its_two_decimals_from_1895_to_2022(record, index):
    found = record["matched"]["1895-2022"][index]
    assert (found["months"], found["over_0.0051"]) == (528_384, 0)
    assert found["max_abs"] <= 0.0051
    # values so near a rounding boundary that they round to the next hundredth
    assert found["rounded_to_another_hundredth"] == {"pdsi": 36, "phdi": 43, "pmdi": 51, "z": 28}[index]


def test_a_value_just_past_a_rounding_boundary_counts_as_another_hundredth():
    published = np.array([[0.12, 0.12, -0.12, 0.12, np.nan]])
    library = np.array([[0.1249, 0.125002, -0.125002, 0.115, 0.5]])
    assert matched.rounded_to_another_hundredth(library=library, published=published) == 2


def test_every_later_difference_is_in_the_last_24_months(record):
    over = record["over_published_precision"]
    assert {name: over[name]["months"] for name in _INDEXES} == {"pdsi": 137, "phdi": 3, "pmdi": 0, "z": 0}
    assert all(row["in_last_24_months"] == row["months"] for row in over.values())
    assert all(row["over_0.0051"] == 0 for row in record["matched"]["without_last_24_months"].values())


def test_attribution_starts_from_the_comparison_that_the_paper_registered(record):
    first = record["attribution"]["paper"]
    assert (round(first["median_abs"], 4), round(100 * first["within_0.05"], 1)) == (0.0127, 86.2)
    over = {name: row["over_0.05"] for name, row in record["attribution"].items()}
    assert (over["paper"], over["constants"], over["constants_revisions_and_length"]) == (72_674, 904, 0)


def test_published_z_and_x2_records_support_the_statements_about_the_recursions(record):
    rules = record["published_z"]
    assert round(100 * rules["pdi"]["all_months"]["share"], 1) == 99.7
    assert round(100 * rules["wells"]["all_months"]["share"], 1) == 94.6
    assert record["x2_at_establishment"] == {"months": 181, "zero_matches": 181, "updated_matches": 10}
    assert round(100 * record["nearer_recursion"]["pdi_nearer_share"], 1) == 96.6


def test_the_pet_fixture_comes_from_the_1998_constants(record):
    """tests/fixture/palmer/provenance.json states the origin; two float-32 constants explain the last digits."""
    assert record["files_against_fixtures"]["pet_max_abs_from_1998_constants"] < 2e-5


def test_later_ncei_program_reproduces_the_product_and_the_library_up_to_the_record_end(programs_record):
    v2 = programs_record["pdi_v2"]
    assert {name: row["over"] for name, row in v2["against_product_over_0.01"].items()} == dict.fromkeys(_INDEXES, 0)
    assert {name: row["over"] for name, row in v2["against_library_over_0.01"].items()} == {
        "pdsi": 137,
        "phdi": 3,
        "pmdi": 0,
        "z": 0,
    }
    assert v2["pe_against_ours"]["over_0.0051"] == 0
    assert v2["outputs_unchanged_in_reversed_division_order"] is True


def test_an_extended_record_gives_the_library_value_in_every_month_that_ncei_overwrites(programs_record):
    found = programs_record["pdi_v2"]["record_cut_in_2022_then_extended"]
    for index, months in (("pdsi", 185), ("phdi", 20)):
        assert found[index]["months"] == found[index]["returned_to_the_library"] == months
        assert found[index]["kept"] == 0


def test_product_has_the_value_of_one_process_per_division(programs_record):
    found = programs_record["pdi_f"]["published"]["pdsi_1895-2022_where_the_processes_differ"]
    assert (found["months"], found["per_division_matches"], found["one_process_matches"]) == (10_488, 10_488, 0)


def test_the_calibration_period_alone_gives_the_mean_differences_of_the_grid(calibration_record):
    grid = calibration_record["grid"]
    assert grid["sha256"] == matched.contract.sha256_file(_ROOT / grid["path"])
    assert calibration_record["calibration_years"] == [1981, 2024]
    assert calibration_record["max_abs_with_the_product_calibration"] <= matched.PUBLISHED
    against = calibration_record["mean_difference_against_grid"]
    assert against["pearson_r"] > 0.99
    assert against["slope_of_grid_on_calibration"] == pytest.approx(1.0, abs=0.02)
    assert against["median_abs_grid_minus_calibration"] < 0.1 * against["median_abs_grid"] + 0.005
    # the largest differences are in the northern Plains: South Dakota, North Dakota, Nebraska and Minnesota
    states = {division[:2] for rows in calibration_record["largest_mean_differences"].values() for division, _ in rows}
    assert states == {"39", "32", "25", "21"}


def test_the_post_hoc_library_is_the_tag_of_the_fidelity_rerun(posthoc_record):
    fidelity = _STUDY.parent / "refimpl-46-pdi-fidelity/results/fidelity-v3.4.1.json"
    evaluated = json.loads(fidelity.read_text())["revisions"][-1]
    assert {key: posthoc.LIBRARY[key] for key in ("commit", "source_sha256")} == {
        key: evaluated[key] for key in ("commit", "source_sha256")
    }
    assert posthoc_record["library"] == posthoc.LIBRARY | {"backend": "python"}


@pytest.mark.parametrize(("row", "case"), [("1998_29", "paper"), ("2024_28", "constants")])
def test_post_hoc_rows_reproduce_the_two_rows_that_existed(posthoc_record, tagged_record, row, case):
    found, expected = posthoc_record["constants_and_calendar"]["rows"][row], tagged_record["attribution"][case]
    measures = found.keys() & expected.keys()
    assert {"over_0.05", "over_1", "max_abs", "median_division_mae"} <= measures
    assert {name: found[name] for name in measures} == {name: expected[name] for name in measures}


def test_stored_months_recount_to_every_row(posthoc_record):
    stored = posthoc_record["constants_and_calendar"]
    path = _RESULTS / stored["months_over_0.05"]["file"]
    assert matched.contract.sha256_file(path) == stored["months_over_0.05"]["sha256"]
    with np.load(path) as months:
        assert months["divisions"].tolist() == matched.study.all_divisions()
        masks = {name: months[name] for name in stored["rows"]}
    for name, row in stored["rows"].items():
        assert masks[name].shape == (344, matched.PAPER_MONTHS)
        assert row["over_0.05"] == masks[name].sum() == row["remaining"] + row["new"]
        assert posthoc.crossings(masks[name], masks["1998_29"]) == {k: row[k] for k in ("remaining", "resolved", "new")}


def test_the_calendar_moves_few_months_and_the_constants_most(posthoc_record):
    rows = posthoc_record["constants_and_calendar"]["rows"]
    counts = {name: [row[key] for key in ("over_0.05", "over_1", "resolved", "new")] for name, row in rows.items()}
    assert counts == {
        "1998_29": [72_674, 3_536, 0, 0],
        "1998_28": [72_662, 3_536, 16, 4],
        "2024_29": [904, 524, 71_820, 50],
        "2024_28": [904, 524, 71_820, 50],
        "1998_29_formula": [72_661, 3_535, 14, 1],
    }
    assert [rows[name]["over_0.0051"] for name in ("2024_29", "2024_28")] == [5_548, 5_086]
    sizes = {name: (round(row["max_abs"], 2), round(row["median_division_mae"], 4)) for name, row in rows.items()}
    old, new = (7.63, 0.0330), (6.02, 0.0030)
    assert sizes == {"1998_29": old, "1998_28": old, "2024_29": new, "2024_28": new, "1998_29_formula": old}


def test_the_rows_with_the_registered_pe_follow_from_the_fixtures(posthoc_record):
    """These two rows need none of NCEI's files, so the stored months can be computed again."""
    divisions = matched.study.all_divisions()
    capacities = json.loads((_ROOT / "tests/fixture/palmer_awc.json").read_text())
    awc = np.array([capacities[division] for division in divisions])
    published = np.round(np.load(_ROOT / "tests/fixture/nclimdiv/pdsi.npy").astype(np.float64), 2)
    precips, pet = matched.fixture("precips", divisions), matched.fixture("pet", divisions)
    stored = posthoc_record["constants_and_calendar"]
    with np.load(_RESULTS / stored["months_over_0.05"]["file"]) as months:
        masks = dict(months)
    for name, potential in (("1998_29", pet), ("1998_28", posthoc.february_1900_of_28_days(pet))):
        pdsi = matched.run_library(precips, potential, awc)["pdsi"]
        np.testing.assert_array_equal(np.abs(pdsi - published) > posthoc.LIMIT, masks[name], err_msg=name)
        measures = matched.difference(pdsi, published)
        assert measures == pytest.approx({key: stored["rows"][name][key] for key in measures}, abs=2e-6)

    changed = np.nonzero(masks["1998_29"] != masks["1998_28"])[1]
    assert set(1895 + changed // 12) == {1900, 1901}
    np.testing.assert_array_equal(masks["2024_29"], masks["2024_28"])
    # both from the formula and with 29 days, so that only the constants change
    only_constants = posthoc.crossings(masks["2024_29"], masks["1998_29_formula"])
    assert only_constants == {"remaining": 854, "resolved": 71_807, "new": 50}


@pytest.mark.parametrize(("index", "count"), [("pdsi", 137), ("phdi", 3)])
def test_latest_months_are_those_over_the_published_precision(posthoc_record, tagged_record, index, count):
    months = posthoc_record["latest_months"][index]["months"]
    over = tagged_record["over_published_precision"][index]
    assert len({(row["division"], row["month"]) for row in months}) == len(months) == over["months"] == count
    assert len({row["division"] for row in months}) == over["divisions"]
    assert all("2024-12" <= row["month"] <= "2026-11" for row in months)  # the last 24 months
    assert all(abs(row["library"] - row["published"]) > 0.05 for row in months)


@pytest.mark.parametrize("index", ["pdsi", "phdi"])
def test_latest_classes_and_their_changes_follow_from_the_listed_values(posthoc_record, index):
    stored = posthoc_record["latest_months"][index]
    library, published = (np.array([row[name] for row in stored["months"]]) for name in ("library", "published"))
    classes = {
        "as_computed": posthoc.palmer_class(library),
        "after_rounding": posthoc.palmer_class(np.round(library, 2)),
        "published": posthoc.palmer_class(published),
    }
    assert [row["class"] for row in stored["months"]] == [
        {name: int(values[i]) for name, values in classes.items()} for i in range(library.size)
    ]
    for rule in ("as_computed", "after_rounding"):
        assert stored["class_changes"][rule] == {
            "library_drier": int((classes[rule] < classes["published"]).sum()),
            "library_wetter": int((classes[rule] > classes["published"]).sum()),
            "same": int((classes[rule] == classes["published"]).sum()),
        }


def test_latest_months_support_the_statements_of_the_report(posthoc_record):
    pdsi, phdi = (posthoc_record["latest_months"][name] for name in ("pdsi", "phdi"))
    for changes in pdsi["class_changes"].values():
        assert changes == {"library_drier": 92, "library_wetter": 42, "same": 3}
    months, classes = pdsi["months"], [row["class"] for row in pdsi["months"]]
    assert (min(row["month"] for row in months), max(row["month"] for row in months)) == ("2025-06", "2026-10")
    assert sum(abs(row["library"] - row["published"]) > 1 for row in months) == 128
    assert sum(row["as_computed"] * row["published"] < 0 for row in classes) == 84
    assert all(set(row["class"].values()) == {0} for row in phdi["months"])


def test_the_extract_has_the_published_indices_of_its_division():
    provenance = json.loads((_RESULTS / posthoc.EXTRACT_PROVENANCE).read_text())
    path = _RESULTS / posthoc.EXTRACT
    assert provenance["division"] == posthoc.DIVISION == "0101"
    assert matched.contract.sha256_file(path) == provenance["sha256"]
    assert provenance["environment"]["git_dirty"] is False
    assert provenance["source"]["sha256"] == {
        name: digest for name, (_, digest) in matched.INPUTS.items() if not name.startswith("soil")
    }
    # the addresses and the licences are those of the source manifest
    manifest = _ROOT / "docs/research/reference-papers/sources/sources.yaml"
    sources = {source["id"]: source for source in yaml.safe_load(manifest.read_text())["sources"]}
    files, constants = sources["ncei-nclimdiv-20261207"], sources["ncei-soilconstdiv-2024"]
    assert {key: provenance["source"][key] for key in ("url", "doi")} == {key: files[key] for key in ("url", "doi")}
    assert files["license_class"] == "us-gov-public-domain"
    assert provenance["source"]["license"] == "US Government work, public domain"
    found = provenance["constants"]["source"]
    assert {key: found[key] for key in ("url", "sha256")} == {key: constants[key] for key in ("url", "sha256")}
    assert constants["license_class"] == "unknown"
    assert found["license"] == "NCEI states no licence for this file"
    assert provenance["source"]["retrieved"] == found["retrieved"] == "2026-12-23"

    table = np.genfromtxt(path, delimiter=",", names=True)
    assert table.dtype.names == ("year", "month", "temperature", "precipitation", *_INDEXES)
    assert table.size == provenance["months"] == 1583
    np.testing.assert_array_equal((table["year"] - 1895) * 12 + table["month"] - 1, np.arange(1583))
    # tests/fixture/nclimdiv is a separate download, of the files stamped 2026-07-07
    row = matched.study.all_divisions().index(provenance["division"])
    for name, file in matched.FIXTURE_NAMES.items():
        fixture = np.load(_ROOT / f"tests/fixture/nclimdiv/{file}.npy")[row]
        np.testing.assert_allclose(table[name][: fixture.size], fixture, rtol=0, atol=1e-5, err_msg=name)


def test_the_extract_and_its_constants_give_the_published_indices():
    constants = json.loads((_RESULTS / posthoc.EXTRACT_PROVENANCE).read_text())["constants"]
    names = ("under_layer_capacity_inches", "heat_index_exponent_b", "heat_index_h", "minus_tangent_of_latitude")
    soil = np.array([[constants[name] for name in names]])
    table = np.genfromtxt(_RESULTS / posthoc.EXTRACT, delimiter=",", names=True)
    pe = matched.potential_evapotranspiration(table["temperature"][np.newaxis], soil)
    library = matched.run_library(table["precipitation"][np.newaxis], pe, soil[:, 0] + 1.0)
    for name in _INDEXES:  # division 0101 has no difference in the last 24 months
        np.testing.assert_allclose(library[name][0], table[name], rtol=0, atol=matched.PUBLISHED, err_msg=name)


@pytest.mark.skip(reason="needs the scPDSI recursion that #1765 removed: run it at the v3.4.1 tag")
@pytest.mark.validation
def test_full_comparison_reproduces_the_stored_record(tmp_path, record):
    document = json.loads(json.dumps(matched.study_document(Path(str(_ARCHIVE)), work=tmp_path)))
    assert document.keys() == record.keys() - {"environment"}
    for key in document.keys() - {"pe"}:  # its digest depends on the math library
        _assert_close(document[key], record[key], key)


def _assert_close(actual, expected, path):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=2e-6), path  # values are stored to six decimals
    else:
        assert actual == expected, path
