"""Palmer-family comparisons against NOAA nClimDiv.

These tests compare climate_indices' ``pdsi()`` and ``scpdsi()`` outputs
against the operational NOAA NCEI nClimDiv reference arrays committed under
``tests/fixture/nclimdiv/`` (see that directory's ``provenance.json``), and
the two entry points hold different validation status (see VALIDATION.md's
"Palmer Validation Classification" section):

- ``pdsi()`` (PDSI, PHDI, PMDI, Z-Index) uses the same fixed, nationally
  uniform duration/K factors as the operational nClimDiv product, so this is
  qualified independent external-product validation. NCEI publishes two
  decimal places, and the committed PE comes from heat-index constants dated
  1998, which NCEI has since revised. On NCEI's current inputs ``pdsi()``
  is within 0.0051 of the product in every month of 1895-2022 (``palmer-matched-inputs.md``).
- ``scpdsi()`` self-calibrates duration and K-prime factors per division while
  nClimDiv does not, so the same comparison is characterization only --
  expected divergence, not a defect.

These tests deliberately do not compare per-division, per-month values: NOAA's
national fixed K-factors and ``scpdsi()``'s per-division self-calibration are
expected to diverge in the details even when both are implemented correctly,
so only aggregate statistics across all 344 divisions are asserted. If
``pdsi()``/``scpdsi()`` unexpectedly raises for any division,
the test fails loudly (no broad except/continue): both functions succeed for
every real division, so a swallowed exception here would hide a real regression.

The PDSI-family ceilings are the ``validation_tolerance`` of that
``provenance.json``; the scPDSI ceilings are defined here. Ceilings are derived
from the measurements in ``_PDSI_MEASURED`` and
``_SCPDSI_MEASURED`` with the fixed headroom documented in
``_HEADROOM_BOUNDS`` and enforced by
``test_ceilings_keep_documented_headroom``. The computation is fully
deterministic -- committed ``.npy`` inputs and no RNG anywhere in the Palmer
path -- so the headroom absorbs tolerated library/platform drift and
refactoring, not stochastic run-to-run noise.
"""

import json
from pathlib import Path

import numpy as np
import pytest

_FIXTURE_ROOT = Path(__file__).parent / "fixture"
_NCLIMDIV_ROOT = _FIXTURE_ROOT / "nclimdiv"

_DATA_START_YEAR = 1895
_CALIBRATION_YEAR_INITIAL = 1931
_CALIBRATION_YEAR_FINAL = 1990

_SERIES = ("pdsi", "phdi", "pmdi", "zindex")

# provenance.json documents 528,384 division-months of overlap. Assert a floor
# well below that so a regression that turns whole divisions into NaN shrinks
# the compared sample loudly instead of silently improving the statistics.
_MIN_COMPARED_MONTHS = 400_000

# Measured across all 344 divisions (calibration period 1931-1990), after both end-of-record
# flush fixes: #1665 stopped the flush rewriting resolved months, and #1666 gave each flushed
# month its own PMDI (PMDI max 5.5748 -> 1.7026; PDSI mean 0.0432 -> 0.0428, p90 0.0638 ->
# 0.0636; PMDI median 0.0191 -> 0.0190).
_PDSI_MEASURED = {
    "pdsi": {"median": 0.0127, "mean": 0.0428, "p90": 0.0636, "max": 7.6336},
    "phdi": {"median": 0.0156, "max": 3.8524},
    "pmdi": {"median": 0.0190, "max": 1.7026},
    "zindex": {"median": 0.0129, "max": 1.0176},
}
_TOLERANCE = json.loads((_NCLIMDIV_ROOT / "provenance.json").read_text(encoding="utf-8"))["validation_tolerance"]
_PDSI_CEILINGS = {
    series: {stat: _TOLERANCE[f"{series}_{stat}"] for stat in measured} for series, measured in _PDSI_MEASURED.items()
}

# Measured across all 344 divisions (#1765; the previous implementation: #755).
_SCPDSI_MEASURED = {
    "pdsi": {"median": 0.5589, "mean": 0.8946, "p90": 2.1776, "max": 10.6770},
    "phdi": {"median": 0.7139, "max": 9.7381},
    "pmdi": {"median": 0.6690, "max": 8.3077},
    "zindex": {"median": 0.1436, "max": 7.0922},
}
_SCPDSI_CEILINGS = {
    "pdsi": {"median": 1.0, "mean": 1.6, "p90": 3.8, "max": 17.0},
    "phdi": {"median": 1.3, "max": 16.0},
    "pmdi": {"median": 1.2, "max": 14.0},
    "zindex": {"median": 0.3, "max": 11.0},
}

# (minimum, maximum) permitted ceiling-to-measurement ratio, by statistic.
_HEADROOM_BOUNDS = {"max": (1.5, 1.7), "other": (1.65, 2.7)}


@pytest.fixture(scope="module")
def row_by_division() -> dict[str, int]:
    divisions = json.loads((_NCLIMDIV_ROOT / "divisions.json").read_text(encoding="utf-8"))
    return {division: row for row, division in enumerate(divisions)}


@pytest.fixture(scope="module")
def nclimdiv() -> dict[str, np.ndarray]:
    return {name: np.load(_NCLIMDIV_ROOT / f"{name}.npy") for name in _SERIES}


def _abs_diffs(actual: np.ndarray, reference_row: np.ndarray) -> np.ndarray:
    """Absolute differences at months where both series report a value."""
    reference = reference_row.astype(np.float64)
    both_present = ~np.isnan(reference) & ~np.isnan(actual)
    return np.abs(actual[both_present].astype(np.float64) - reference[both_present])


def _summarize(all_diffs: dict[str, list[np.ndarray]]) -> dict[str, dict[str, float]]:
    """Aggregate per-division absolute differences into comparable statistics."""
    summary = {}
    for name, diffs in all_diffs.items():
        stacked = np.concatenate(diffs)
        assert stacked.size >= _MIN_COMPARED_MONTHS, (
            f"{name}: only {stacked.size} division-months compared, expected at least "
            f"{_MIN_COMPARED_MONTHS} -- the reference and computed series barely overlap"
        )
        summary[name] = {
            "count": int(stacked.size),
            "median": float(np.median(stacked)),
            "mean": float(np.mean(stacked)),
            "p90": float(np.percentile(stacked, 90)),
            "max": float(np.max(stacked)),
        }
    return summary


def _summarize_diffs(
    entry_point, results, palmer_division_dirs, row_by_division, nclimdiv
) -> dict[str, dict[str, float]]:
    all_diffs: dict[str, list[np.ndarray]] = {name: [] for name in _SERIES}
    for division_dir in palmer_division_dirs:
        division = division_dir.name
        values = results[division]
        assert values[4] is not None, f"{division}: {entry_point}() returned no fitted parameters"
        row = row_by_division[division]
        for offset, name in enumerate(_SERIES):
            all_diffs[name].append(_abs_diffs(values[offset], nclimdiv[name][row]))
    return _summarize(all_diffs)


def test_division_directories_match_nclimdiv_index(palmer_division_dirs, row_by_division):
    """Every fixture division must have a reference row, and vice versa."""
    assert {path.name for path in palmer_division_dirs} == set(row_by_division)


def test_ceilings_keep_documented_headroom():
    """Ceilings must stay within the headroom the module docstring advertises.

    Without this, a ceiling can be widened to accommodate a regression while the
    stated rationale silently stops describing the assertions.
    """
    for label, ceilings, measured in (
        ("pdsi", _PDSI_CEILINGS, _PDSI_MEASURED),
        ("scpdsi", _SCPDSI_CEILINGS, _SCPDSI_MEASURED),
    ):
        for series, stats in ceilings.items():
            for stat, ceiling in stats.items():
                low, high = _HEADROOM_BOUNDS["max" if stat == "max" else "other"]
                ratio = ceiling / measured[series][stat]
                assert low <= ratio <= high, (
                    f"{label} {series} {stat}: ceiling is {ratio:.2f}x measured, want {low}-{high}x"
                )


def _assert_ceilings(summary: dict[str, dict[str, float]], ceilings: dict[str, dict[str, float]]) -> None:
    for series, stats in ceilings.items():
        for stat, ceiling in stats.items():
            assert summary[series][stat] < ceiling, f"{series} {stat}: {summary[series]}"


@pytest.mark.validation
def test_pdsi_vs_noaa_nclimdiv_qualified_external_validation(
    palmer_pdsi_results, palmer_division_dirs, row_by_division, nclimdiv
):
    """Qualified independent external-product validation for standard Palmer.

    ``pdsi()`` uses the same fixed, nationally uniform duration/K factors as
    NOAA's operational nClimDiv product, so agreement is close; its measured
    median |Delta| of 0.0127 is consistent with
    ``tests/fixture/nclimdiv/provenance.json``, which records that same median
    alongside 86.2% of months within 0.05 (a fraction this test does not
    recompute). The "qualified" qualifier covers NCEI's two-decimal published
    precision and the committed PE, which comes from NCEI's 1998 constants and
    accounts for most of the difference; see VALIDATION.md's "Palmer Validation
    Classification" section.
    """
    summary = _summarize_diffs("pdsi", palmer_pdsi_results, palmer_division_dirs, row_by_division, nclimdiv)
    _assert_ceilings(summary, _PDSI_CEILINGS)


@pytest.mark.validation
def test_scpdsi_vs_noaa_nclimdiv_characterization(
    palmer_scpdsi_results, palmer_division_dirs, row_by_division, nclimdiv
):
    """Characterization only: nClimDiv applies standard Palmer's fixed national
    K-factors while ``scpdsi()`` self-calibrates duration and K-prime factors
    per division (Wells, Goddard, and Hayes 2004), so the two diverge by design
    and its ceilings are correspondingly wider.
    """
    summary = _summarize_diffs("scpdsi", palmer_scpdsi_results, palmer_division_dirs, row_by_division, nclimdiv)
    _assert_ceilings(summary, _SCPDSI_CEILINGS)


@pytest.mark.validation
def test_scpdsi_calibration_anchor_lands_on_target(palmer_division_dirs, palmer_scpdsi_results):
    """Calibration-period 2nd/98th percentiles of scPDSI should land on -/+4.

    This is the defining property of Wells self-calibration, and the source of
    the figures published in VALIDATION.md's "scPDSI Calibration-Anchor
    Measurement" section. ``scpdsi()`` rescales the Z-index once, as the paper
    describes, and the recursion then runs again, so a residual deviation
    remains; the ceilings bound that residual.
    """
    start = (_CALIBRATION_YEAR_INITIAL - _DATA_START_YEAR) * 12
    end = (_CALIBRATION_YEAR_FINAL - _DATA_START_YEAR + 1) * 12

    low_deviations = []
    high_deviations = []
    for division_dir in palmer_division_dirs:
        division = division_dir.name
        scpdsi_values = palmer_scpdsi_results[division][0]
        window = scpdsi_values[start:end]
        low_percentile, high_percentile = np.percentile(window, [2, 98], method="hazen")
        low_deviations.append(abs(low_percentile - (-4.0)))
        high_deviations.append(abs(high_percentile - 4.0))

    low = np.asarray(low_deviations)
    high = np.asarray(high_deviations)
    assert low.size == high.size == len(palmer_division_dirs)

    # Measured: 2nd median deviation 0.0480, max 0.7669, 52% within 0.05, 92%
    # within 0.25; 98th median deviation 0.0916, max 1.6783, 33% and 81%.
    for label, deviations, median_ceiling, max_ceiling, within_005, within_025 in (
        ("2nd", low, 0.1, 1.5, 0.40, 0.85),
        ("98th", high, 0.2, 2.7, 0.25, 0.70),
    ):
        assert float(np.median(deviations)) < median_ceiling, f"{label}: median deviation {np.median(deviations)}"
        assert float(np.max(deviations)) < max_ceiling, f"{label}: max deviation {np.max(deviations)}"
        assert float(np.mean(deviations <= 0.05)) > within_005, f"{label}: within 0.05 fraction too low"
        assert float(np.mean(deviations <= 0.25)) > within_025, f"{label}: within 0.25 fraction too low"
