"""Palmer (1965) printed worked examples against the library, stage by stage (REFIMPL-28, #1630).

The numbers are transcribed from Tables 1-6, 9, 12, 13 and 16 of Palmer, W. C. (1965),
*Meteorological Drought*, U.S. Weather Bureau Research Paper No. 45, in
``tests/fixture/palmer_literature/``. The tolerances, the hypotheses and the printing
inconsistencies found in the paper are described in that directory's README. They were
committed before any library comparison was run; the README records the corrections made after
the first run and the inconsistencies found later. The 0.01 and 0.02 tolerances did not change.

Three kinds of test live here:

* *Audits* use the printed numbers alone. They protect the transcription and establish
  which printed cells are inconsistent with their own neighbours; no library code runs.
* *Stage tests* feed the printed inputs of one stage to the library function that owns
  that stage and compare with the printed outputs. A bound is the sum of the half-units of
  every rounded printed quantity that enters the result, weighted by its coefficient.
* A *fixture-integrity* test hashes the ten CSVs and compares the digest with
  ``provenance.json``; it guards the cells that no audit constrains.

Where the library does not reproduce the print, the test pins the measured deviation and
states its cause or that none was established; no tolerance is widened to make a month pass.
"""

import csv
import hashlib
import importlib.util
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from climate_indices.drought import _palmer_pdi, palmer
from climate_indices.drought._palmer_pdi import PdiDurationFactors
from climate_indices.drought._palmer_selfcal import DurationFactors, index_from_anomalies

pytestmark = pytest.mark.validation

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixture" / "palmer_literature"
_PROVENANCE = json.loads((FIXTURE / "provenance.json").read_text())
_TOL = _PROVENANCE["validation_tolerance"]

HALF_2DP = _TOL["printed_half_unit_2dp"]  # a value printed to 0.01
HALF_4DP = _TOL["printed_half_unit_4dp"]  # a value printed to 0.0001
AUDIT_ATOL = _TOL["audit_atol_one_print_unit"]
WATER_BALANCE_ATOL = _TOL["water_balance_atol_in"]
X_ATOL = _TOL["x_recursion_atol"]


def _rows(name: str) -> list[dict[str, str]]:
    with (FIXTURE / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _num(text: str) -> float:
    """A printed number; the trace token ``T`` is below the 0.005 print resolution, so 0."""
    return 0.0 if text == "T" else float(text)


def _col(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.array([_num(row[name]) for row in rows])


def _region(rows: list[dict[str, str]], region: str) -> list[dict[str, str]]:
    return [row for row in rows if row["region"] == region and row["month"] != "sum"]


def _ym(row: dict[str, str]) -> tuple[int, int]:
    return int(row["year"]), int(row["month"])


@pytest.fixture
def python_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the Python kernels: the Rust extension is checked against them elsewhere."""
    monkeypatch.setattr(palmer, "_native", None)


# ---------------------------------------------------------------------------
# The fixture itself
# ---------------------------------------------------------------------------


def test_fixture_checksum_matches_provenance() -> None:
    """The ten CSVs, concatenated in filename-sorted order, are what the provenance records."""
    digest = hashlib.sha256()
    for path in sorted(FIXTURE.glob("table*.csv")):
        digest.update(path.read_bytes())
    assert len(list(FIXTURE.glob("table*.csv"))) == 10
    assert digest.hexdigest() == _PROVENANCE["checksum_sha256"]


# ---------------------------------------------------------------------------
# Audits: printed numbers only
# ---------------------------------------------------------------------------


def test_table1_printed_identities() -> None:
    """Table 1 obeys its own bookkeeping: S = Ss + Su, P = ET + RO + dS, PR = AWC - S'."""
    rows = _rows("table1_water_balance_central_iowa.csv")
    previous_s = 10.0  # both layers full before January 1933
    for row in rows:
        value = {key: _num(text) for key, text in row.items()}
        tag = _ym(row)
        d_s = value["delta_ss_in"] + value["delta_su_in"]
        assert abs(value["ss_in"] + value["su_in"] - value["s_in"]) <= AUDIT_ATOL, tag
        assert abs(value["p_in"] - (value["et_in"] + value["ro_in"] + d_s)) <= AUDIT_ATOL, tag
        assert abs(value["s_in"] - previous_s - d_s) <= AUDIT_ATOL, tag
        assert abs(10.0 - previous_s - value["pr_in"]) <= AUDIT_ATOL, tag
        previous_s = value["s_in"]


_TABLE2_SUMS = {
    "western_kansas": {"et": 18.76, "pe": 29.39, "r": 3.43, "ro": 0.29, "l": 3.44, "p": 19.08},
    "central_iowa": {"et": 25.49, "pe": 27.96, "r": 5.84, "ro": 5.76, "l": 5.58, "p": 31.50},
}


@pytest.mark.parametrize("region", sorted(_TABLE2_SUMS))
def test_table2_columns_add_to_the_printed_sums(region: str) -> None:
    """Every Table 2 column whose annual sum is printed adds to it, and S' = S's + S'u."""
    rows = _region(_rows("table2_long_term_means.csv"), region)
    for name, printed in _TABLE2_SUMS[region].items():
        assert abs(_col(rows, f"{name}_in").sum() - printed) <= HALF_2DP + 1e-9, name
    surface_plus_under = _col(rows, "s_prime_s_in") + _col(rows, "s_prime_u_in")
    np.testing.assert_allclose(surface_plus_under, _col(rows, "s_prime_in"), atol=AUDIT_ATOL)


@pytest.mark.parametrize(("region", "awc"), [("western_kansas", 6.0), ("central_iowa", 10.0)])
def test_table2_means_close_the_water_balance(region: str, awc: float) -> None:
    """PR + S' = AWC in every month, and P = ET + R + RO - L up to the rounding of the five means."""
    rows = _region(_rows("table2_long_term_means.csv"), region)
    np.testing.assert_allclose(_col(rows, "pr_in") + _col(rows, "s_prime_in"), awc, rtol=0, atol=1e-9)
    supply = _col(rows, "et_in") + _col(rows, "r_in") + _col(rows, "ro_in") - _col(rows, "l_in")
    np.testing.assert_allclose(supply, _col(rows, "p_in"), rtol=0, atol=5 * HALF_2DP + 1e-9)


# The printed row has these two columns transposed; the P-hat, d, z and Z columns are consistent
# with the swapped pair (README, "Printing inconsistencies found").
_TABLE4_TRANSPOSED = {(1934, 4)}


def test_table4_printed_identities() -> None:
    """Table 4: P-hat = col6 + col7 + col8 - col9, d = P - P-hat, z = d k, Z = d K, terms = coefficient x input."""
    coefficients = {int(r["month"]): r for r in _region(_rows("table3_coefficients.csv"), "western_kansas")}
    for row in _rows("table4_moisture_departures_western_kansas.csv"):
        value = {key: float(text) for key, text in row.items()}
        tag = _ym(row)
        coef = {key: float(text) for key, text in coefficients[int(row["month"])].items() if key not in ("region",)}
        gamma_term, delta_term = value["gamma_pro_in"], value["delta_pl_in"]
        if tag in _TABLE4_TRANSPOSED:
            gamma_term, delta_term = delta_term, gamma_term
        phat = value["alpha_pe_in"] + value["beta_pr_in"] + gamma_term - delta_term
        assert abs(phat - value["p_hat_in"]) <= 2 * HALF_2DP + 1e-9, tag
        assert abs(value["p_in"] - value["p_hat_in"] - value["d_in"]) <= AUDIT_ATOL, tag
        # Z = d K and z = d k, each carrying the half-unit of d and of the weight.
        assert (
            abs(value["d_in"] * coef["k_weight"] - value["z_big_in"])
            <= (abs(value["d_in"]) + abs(coef["k_weight"]) + 1) * HALF_2DP
        ), tag
        assert (
            abs(value["d_in"] * coef["k"] - value["z_small_in"]) <= (abs(value["d_in"]) + abs(coef["k"]) + 1) * HALF_2DP
        ), tag
        for term, coefficient, base in (
            ("alpha_pe_in", "alpha", "pe_in"),
            ("beta_pr_in", "beta", "pr_in"),
            ("gamma_pro_in", "gamma", "pro_in"),
            ("delta_pl_in", "delta", "pl_in"),
        ):
            printed_term = value[term]
            if tag in _TABLE4_TRANSPOSED and term == "gamma_pro_in":
                printed_term = value["delta_pl_in"]
            elif tag in _TABLE4_TRANSPOSED and term == "delta_pl_in":
                printed_term = value["gamma_pro_in"]
            assert abs(coef[coefficient] * value[base] - printed_term) <= AUDIT_ATOL, (tag, term)


def test_table4_april_1934_columns_8_and_9_are_transposed_in_the_print() -> None:
    """Pin the printing error: the printed pair only satisfies the coefficients when swapped."""
    row = next(r for r in _rows("table4_moisture_departures_western_kansas.csv") if _ym(r) == (1934, 4))
    coef = next(r for r in _region(_rows("table3_coefficients.csv"), "western_kansas") if r["month"] == "4")
    gamma_expected = float(coef["gamma"]) * float(row["pro_in"])
    delta_expected = float(coef["delta"]) * float(row["pl_in"])
    assert abs(gamma_expected - float(row["gamma_pro_in"])) > 0.1
    assert abs(delta_expected - float(row["delta_pl_in"])) > 0.1
    assert abs(gamma_expected - float(row["delta_pl_in"])) <= AUDIT_ATOL
    assert abs(delta_expected - float(row["gamma_pro_in"])) <= AUDIT_ATOL


# Table 9 prints western Kansas K for April and May transposed relative to Table 3 column 7
# and to K = 17.67 K' / sum(D K').
_TABLE9_TRANSPOSED = {("western_kansas", 4), ("western_kansas", 5)}

# Equation 26 with Table 2's means and Table 9's D-bar reproduces the printed K' within the rounding
# of those inputs in 23 of 24 cases. Central Iowa December prints K' = 1.55; the means give 1.566
# (T = 1.00, D-bar = 0.74), 0.016 against a propagated bound of 0.013, and K = 17.67 K' / sum agrees
# with the printed K = 1.52. Cause not established; logged in the discrepancy ledger (#1626).
_TABLE9_EQ26_EXCEEDS = {("central_iowa", 12): 0.0158}


def _eq26_terms(means: dict[str, str], dbar: float) -> tuple[float, float]:
    """Equation 26's demand ratio T from the printed means, and what their rounding allows in K'."""
    mean = {key: _num(text) for key, text in means.items() if key != "region"}
    t_ratio = (mean["pe_in"] + mean["r_in"] + mean["ro_in"]) / (mean["p_in"] + mean["l_in"])
    d_t = (3 * HALF_2DP + t_ratio * 2 * HALF_2DP) / (mean["p_in"] + mean["l_in"])
    return t_ratio, 1.5 / math.log(10) * (d_t / (t_ratio + 2.8) + HALF_2DP / dbar) + HALF_2DP


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_table9_printed_identities(region: str) -> None:
    """D K', its printed sum, K = 17.67 K' / sum, and Equation 26 for K' from Table 2's means."""
    table9 = _rows("table9_k_factors.csv")
    printed_sum = float(next(r for r in table9 if r["region"] == region and r["month"] == "sum")["dbar_k_prime"])
    means = {int(r["month"]): r for r in _region(_rows("table2_long_term_means.csv"), region)}
    k3 = {int(r["month"]): float(r["k_weight"]) for r in _region(_rows("table3_coefficients.csv"), region)}
    total = 0.0
    for row in _region(table9, region):
        month = int(row["month"])
        dbar, k_prime = float(row["d_bar_in"]), float(row["k_prime"])
        product = dbar * k_prime
        total += product
        if row["dbar_k_prime"]:
            assert abs(product - float(row["dbar_k_prime"])) <= (dbar + k_prime + 1) * HALF_2DP, (region, month)
        k_weight = float(row["k_weight"])
        derived = 17.67 * k_prime / printed_sum
        if (region, month) in _TABLE9_TRANSPOSED:
            assert abs(derived - k_weight) > 0.1, (region, month)
            assert abs(derived - k3[month]) <= (derived / k_prime + derived / printed_sum + 1) * HALF_2DP
        else:
            assert abs(derived - k_weight) <= (derived / k_prime + derived / printed_sum + 1) * HALF_2DP, (
                region,
                month,
            )
            assert k_weight == k3[month], (region, month)
        # Equation 26: K' = 1.5 log10[((PE + R + RO) / (P + L) + 2.80) / D] + 0.50
        t_ratio, bound = _eq26_terms(means[month], dbar)
        deviation = abs(1.5 * math.log10((t_ratio + 2.8) / dbar) + 0.5 - k_prime)
        if (region, month) in _TABLE9_EQ26_EXCEEDS:
            assert bound < deviation == pytest.approx(_TABLE9_EQ26_EXCEEDS[(region, month)], abs=0.0005)
        else:
            assert deviation <= bound, (region, month)
    assert abs(total - printed_sum) <= HALF_2DP + 1e-9


# Printed inconsistencies in Table 12, each with the arithmetic of its own row or neighbours.
_TABLE12_INCONSISTENT = {
    (1889, 6): "x1",  # X1(May) 0.95 + dX1 0.25 = 1.20, printed 1.10
    (1890, 6): "z_over_3",  # Z = -2.92 (Table 5 d x Table 3 K agrees), so Z/3 = -0.97, printed -0.94
    (1891, 7): "z_over_3",  # Z = 4.22 (Table 5 d x Table 3 K agrees), so Z/3 = 1.41, printed 1.74
}


def _table12_audit_failures() -> dict[tuple[int, int], set[str]]:
    rows = _rows("table12_severity_western_kansas.csv")
    failures: dict[tuple[int, int], set[str]] = {}

    def value(row: dict[str, str], key: str) -> float | None:
        return float(row[key]) if row[key] != "" else None

    for index, row in enumerate(rows):
        tag = _ym(row)
        z, z_over_3 = value(row, "z"), value(row, "z_over_3")
        assert z is not None
        assert z_over_3 is not None
        if abs(z / 3 - z_over_3) > HALF_2DP + 0.0017:
            failures.setdefault(tag, set()).add("z_over_3")
        uw, ud = value(row, "uw"), value(row, "ud")
        if uw is not None and abs(z + 0.15 - uw) > AUDIT_ATOL:
            failures.setdefault(tag, set()).add("uw")
        if ud is not None and abs(z - 0.15 - ud) > AUDIT_ATOL:
            failures.setdefault(tag, set()).add("ud")
        ze = value(row, "ze")
        if index > 0 and ze is not None and value(row, "q") not in (None, 0.0):
            previous_v = value(rows[index - 1], "v") or 0.0
            if abs(ze + previous_v - (value(row, "q") or 0.0)) > AUDIT_ATOL:
                failures.setdefault(tag, set()).add("q")
        v, q, pe = value(row, "v"), value(row, "q"), value(row, "pe_pct")
        if q and v is not None and pe is not None and abs(min(100.0, 100 * v / q) - pe) > 0.6:
            failures.setdefault(tag, set()).add("pe_pct")
        if index == 0:
            continue
        previous = rows[index - 1]
        for suffix in ("1", "2", "3"):
            m103, d_x, x = value(row, f"m103_x{suffix}"), value(row, f"dx{suffix}"), value(row, f"x{suffix}")
            x_previous = value(previous, f"x{suffix}")
            if m103 is None or x_previous is None:
                continue
            if abs(-0.103 * x_previous - m103) > AUDIT_ATOL:
                failures.setdefault(tag, set()).add(f"m103_x{suffix}")
            if d_x is not None and abs(z_over_3 + m103 - d_x) > AUDIT_ATOL:
                failures.setdefault(tag, set()).add(f"dx{suffix}")
            if d_x is not None and x is not None and x != 0 and abs(x_previous + d_x - x) > AUDIT_ATOL:
                failures.setdefault(tag, set()).add(f"x{suffix}")
        if not any(row[k] != "" and float(row[k]) == float(row["x"]) for k in ("x1", "x2", "x3")):
            failures.setdefault(tag, set()).add("x_not_a_candidate")
    return failures


def test_table12_printed_recurrences_fail_only_where_the_paper_is_inconsistent() -> None:
    """Pe = 100 V/Q, Z/3, -0.103 X(i-1), dX = Z/3 - 0.103 X(i-1) and X = X(i-1) + dX hold except in three cells."""
    failures = _table12_audit_failures()
    assert failures == {tag: {cell} for tag, cell in _TABLE12_INCONSISTENT.items()}


def test_table12_printing_errors_have_the_documented_size() -> None:
    """Pin how far each inconsistent cell is from its row's own arithmetic, so a slip there is not hidden."""
    rows = {_ym(row): row for row in _rows("table12_severity_western_kansas.csv")}
    previous = rows[(1889, 5)]
    # X1(May 1889) + dX1(June) = 0.95 + 0.25 = 1.20, printed 1.10
    june = rows[(1889, 6)]
    assert float(previous["x1"]) + float(june["dx1"]) - float(june["x1"]) == pytest.approx(0.10, abs=1e-9)
    # Z(June 1890) / 3 against the printed Z/3 of -0.94
    z_june = rows[(1890, 6)]
    assert float(z_june["z"]) / 3 - float(z_june["z_over_3"]) == pytest.approx(-0.0333, abs=0.0005)
    # Z(July 1891) / 3 against the printed Z/3 of 1.74
    z_july = rows[(1891, 7)]
    assert float(z_july["z"]) / 3 - float(z_july["z_over_3"]) == pytest.approx(-0.3333, abs=0.0005)


_FULL = {
    "western_kansas": ("table5_departures_western_kansas.csv", "table13_severity_western_kansas_1887_1962.csv"),
    "central_iowa": ("table6_departures_central_iowa.csv", "table16_severity_central_iowa_1930_1962.csv"),
}
_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def _series(name: str) -> dict[tuple[int, int], Decimal]:
    """A year-by-month table as {(year, month): printed value}, without its summary rows."""
    return {
        (int(row["year"]), month): Decimal(row[column])
        for row in _rows(name)
        if row["year"].isdigit()
        for month, column in enumerate(_MONTH_NAMES, start=1)
    }


def _z_from_departures(region: str) -> dict[tuple[int, int], Decimal]:
    """Z = d K with Table 3's K, rounded to 0.01 with halves away from zero (README, rule 1)."""
    weights = [Decimal(row["k_weight"]) for row in _region(_rows("table3_coefficients.csv"), region)]
    return {
        (year, month): (d * weights[month - 1]).quantize(Decimal("0.01"), ROUND_HALF_UP)
        for (year, month), d in _series(_FULL[region][0]).items()
    }


# The cells against the printed summary rows: (month, row) -> what the cells give. Iowa's two cell misprints
# (November 1931 without a digit, August 1957 with the wrong sign) break the sums of their columns.
_DEPARTURE_SUMS_BROKEN = {
    "western_kansas": {(5, "sum_plus"): 47.63, (8, "mean_d"): -0.011, (12, "sum_minus"): 14.23},
    "central_iowa": {
        (8, "sum_plus"): 26.46,
        (8, "sum_minus"): 27.23,
        (8, "mean_d"): -0.029,
        (11, "sum_plus"): 13.89,
        (11, "mean_d"): -0.149,
        (11, "mean_abs_d"): 1.178,
    },
}


@pytest.mark.parametrize(("region", "first"), [("western_kansas", 1887), ("central_iowa", 1931)])
def test_departures_add_to_the_printed_sums_except_in_the_documented_cells(region: str, first: int) -> None:
    """Tables 5 and 6: positive and negative sums, mean and mean absolute d over the calibration years to 1957."""
    name = _FULL[region][0]
    printed = {row["year"]: row for row in _rows(name) if not row["year"].isdigit()}
    cells = _series(name)
    broken: dict[tuple[int, str], float] = {}
    for month, column in enumerate(_MONTH_NAMES, start=1):
        values = [cells[year, month] for year in range(first, 1958)]
        plus, minus = sum(v for v in values if v > 0), -sum(v for v in values if v < 0)
        half = Decimal("0.005")
        for row, found, tolerance in (
            ("sum_plus", plus, 0),
            ("sum_minus", minus, 0),
            ("mean_d", (plus - minus) / len(values), half),
            ("mean_abs_d", (plus + minus) / len(values), half),
        ):
            if abs(found - Decimal(printed[row][column])) > tolerance:
                broken[month, row] = round(float(found), 3)
    assert broken == _DEPARTURE_SUMS_BROKEN[region]


def test_corrected_iowa_departures_restore_the_printed_sums() -> None:
    """November 1931 as 4.85 and August 1957 as +0.39 give back every printed sum of their columns."""
    name = _FULL["central_iowa"][0]
    cells = _series(name) | _IOWA_CORRECTED
    printed = {row["year"]: row for row in _rows(name) if not row["year"].isdigit()}
    for month, column in ((8, "aug"), (11, "nov")):
        values = [cells[year, month] for year in range(1931, 1958)]
        assert sum(v for v in values if v > 0) == Decimal(printed["sum_plus"][column])
        assert -sum(v for v in values if v < 0) == Decimal(printed["sum_minus"][column])


_IOWA_CORRECTED = {(1931, 11): Decimal("4.85"), (1957, 8): Decimal("0.39")}


def test_full_tables_agree_with_the_worked_examples_that_overlap_them() -> None:
    """Table 5's d is Table 4's, Table 13's X is Table 12's, and d K rounds to their printed Z in 75 of 76 months."""
    departures, severity = (_series(name) for name in _FULL["western_kansas"])
    z = _z_from_departures("western_kansas")
    table4 = {_ym(row): row for row in _rows("table4_moisture_departures_western_kansas.csv")}
    table12 = {_ym(row): row for row in _rows("table12_severity_western_kansas.csv")}
    assert (len(table4), len(table12)) == (36, 40)
    assert [tag for tag, row in table4.items() if departures[tag] != Decimal(row["d_in"])] == []
    assert [tag for tag, row in table12.items() if severity[tag] != Decimal(row["x"])] == []
    assert [tag for tag, row in table4.items() if z[tag] != Decimal(row["z_big_in"])] == []
    assert [tag for tag, row in table12.items() if z[tag] != Decimal(row["z"])] == [(1889, 4)]


# Months whose printed X does not follow from the month before: (year, month) -> printed X minus the nearer value
# that one month can give. Each X was compared with the page image on 2026-12-29 and matches the print (README).
_STEPS_BROKEN = {
    "western_kansas": {
        (1887, 4): -0.95,
        (1889, 6): -0.10,
        (1890, 6): 0.04,
        (1891, 7): 0.34,
        (1893, 11): 0.04,
        (1895, 2): 0.08,
        (1899, 7): -0.04,
        (1909, 10): 0.26,
        (1909, 11): 0.06,
        (1911, 4): 0.20,
        (1912, 1): -0.03,
        (1928, 12): -0.03,
        (1930, 6): -0.07,
        (1948, 11): 0.58,
        (1952, 8): 0.40,
    },
    "central_iowa": {
        (1930, 9): 0.04,
        (1931, 1): 0.19,
        (1931, 2): 0.24,
        (1931, 3): 0.19,
        (1931, 4): 0.19,
        (1931, 5): 0.17,
        (1931, 6): 0.07,
        (1931, 7): 0.23,
        (1931, 8): 0.13,
        (1931, 9): 0.12,
        (1931, 10): 0.10,
        (1931, 11): 1.64,
        (1934, 5): 0.33,
        (1935, 4): -0.30,
        (1937, 8): -0.14,
        (1942, 1): -0.03,
        (1942, 6): -0.10,
        (1943, 7): -0.10,
        (1943, 8): -0.03,
        (1946, 1): 0.03,
        (1946, 4): -0.03,
        (1946, 9): 0.02,
        (1957, 8): 0.24,
        (1958, 8): -0.18,
        (1960, 12): -0.10,
    },
}


def _steps(region: str) -> tuple[list[tuple[int, int]], list[float], list[float]]:
    """The months of a region with the printed X and Z/3 of each."""
    severity = _series(_FULL[region][1])
    z = _z_from_departures(region)
    tags = sorted(severity)
    return tags, [float(severity[tag]) for tag in tags], [float(z[tag]) / 3 for tag in tags]


def _step_error(before: float, x: float, gain: float) -> float:
    """X minus the nearer of the two values one month can give: the spell goes on, or X starts again from zero."""
    return min(x - (0.897 * before + gain), x - gain, key=abs)


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_printed_x_follows_from_the_month_before_except_in_the_documented_months(region: str) -> None:
    """Tables 13 and 16 have no printed sums, so each X is tested against the X before it and the d of its month."""
    tags, x, gain = _steps(region)
    errors = {tags[i]: _step_error(before=x[i - 1], x=x[i], gain=gain[i]) for i in range(1, len(tags))}
    assert len(errors) == {"western_kansas": 911, "central_iowa": 395}[region]
    broken = {tag: round(error, 2) for tag, error in errors.items() if abs(error) > X_ATOL + 1e-9}
    assert broken == _STEPS_BROKEN[region]


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_month_to_month_check_sees_small_slips_in_a_cell(region: str) -> None:
    """A slip of 0.03 in one X, or of 0.10 in one d, breaks its own step or the next in over 99% of the cells."""
    tags, x, gain = _steps(region)
    weights = [float(row["k_weight"]) for row in _region(_rows("table3_coefficients.csv"), region)]
    months = [i for i in range(1, len(x) - 1) if not {tags[i], tags[i + 1]} & _STEPS_BROKEN[region].keys()]
    seen_x = seen_d = 0
    for i in months:
        for sign in (1, -1):
            slipped = x[i] + sign * 0.03
            own = _step_error(before=x[i - 1], x=slipped, gain=gain[i])
            following = _step_error(before=slipped, x=x[i + 1], gain=gain[i + 1])
            seen_x += max(abs(own), abs(following)) > X_ATOL + 1e-9
            slipped_gain = gain[i] + sign * 0.10 * weights[tags[i][1] - 1] / 3
            seen_d += abs(_step_error(before=x[i - 1], x=x[i], gain=slipped_gain)) > X_ATOL + 1e-9
    assert min(seen_x, seen_d) / (2 * len(months)) > 0.99


def test_october_1909_and_april_1935_are_no_slips_of_the_transcription() -> None:
    """The print reads 0.33 where 0.07 fits both neighbours; April 1935 is a dry candidate begun in March."""
    tags, x, gain = _steps("western_kansas")
    i = tags.index((1909, 10))
    expected = 0.897 * x[i - 1] + gain[i]
    assert (x[i], round(expected, 2)) == (0.33, 0.07)
    assert abs(0.897 * expected + gain[i + 1] - x[i + 1]) <= X_ATOL
    tags, x, gain = _steps("central_iowa")
    i = tags.index((1935, 4))
    assert abs(0.897 * gain[i - 1] + gain[i] - x[i]) <= X_ATOL


# ---------------------------------------------------------------------------
# Stage tests
# ---------------------------------------------------------------------------

_WATER_BALANCE_COLUMNS = (
    ("ss", "ss_in"),
    ("su", "su_in"),
    ("r", "r_in"),
    ("ro", "ro_in"),
    ("l", "l_in"),
    ("et", "et_in"),
    ("pl", "pl_in"),
)

# One month of the water balance from the printed start state: months where the library differs
# from the print by more than one print unit even from the printed state, with the measured
# deviation. Print rounding of P, PE, Ss and Su fully explains none of them: the printed inputs of
# 1933-08 allow a loss of 1.1168 to 1.1304 against the printed 1.11, 1934-05 is 0.0201 against a
# print-rounding bound of 0.016, and 1934-07 is 0.0124 against 0.0115. In each, the printed loss is
# smaller than (PE - P) S'u / AWC with the printed values. Logged in the discrepancy ledger (#1626).
_WATER_BALANCE_EXCEEDS = {(1933, 8): 0.012, (1934, 5): 0.0201, (1934, 7): 0.0124}

# A difference in one month's Su moves Su, L and ET by the same amount, so only those columns may
# exceed one print unit; an error of the same size in RO, R, PL or Ss has no exemption.
_WATER_BALANCE_EXCEEDING_COLUMNS = frozenset({"su", "l", "et"})


def _one_month(p: float, pe: float, ss: float, su: float) -> np.ndarray:
    et, loss, recharge, runoff, new_ss, new_su = palmer._calc_recharge(p, pe, ss, su, 10.0)
    potential_loss = palmer._calc_potential_loss(pe, ss, su, 10.0)
    return np.array([float(np.squeeze(x)) for x in (new_ss, new_su, recharge, runoff, loss, et, potential_loss)])


def test_h1_water_balance_one_month_from_the_printed_state(python_path: None) -> None:
    """Table 1 (central Iowa, AWC 1 + 9): each month's balance from the printed start state."""
    rows = _rows("table1_water_balance_central_iowa.csv")
    ss, su = 1.0, 9.0
    exceeded: dict[tuple[int, int], float] = {}
    for row in rows:
        value = {key: float(text) for key, text in row.items()}
        library = _one_month(value["p_in"], value["pe_in"], ss, su)
        assert np.isfinite(library).all(), _ym(row)  # NaN would pass every ``deviation > tol`` test
        assert abs(10.0 - (ss + su) - value["pr_in"]) <= AUDIT_ATOL  # PR needs no kernel
        deviations = {
            column: abs(computed - value[source])
            for (column, source), computed in zip(_WATER_BALANCE_COLUMNS, library, strict=True)
        }
        over = {column for column, deviation in deviations.items() if deviation > WATER_BALANCE_ATOL}
        # Per column: an unrelated error in a column with no documented excess must not pass just
        # because a documented excess in the same month is larger.
        assert over <= _WATER_BALANCE_EXCEEDING_COLUMNS, (_ym(row), sorted(over))
        if over:
            exceeded[_ym(row)] = round(max(deviations[column] for column in over), 4)
        ss, su = value["ss_in"], value["su_in"]
    assert exceeded == pytest.approx(_WATER_BALANCE_EXCEEDS, abs=0.0006)


def test_h1_water_balance_carrying_the_library_state_stays_within_print_rounding(python_path: None) -> None:
    """Characterization: the library's own unrounded state drifts from the printed one by at most 0.03 in.

    Palmer carried unrounded state through the same recursion; printing P and PE to 0.01 makes the
    two trajectories differ, and a dry spell keeps that difference until the soil refills. Measured
    maximum 0.0286 (S'u, July 1934); this is a ceiling for the run, not a tolerance.
    """
    rows = _rows("table1_water_balance_central_iowa.csv")
    prepared = palmer._initialize_prepared(_col(rows, "p_in"), _col(rows, "pe_in"), 10.0, 1933, 1933, 1935)
    palmer._calc_water_balances(prepared)
    library = {
        "ss_in": prepared.sssdat,
        "su_in": prepared.ssudat,
        "r_in": prepared.rdat,
        "ro_in": prepared.rodat,
        "l_in": prepared.tldat,
        "et_in": prepared.etdat,
        "pl_in": prepared.pldat,
        "pr_in": prepared.prdat,
    }
    assert all(np.isfinite(values).all() for values in library.values())
    worst = max(float(np.abs(values.reshape(-1) - _col(rows, name)).max()) for name, values in library.items())
    # A ceiling, not a tolerance: the measured maximum is 0.0286 (S'u, July 1934). Less drift is an
    # improvement and must not fail this validation test.
    assert worst < 0.03
    # PRO is the soil moisture at the start of the month: the previous month's printed S.
    np.testing.assert_allclose(prepared.spdat.reshape(-1)[1:], _col(rows, "s_in")[:-1], atol=0.03)


def _ratio_interval(numerator: float, denominator: float) -> tuple[float, float] | None:
    """Interval for a coefficient built from two means printed to 0.01; None when the mean could be 0."""
    if denominator - HALF_2DP <= 0:
        return None
    return max(numerator - HALF_2DP, 0.0) / (denominator + HALF_2DP), (numerator + HALF_2DP) / (denominator - HALF_2DP)


def test_h2_cafec_coefficients_apply_the_zero_sum_conventions() -> None:
    """`_calc_cafec_coefficients` wires the ratios and the printed zero-sum conventions.

    The stage test below calls the ratio function directly, so it takes the conventions from the
    test; this pins the production wiring: 1.0 when both sums of alpha, beta or gamma are zero, 0.0
    for delta's, and 0.0 when only the denominator vanishes.
    """
    prepared = palmer._initialize_prepared(np.zeros(24), np.zeros(24), 10.0, 2000, 2000, 2001)
    for name in ("etsum", "petsum", "rsum", "prsum", "rosum", "spsum", "tlsum", "plsum"):
        setattr(prepared, name, np.zeros((12, 1)))
    prepared.etsum[0], prepared.petsum[0] = 6.0, 24.0  # alpha = 0.25
    prepared.rsum[1], prepared.prsum[1] = 0.0, 0.0  # both zero: 1.0
    prepared.rosum[2], prepared.spsum[2] = 0.0, 5.0  # only the numerator is zero: 0.0
    prepared.tlsum[3], prepared.plsum[3] = 0.0, 0.0  # delta's both zero: 0.0
    palmer._calc_cafec_coefficients(prepared)
    assert prepared.alpha[0, 0] == 0.25
    assert prepared.beta[1, 0] == 1.0
    assert prepared.gamma[2, 0] == 0.0
    assert prepared.delta[3, 0] == 0.0


def test_h2_cafec_coefficients_follow_from_the_printed_means() -> None:
    """Table 3's alpha..delta are the library's ratio of Table 2's means, to within the means' rounding.

    Table 3's footnote says the coefficients came from long-term sums rather than the rounded means,
    so agreement is only to within the rounding of the means: an interval, not a point.
    """
    means = _rows("table2_long_term_means.csv")
    coefficients = _rows("table3_coefficients.csv")
    testable = informative = 0
    outside: list[tuple[str, str, str, float]] = []
    for mean_row, coefficient_row in zip(means, coefficients, strict=True):
        assert (mean_row["region"], mean_row["month"]) == (coefficient_row["region"], coefficient_row["month"])
        mean = {key: _num(text) for key, text in mean_row.items() if key not in ("region",)}
        for name, numerator, denominator, both_zero in (
            ("alpha", mean["et_in"], mean["pe_in"], 1.0),
            ("beta", mean["r_in"], mean["pr_in"], 1.0),
            ("gamma", mean["ro_in"], mean["s_prime_in"], 1.0),
            ("delta", mean["l_in"], mean["pl_in"], 0.0),
        ):
            printed = float(coefficient_row[name])
            point = float(palmer._calc_cafec_ratio(np.array([numerator]), np.array([denominator]), both_zero)[0])
            interval = _ratio_interval(numerator, denominator)
            if interval is None:
                # both means printed as 0: the library's convention (1.0, or 0.0 for delta) is Table 3's
                assert denominator == 0, (mean_row["region"], mean_row["month"], name)
                assert numerator == 0, (mean_row["region"], mean_row["month"], name)
                assert printed == point, (mean_row["region"], mean_row["month"], name)
                continue
            testable += 1
            low, high = interval
            # the library's ratio of the printed means is within the interval's width of Table 3's value
            assert abs(point - printed) <= high - low, (mean_row["region"], mean_row["month"], name)
            informative += high - low <= 0.02
            if not low - HALF_4DP <= printed <= high + HALF_4DP:
                outside.append(
                    (
                        mean_row["region"],
                        mean_row["month"],
                        name,
                        round(min(abs(printed - low), abs(printed - high)), 4),
                    )
                )
    # western Kansas May beta: R = 0.38, PR = 3.36 allow at most 0.1148, Table 3 prints 0.1155
    assert [entry[:3] for entry in outside] == [("western_kansas", "5", "beta")]
    assert outside[0][3] == pytest.approx(0.0007, abs=0.0001)
    assert (testable, informative) == (92, 75)


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_k_prime_follows_from_the_printed_means(region: str, python_path: None) -> None:
    """The library's Equation 26, fed Table 2's means and Table 9's D-bar, gives Table 9's K'.

    With alpha 1, the other coefficients zero and PE at D-bar, P-hat is D-bar. Two years with P at 0.5 and 2.5 times
    D-bar then depart by -0.5 and 1.5 times D-bar: the mean absolute departure is D-bar, the mean departure half of it.
    """
    means = _region(_rows("table2_long_term_means.csv"), region)
    table9 = _region(_rows("table9_k_factors.csv"), region)
    dbar, printed = _col(table9, "d_bar_in"), _col(table9, "k_prime")
    prepared = palmer._initialize_prepared(
        np.concatenate([0.5 * dbar, 2.5 * dbar]), np.tile(dbar, 2), 10.0, 2000, 2000, 2001
    )
    prepared.alpha = np.ones((12, 1))
    for name in ("beta", "gamma", "delta"):
        setattr(prepared, name, np.zeros((12, 1)))
    for name in ("prdat", "spdat", "pldat"):
        setattr(prepared, name, np.zeros((2, 12, 1)))
    for total, column in (("petsum", "pe"), ("rsum", "r"), ("rosum", "ro"), ("psum", "p"), ("tlsum", "l")):
        setattr(prepared, total, _col(means, f"{column}_in").reshape(12, 1))
    palmer._calc_zindex_factors(prepared)
    library_dbar, k_prime = palmer._calc_k_prime_and_dbar(prepared)
    np.testing.assert_allclose(library_dbar[:, 0], dbar, rtol=1e-12)
    for index, (row, value) in enumerate(zip(means, k_prime[:, 0], strict=True)):
        deviation, bound = abs(value - printed[index]), _eq26_terms(row, dbar[index])[1]
        if excess := _TABLE9_EQ26_EXCEEDS.get((region, index + 1)):
            assert bound < deviation == pytest.approx(excess, abs=0.0005), index + 1
        else:
            assert deviation <= bound, index + 1


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_h3_k_factors_normalize_to_table_3(region: str, monkeypatch: pytest.MonkeyPatch, python_path: None) -> None:
    """Given Table 9's printed D-bar and K', the library's K = 17.67 K' / sum(D-bar K') is Table 3's K.

    D-bar comes from the library's own calibration record, so it is injected here: this exercises the
    normalization, and Equation 26 for K' is audited from the print above.
    """
    rows = _region(_rows("table9_k_factors.csv"), region)
    dbar = _col(rows, "d_bar_in").reshape(12, 1)
    k_prime = _col(rows, "k_prime").reshape(12, 1)
    monkeypatch.setattr(palmer, "_calc_k_prime_and_dbar", lambda _prepared: (dbar, k_prime))
    prepared = palmer._initialize_prepared(np.zeros(24), np.zeros(24), 10.0, 2000, 2000, 2001)
    palmer._calc_kfactors(prepared)

    sum_bound = float(((dbar + k_prime) * HALF_2DP).sum())
    printed = _col(_region(_rows("table3_coefficients.csv"), region), "k_weight")
    library = prepared.ak.reshape(12)
    assert np.isfinite(library).all()  # an infinite K would make the bound infinite and pass
    bound = library * (HALF_2DP / k_prime.reshape(12) + sum_bound / float((dbar * k_prime).sum())) + HALF_2DP
    assert np.all(np.abs(library - printed) <= bound)


def test_h4_cafec_precipitation_d_and_z_for_western_kansas(python_path: None) -> None:
    """Table 4: from printed PE, PR, PRO, PL, P and Table 3's coefficients and K, the library's P-hat and Z."""
    coefficients = _region(_rows("table3_coefficients.csv"), "western_kansas")
    prepared = palmer._initialize_prepared(np.zeros(48), np.zeros(48), 6.0, 1932, 1932, 1935)
    for name in ("alpha", "beta", "gamma", "delta"):
        setattr(prepared, name, _col(coefficients, name).reshape(12, 1))
    prepared.ak = _col(coefficients, "k_weight").reshape(12, 1)
    z = np.full((4, 12, 1), np.nan)
    for row in _rows("table4_moisture_departures_western_kansas.csv"):
        value = {key: float(text) for key, text in row.items()}
        year, month = int(value["year"]) - 1932, int(value["month"]) - 1
        prepared.pet[year, month] = value["pe_in"]
        prepared.prdat[year, month] = value["pr_in"]
        prepared.spdat[year, month] = value["pro_in"]
        prepared.pldat[year, month] = value["pl_in"]
        prepared.precips[year, month] = value["p_in"]
        p_hat = float(np.asarray(palmer._calc_cafec_zindex(prepared, z, year, month)).reshape(-1)[0])
        d_library = value["p_in"] - p_hat
        coef = {key: float(text) for key, text in coefficients[month].items() if key != "region"}
        # Table 4's footnote: col 10 = col 6 + col 7 + col 8 - col 9, so the printed P-hat is the sum of
        # four products each rounded to 0.01. Added to that: rounding of the four inputs (0.01) and of
        # the four coefficients (0.0001), which the library multiplies unrounded.
        inputs = (value["pe_in"], value["pr_in"], value["pro_in"], value["pl_in"])
        weights = (coef["alpha"], coef["beta"], coef["gamma"], coef["delta"])
        carried = sum(w * HALF_2DP for w in weights) + sum(x * HALF_4DP for x in inputs)
        summed_terms = 4 * HALF_2DP
        tag = _ym(row)
        assert abs(p_hat - value["p_hat_in"]) <= carried + summed_terms, tag
        # The library returns no d: this composes it from P and the library's P-hat, so the printed
        # identity above and the P-hat bound already imply the tolerance used here.
        assert abs(d_library - value["d_in"]) <= carried + summed_terms + 2 * HALF_2DP, tag
        z_bound = coef["k_weight"] * (carried + summed_terms + HALF_2DP) + abs(value["d_in"]) * HALF_2DP + HALF_2DP
        assert abs(float(z[year, month, 0]) - value["z_big_in"]) <= z_bound, tag


def test_h4_first_p_hat_bound_is_exceeded_in_eight_months() -> None:
    """Without the four product roundings the P-hat bound fails in the months the README names (#2048).

    In exact arithmetic on the printed decimals: May 1933 exceeds the bound by 0.00005 only.
    """
    coefficients = _region(_rows("table3_coefficients.csv"), "western_kansas")
    exceeded = {}
    for row in _rows("table4_moisture_departures_western_kansas.csv"):
        weights = [Decimal(coefficients[int(row["month"]) - 1][name]) for name in ("alpha", "beta", "gamma", "delta")]
        inputs = [Decimal(row[name]) for name in ("pe_in", "pr_in", "pro_in", "pl_in")]
        products = [w * x for w, x in zip(weights, inputs, strict=True)]
        bound = sum(weights) * Decimal("0.005") + sum(inputs) * Decimal("0.00005")
        excess = abs(sum(products[:3]) - products[3] - Decimal(row["p_hat_in"])) - bound
        assert excess <= 4 * Decimal("0.005"), _ym(row)
        if excess > 0:
            exceeded[_ym(row)] = excess
    assert list(exceeded) == [
        (1932, 6),
        (1933, 5),
        (1933, 6),
        (1933, 8),
        (1934, 3),
        (1934, 4),
        (1934, 8),
        (1934, 9),
    ]
    assert float(exceeded[1933, 5]) == pytest.approx(0.0000475, abs=1e-9)


@lru_cache(maxsize=1)
def _table12_z_series() -> np.ndarray:
    """Z from January 1888: Palmer's stated March 1888 Z = +0.81 (X = +0.27), then Table 12's column 2.

    January and February 1888 (Z = 0) and March (Z = 0.81, the value Palmer states) are modelled, not
    printed: the table starts in April, and the library's recursion begins at zero. Padding to whole
    years after July 1891 is Z = 0 and is never compared.
    """
    z = [0.0, 0.0, 0.81] + [float(r["z"]) for r in _rows("table12_severity_western_kansas.csv")]
    series = np.array(z + [0.0] * (48 - len(z)))
    series.setflags(write=False)  # shared through lru_cache
    return series


def _pdi_x(z: np.ndarray) -> np.ndarray:
    x = _palmer_pdi.calculate(z.reshape(4, 12, 1), PdiDurationFactors.from_defaults()).pdsi.reshape(-1)[3:43]
    assert np.isfinite(x).all()  # NaN would pass every ``deviation > tol`` test
    return x


def _printed_x() -> np.ndarray:
    return _col(_rows("table12_severity_western_kansas.csv"), "x")


def _months(rows: list[dict[str, str]], mask: np.ndarray) -> list[tuple[int, int]]:
    return [_ym(row) for row, flag in zip(rows, mask, strict=True) if flag]


# Months where the library's pdi.f recursion differs from the printed X by more than 0.02, each
# downstream of one of the three printed inconsistencies: June 1889 X1 (carried into X3 until the
# spell ends in August), June 1890 Z/3 (the slip of 0.033 decays by 0.897 a month) and July 1891 Z/3
# (1.74 printed for 4.22 / 3 = 1.41). Z is right in both months; the printed recursion used the slipped Z/3.
_H5_EXCEEDS = [(1889, 6), (1889, 7), (1890, 6), (1890, 7), (1890, 8), (1890, 9), (1890, 10), (1891, 7)]


def test_h5_pdi_recursion_reproduces_table_12_where_the_paper_is_consistent() -> None:
    """The pdi.f recursion on Table 12's printed Z gives the printed X in 32 of 40 months, within 0.02."""
    rows = _rows("table12_severity_western_kansas.csv")
    deviation = np.abs(_pdi_x(_table12_z_series()) - _printed_x())
    assert _months(rows, deviation > X_ATOL) == _H5_EXCEEDS


def test_h5_the_eight_months_follow_from_the_three_printed_inconsistencies() -> None:
    """Counterfactual: allow for the three slips with the print's own arithmetic and every month matches.

    The slips of June 1890 and July 1891 are in Z/3, not in Z. The printed recursion used the slipped
    Z/3, so those months take Z = 3 x the printed Z/3 here to follow it.
    June 1889 X1 is 0.95 + 0.25 = 1.20, which the library gives (1.208); its printed 1.10 carried
    into X3 for June and July, whose printed-recursion values are 1.20 and 1.196.
    """
    rows = _rows("table12_severity_western_kansas.csv")
    repaired = _table12_z_series().copy()
    for (year, month), row in zip((_ym(r) for r in rows), rows, strict=True):
        if (year, month) in {(1890, 6), (1891, 7)}:
            repaired[3 + rows.index(row)] = 3 * float(row["z_over_3"])
    expected = _printed_x().copy()
    june_1889 = next(i for i, row in enumerate(rows) if _ym(row) == (1889, 6))
    expected[june_1889] = 0.95 + 0.25
    # July's X3 by the printed recursion: X3(June) + Z/3(July) - 0.103 X3(June)
    expected[june_1889 + 1] = expected[june_1889] + float(rows[june_1889 + 1]["z_over_3"]) - 0.103 * expected[june_1889]
    deviation = np.abs(_pdi_x(repaired) - expected)
    assert _months(rows, deviation > X_ATOL) == []


@lru_cache(maxsize=1)
def _pdi_tools() -> ModuleType:
    """The script that traces the pdi.f recursion and edits copies of it."""
    spec = importlib.util.spec_from_file_location("palmer_pdi_tools", ROOT / "scripts" / "palmer_pdi_tools.py")
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_scpdsi_recursion_with_palmers_factors_is_the_pdi_recursion_on_table_12() -> None:
    """The two recursions were written separately: one from pdi.f, one from the papers (#1765)."""
    z = _table12_z_series()
    national = DurationFactors(p_dry=0.897, q_dry=1.0 / 3.0, p_wet=0.897, q_wet=1.0 / 3.0)
    x = index_from_anomalies(z, duration_factors=national).x[3:43]
    np.testing.assert_allclose(x, _pdi_x(z), rtol=0, atol=1e-12)


def test_h6_threshold_of_wells_et_al_differs_from_table_12() -> None:
    """Wells et al. (2004, p. 2337) establish a spell at |X| >= 0.5; Palmer's printed example, like pdi.f, uses 1.

    Switching only that threshold in a copy of the pdi.f recursion moves it away from the printed X
    in 7 months where the unchanged recursion agrees with it. Up to v3.4.1 this test also showed that
    the recursion scpdsi() used then equals that copy (mechanism E of
    docs/research/reference-papers/palmer-recursion-divergence.md, #1631).
    """
    rows = _rows("table12_severity_western_kansas.csv")
    z = _table12_z_series()
    try:
        variant: Any = _pdi_tools().build_pdi_variant(("E",))
    except RuntimeError as error:  # the variant edits the library source text by design
        raise AssertionError(
            f"scripts/palmer_pdi_tools.py no longer matches the library source, so update its edits: {error}"
        ) from error
    x = variant.calculate(z.reshape(4, 12, 1), variant.PdiDurationFactors.from_defaults()).pdsi.reshape(-1)[3:43]
    assert np.isfinite(x).all()
    variant_gap = np.abs(x - _printed_x()) > X_ATOL
    pdi_gap = np.abs(_pdi_x(z) - _printed_x()) > X_ATOL
    assert _months(rows, variant_gap & ~pdi_gap) == [
        (1889, 2),
        (1889, 3),
        (1889, 4),
        (1889, 5),
        (1890, 1),
        (1890, 2),
        (1890, 3),
    ]


def _full_series(
    region: str, corrected: dict[tuple[int, int], Decimal] | None = None
) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """The months, the Z of rule 1 and the printed X of one region's full tables."""
    weights = [Decimal(row["k_weight"]) for row in _region(_rows("table3_coefficients.csv"), region)]
    z = _z_from_departures(region)
    for (year, month), d in (corrected or {}).items():
        z[year, month] = (d * weights[month - 1]).quantize(Decimal("0.01"), ROUND_HALF_UP)
    x = _series(_FULL[region][1])
    assert list(z) == list(x)
    return list(z), np.array([float(value) for value in z.values()]), np.array([float(x[tag]) for tag in z])


def _trace(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PDSI of the pdi.f recursion, and X1, X2, X3 and Pe of every month."""
    result, rows = _pdi_tools().trace_pdi(z, PdiDurationFactors.from_defaults())
    x = np.asarray(result.pdsi).reshape(-1)
    assert np.isfinite(x).all()
    return x, np.array([row["post"] for row in rows])


# Rule 2's count. The counts for the recursion scpdsi() used before #1765 are in the README and at the v3.4.1 tag.
@pytest.mark.parametrize(
    ("region", "corrected", "counts"),
    [
        ("western_kansas", None, (912, 789)),
        ("central_iowa", None, (396, 235)),
        ("central_iowa", _IOWA_CORRECTED, (396, 245)),
    ],
    ids=["kansas", "iowa-as-printed", "iowa-corrected"],
)
def test_h7_recursion_on_the_full_tables(
    region: str, corrected: dict[tuple[int, int], Decimal] | None, counts: tuple[int, ...]
) -> None:
    """Tables 5 and 6 through the recursion against Tables 13 and 16, by the rules in the README."""
    _, z, printed = _full_series(region, corrected)
    pdi, _ = _trace(z)
    measured = (printed.size, int((np.abs(pdi - printed) <= X_ATOL).sum()))
    assert measured == counts


def test_h7_corrected_iowa_misses_form_twelve_runs() -> None:
    """The 151 months outside 0.02 are concentrated: five runs of 13 months or longer hold 126 (#2048)."""
    tags, z, printed = _full_series("central_iowa", _IOWA_CORRECTED)
    x, _ = _trace(z)
    missed = np.concatenate([[False], np.abs(x - printed) > X_ATOL, [False]])
    edges = np.flatnonzero(missed[1:] != missed[:-1]).reshape(-1, 2)  # first month, and the month after the last
    lengths = np.diff(edges, axis=1).reshape(-1)
    assert (lengths.size, int(lengths.sum())) == (12, 151)
    assert [(tags[start], tags[stop - 1], int(stop - start)) for start, stop in edges if stop - start >= 13] == [
        ((1930, 9), (1933, 5), 33),
        ((1942, 4), (1945, 7), 40),
        ((1947, 10), (1948, 10), 13),
        ((1958, 8), (1960, 8), 25),
        ((1960, 12), (1962, 2), 15),
    ]
    assert sorted(lengths)[:7] == [1, 1, 3, 4, 4, 4, 8]


# Months in which Palmer's worksheet steps away from its own recurrence and then carries the step on.
_KANSAS_SLIPS = [
    (1889, 6),
    (1890, 6),
    (1891, 7),
    (1893, 11),
    (1895, 2),
    (1899, 7),
    (1904, 1),
    (1911, 4),
    (1912, 1),
    (1913, 8),
    (1928, 12),
    (1930, 6),
    (1942, 1),
    (1948, 11),
    (1952, 8),
]
_KANSAS_SIGN = [(1887, 4)]
# Palmer kept X3 in the first four and X1 in the last three, where his written rule takes the other candidate.
_KANSAS_SELECTION = {
    (1910, 2): 2,
    (1911, 10): 2,
    (1911, 11): 2,
    (1914, 12): 2,
    (1932, 2): 0,
    (1932, 3): 0,
    (1932, 4): 0,
}
_KANSAS_END = [(1962, 10), (1962, 11), (1962, 12)]
_KANSAS_UNEXPLAINED = [(1909, 10)]  # 0.33 printed for 0.07; November follows from 0.07


def test_h7_kansas_misses_by_category() -> None:
    """With the 15 slips carried forward as Palmer did, 12 months of 912 are left, each in its category."""
    tags, z, printed = _full_series("western_kansas")
    x, candidates = _trace(z)
    for tag in _KANSAS_SLIPS:
        month = tags.index(tag)
        assert abs(x[month] - printed[month]) > X_ATOL, tag  # a slip is not already the effect of an earlier one
        z[month] += 3 * (printed[month] - x[month])
        x, candidates = _trace(z)
        assert abs(x[month + 1] - printed[month + 1]) <= X_ATOL, tag  # the next month continues from the print
    left = {tag: i for i, tag in enumerate(tags) if abs(x[i] - printed[i]) > X_ATOL}
    assert sorted(left) == sorted([*_KANSAS_SIGN, *_KANSAS_SELECTION, *_KANSAS_END, *_KANSAS_UNEXPLAINED])
    for tag in _KANSAS_SIGN:
        assert abs(printed[left[tag]] + x[left[tag]]) <= X_ATOL, tag
    for tag, candidate in _KANSAS_SELECTION.items():
        assert abs(candidates[left[tag], candidate] - printed[left[tag]]) <= X_ATOL, tag
    undecided = (candidates[:, 3] > 0) & (candidates[:, 3] < 100)
    last_decided = int(np.flatnonzero(~undecided)[-1])
    for tag in _KANSAS_END:
        assert left[tag] > last_decided, tag


# Alley, W. M. (1984), J. Climate Appl. Meteor., 23, 1100-1109, Table 2: Washington, DC, December 1931 to
# December 1932. The month before is set so that December's X3 is the printed -4.75.
_ALLEY_Z = [-2.75, 0.36, -0.51, 3.83, -0.89, 1.15, -0.34, -1.41, -2.89, 0.05, 4.12, 4.08, 1.88]
_ALLEY_X = [-4.75, 0.12, -0.17, 1.28, 0.85, 1.15, -0.11, -0.57, -1.47, 0.02, 1.39, 2.61, 2.97]


def test_pdi_recursion_reproduces_alley_table_2() -> None:
    """A second author's worked example, with a drought that ends and one attempt that fails.

    The first printed X sets the state before it, so it is given; the other 12 months test the recursion.

    The bound is the rounding of Z/3 summed over the recursion's memory, 0.00167 / 0.103, and of X.
    """
    before = 3 * (_ALLEY_X[0] - _ALLEY_Z[0] / 3) / 0.897
    z = np.zeros(48)
    z[2 : 3 + len(_ALLEY_Z)] = [before, *_ALLEY_Z]
    np.testing.assert_allclose(_pdi_x(z)[: len(_ALLEY_X)], _ALLEY_X, rtol=0, atol=HALF_2DP / 3 / 0.103 + HALF_2DP)
