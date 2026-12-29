"""Tests of ``_palmer_selfcal`` against Palmer (1965), Wells et al. (2004) and the clean-room specification.

"Check" numbers refer to Section 6 of the specification and ``OC-`` ids to Section 5. Page numbers are printed pages.

Palmer's tables are read from ``fixture/palmer_literature`` by their column names. Northwestern North Dakota has no
fixture, and its cells are in ``NORTH_DAKOTA``. Each comparison with a printed table prints its largest difference
and the month where it occurs, which ``pytest -rP`` shows for a test that passes.

Where a printed table is not what the procedure gives, the month is listed with its reason in ``CORRECTED``,
``TABLE_12_SLIPS``, ``PRINTED_SLIPS``, ``OTHER_COLUMN`` or ``RESTARTS``. Every other month is held to the tolerance,
and a listed month must still differ in the way its entry says.
"""

import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import _palmer_selfcal as selfcal

FIXTURES = Path(__file__).parent / "fixture" / "palmer_literature"
TABLE_2 = "table2_long_term_means.csv"
TABLE_3 = "table3_coefficients.csv"
TABLE_9 = "table9_k_factors.csv"
TABLE_12 = "table12_severity_western_kansas.csv"
DEPARTURES = {  # Tables 5 and 6 (palmer-1965, pp. 16-17)
    "western_kansas": "table5_departures_western_kansas.csv",
    "central_iowa": "table6_departures_central_iowa.csv",
}
SEVERITY = {  # Tables 13 and 16 (palmer-1965, pp. 35, 41)
    "western_kansas": "table13_severity_western_kansas_1887_1962.csv",
    "central_iowa": "table16_severity_central_iowa_1930_1962.csv",
}
FIRST_YEAR = {"western_kansas": 1887, "central_iowa": 1930}  # of the tables of DEPARTURES and SEVERITY
MEAN_COLUMNS = {  # the five means of Step 2, and their columns in Table 2
    "mean_pet": "pe_in",
    "mean_recharge": "r_in",
    "mean_runoff": "ro_in",
    "mean_precip": "p_in",
    "mean_loss": "l_in",
}
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
LENGTHS = (3, 6, 9, 12, 18, 24, 30, 36, 42, 48)  # OC-05
FLAG = selfcal.SelfCalStatus
PALMER = selfcal.DurationFactors(p_dry=0.897, q_dry=1 / 3, p_wet=0.897, q_wet=1 / 3)  # (palmer-1965, p. 22, Eq. 25)
UNEQUAL = selfcal.DurationFactors(p_dry=0.9, q_dry=0.1, p_wet=0.9, q_wet=0.5)
HALVING = selfcal.DurationFactors(p_dry=0.5, q_dry=1.0, p_wet=0.5, q_wet=1.0)  # exact in binary arithmetic
MEANS = {
    "mean_pet": np.full(12, 3.0),
    "mean_recharge": np.full(12, 0.3),
    "mean_runoff": np.full(12, 0.1),
    "mean_precip": np.full(12, 2.5),
    "mean_loss": np.full(12, 0.4),
}
UNIT_MEANS = {  # demand and supply both 1, so that Eq. 1 is K' = 1.5 log10(3.8 / D-bar) + 0.5
    "mean_pet": np.ones(12),
    "mean_recharge": np.zeros(12),
    "mean_runoff": np.zeros(12),
    "mean_precip": np.ones(12),
    "mean_loss": np.zeros(12),
}

# Northwestern North Dakota has no fixture. These cells were read from the page images: D-bar and K' from Table 9
# (palmer-1965, p. 25) and the five means from Table 20 (palmer-1965, p. 47), with T (trace) entered as zero.
# The cells agree with the other rows of their tables. In Table 9: D-bar K', the row sum of 12.46, and
# K = 17.67 K' / 12.46. In Table 20: alpha = ET / PE, beta = R / PR, gamma = RO / (6.00 - PR), delta = L / PL,
# and P + L = ET + R + RO to 0.02.
# Two cells of Table 20 do not agree: L for May prints .91, where delta, PL and the other means give .73, and P for
# September prints 1.26, where the other means give 1.29. The maintainer read both in an enlarged image of the page,
# and they are entered as printed. The printed K' fits the printed cells: Eq. 26 gives 1.367 and 1.586 for the
# printed 1.37 and 1.59, where .73 and 1.29 give 1.38 and 1.58.
NORTH_DAKOTA = {  # PE, R, RO, P, L (Table 20), then D-bar, K' (Table 9)
    "jan": (0.0, 0.41, 0.01, 0.42, 0.0, 0.20, 2.42),
    "feb": (0.0, 0.39, 0.0, 0.40, 0.0, 0.23, 2.33),  # RO is a trace
    "mar": (0.0, 0.59, 0.01, 0.61, 0.0, 0.33, 2.08),  # PE is a trace
    "apr": (0.91, 0.40, 0.02, 1.02, 0.25, 0.67, 1.64),
    "may": (2.95, 0.13, 0.0, 1.80, 0.91, 1.04, 1.37),  # L as printed
    "jun": (4.26, 0.32, 0.15, 3.43, 0.57, 1.48, 1.14),
    "jul": (5.52, 0.0, 0.0, 2.13, 1.33, 0.98, 1.48),
    "aug": (4.69, 0.0, 0.0, 1.85, 0.48, 0.81, 1.66),
    "sep": (2.68, 0.21, 0.0, 1.26, 0.17, 0.91, 1.59),  # P as printed
    "oct": (1.13, 0.21, 0.0, 0.77, 0.07, 0.59, 1.81),
    "nov": (0.02, 0.54, 0.0, 0.55, 0.0, 0.38, 2.00),  # L is a trace
    "dec": (0.0, 0.37, 0.0, 0.37, 0.0, 0.19, 2.45),
}

# Departures that the tests replace, because Palmer's own totals beneath Table 6 (palmer-1965, p. 17) show that the
# printed cell is wrong. The fixture keeps the print. ``test_corrected_departures_agree_with_the_printed_totals``
# holds the evidence of the totals. The second piece of evidence is Table 16 (palmer-1965, p. 41).
CORRECTED = {
    "central_iowa": {
        # Prints .85. The positive entries of November then sum to 13.89 where 17.89 is printed, and give a D-bar of
        # 1.18 where 1.33 is printed. Table 16 rises from 1.14 to 2.99 in this month, which .85 cannot do.
        "1931-11": 4.85,
        # Prints -.39. The printed totals of August count 0.39 as positive. Table 16 goes from -3.45 to -2.97,
        # which is Eq. 25 with Z = +0.39 x 0.93; -0.39 gives -3.22.
        "1957-08": 0.39,
    },
}

# Check 8. The months in which a column of Table 12 (palmer-1965, p. 31) is not what its own neighbours give. The
# later months of X3 and X follow from the printed value. ``test_check_8_slips_are_in_the_columns_of_table_12``
# holds the evidence, which is in the table itself.
TABLE_12_SLIPS = {
    # 1888-07: prints 0 with columns 10 and 11 blank, where Z/3 = 0.14. The text says of this month that both
    # candidates "must be computed at every opportunity" (p. 32), and October 1888 prints X1 = Z/3 = 0.23.
    # 1889-06: prints 1.10, where the 0.95 of May and the 0.25 of column 11 make 1.20.
    "x1": ["1888-07", "1889-06"],
    # 1890-06: column 9 prints -0.94 for Z/3, where -2.92 / 3 = -0.97.
    "x2": ["1890-06"],
    # 1891-07: column 9 prints 1.74 for Z/3, where 4.22 / 3 = 1.41.
    "x3": ["1889-06", "1890-06", "1891-07"],
    "x": ["1889-06", "1890-06", "1891-07"],
}

# Check 11. The months in which Table 13 or 16 prints a value that is neither within 0.10 of Step 10 nor Eq. 25
# applied to its own printed value of the month before. The months after each one follow from the printed value.
_IOWA_1931 = [f"1931-{month:02d}" for month in range(1, 12)]  # January to November
PRINTED_SLIPS = {
    "western_kansas": {
        "1887-04": "prints -.84: Z = +2.51 gives X1 = +0.84, and the -.34 of May is Z/3, which needs X2 = 0 in April",
        "1891-07": "prints 4.21: the 1.74 of Table 12, column 9, where 4.22 / 3 = 1.41 gives 3.87",
        "1909-10": "prints .33, where .22 gives 0.07; the 1.98 of November follows from 0.07 and not from .33",
        "1911-04": "prints -2.46, where -2.26 gives -2.66; May to September follow from -2.46",
        "1948-11": "prints 1.18, where 1.61 gives 2.04; the next 11 months follow from 1.18",
        "1952-08": "prints -2.02, where -2.22 gives -2.42; the next 12 months follow from -2.02",
    },
    "central_iowa": {
        # Every step from January to November 1931 is wetter than d K / 3 from Tables 6 and 3, by what 0.2 to 0.5
        # in. of d would give. The d of these months agree with the totals of Table 6. No cause was found.
        **dict.fromkeys(_IOWA_1931, "the printed step is not the Z/3 of Tables 6 and 3; cause not found"),
        "1934-05": "prints -5.11, where -4.09 gives -5.44; June to August follow from -5.11",
        "1937-08": "prints -.71, the value of July, where -.71 gives -0.57; the next 4 months follow from -.71",
        "1942-06": "prints 2.24, where 2.06 gives 2.34; July follows from 2.24",
        "1943-07": "prints 3.56, where 2.65 gives 3.66; the next 5 months follow from 3.56",
        "1958-08": "prints 2.51, where 2.90 gives 2.69; the next 5 months follow from 2.51",
        "1960-12": "prints 1.17, where 1.64 gives 1.27; January follows from 1.17",
    },
}

# Check 11. The months in which the print is one of the code's own columns, but not the one that Step 10 reports.
# The code is as the specification decides; each entry names the rule that the print does not follow.
_KEPT_1911 = ("x3", "P_e is 3 and 4 percent (10.5); the print and Table 17 keep the drought through November")
_WAITING_1932 = ("x1", "X1 returns to zero in May, so 10.8 (p. 33) gives X2 to the waiting months; the print gives X1")
_RECORD_END = ("x2", "undecided when the record ends: OC-20 (a) gives X3; the print gives X2")
_IOWA_1957 = [f"1957-{month:02d}" for month in range(5, 13)] + [f"1958-{month:02d}" for month in range(1, 6)]
# With August 1957 corrected, the effective wetness from May 1957 sums to +0.049 in May 1958 with the offset 0.1545
# of OC-31 (a). The ending period then stays open until the drought ends in July 1958, and its months take X1 or X2.
# With the 0.15 of Eq. 29 the sum is -0.009 (0.00 with Z to two decimals), P_e returns to zero, and the drought runs
# through May 1958, as Tables 16 and 18 print it.
_KEPT_1957 = ("x3", "the sum of U_w is +0.049 with the offset 0.1545 (OC-31 (a)) and not positive with 0.15")
OTHER_COLUMN = {
    "western_kansas": {
        "1895-08": ("x3", "U_d = 0.1494 - 0.1545 opens an ending period (OC-28, OC-31); Z = .15 less 0.15 is 0"),
        "1910-02": ("x3", "Z = +0.02 opens an ending period at 3 percent (10.5); the print keeps the wet spell"),
        **dict.fromkeys(("1911-10", "1911-11"), _KEPT_1911),
        "1914-12": ("x3", "U_w = +0.01 opens an ending period at 1 percent; the print and Table 17 keep the drought"),
        **dict.fromkeys(("1932-02", "1932-03", "1932-04"), _WAITING_1932),
        **dict.fromkeys(("1962-10", "1962-11", "1962-12"), _RECORD_END),
    },
    "central_iowa": {
        "1935-03": ("x1", "X1 returns to zero in April, so 10.8 (p. 33) gives X2 to March; the print gives X1"),
        **dict.fromkeys(_IOWA_1957, _KEPT_1957),
    },
}

# Check 11. Windows that are compared with Step 10 started from zero in their first month.
RESTARTS = {
    "central_iowa": {
        # Palmer starts July 1947 from zero: "Since this was the first dry month, the drought index for the previous
        # month was, of course, zero" (p. 26-27), and Table 18 has a drought established in August 1947. By Eq. 30
        # the wet spell that stood at 5.35 in June is 20, 50 and 82 percent ended in July to September, so
        # 10.7(ii) (OC-18, from pp. 33-34) establishes no drought, and X2 runs on until June 1948. Given the start
        # from zero, every printed value to the end of the drought of 1948 is what Step 10 gives.
        ("1947-07", "1948-10"): "a drought is established while the wet spell is not ended (10.7(ii), OC-18)",
    },
}


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


def _index(z, factors=PALMER):
    """Step 10 alone."""
    return selfcal.index_from_anomalies(anomalies=np.asarray(z, dtype=np.float64), duration_factors=factors)


def _run(departures, **options):
    """The entry point with a January start and plain means unless the options say otherwise."""
    return selfcal.self_calibrated_palmer(departures, **{"start_month": 1, **MEANS, **options})


def _departures(seed, years):
    """A synthetic series of departures in inches with some persistence, January first."""
    noise = np.random.default_rng(seed).normal(size=12 * years + 5)
    return 1.2 * np.convolve(noise, 0.5 ** np.arange(6), mode="valid")


def _location(z_first, kappa=0.1):
    """Inputs (whole years, January first) whose first-pass anomaly d K' is ``z_first``: every K' equals ``kappa``."""
    d = np.asarray(z_first, dtype=np.float64) / kappa
    d_bar = np.abs(d).reshape(-1, 12).mean(axis=0)
    pet = 10 ** ((kappa - 0.5) / 1.5) * d_bar - 2.8  # Eq. 1 solved for the demand, with a supply of 1
    assert (pet >= 0.0).all()
    return {**UNIT_MEANS, "departures": d, "start_month": 1, "mean_pet": pet}


def _block(first, rest, months):
    """One extreme month followed by steady months: the extreme t-month sums are first + rest (t - 1)."""
    return [first] + [rest] * (months - 1)


def _reference_factors(z_first, sign):
    """Steps 5 to 9 for one sign, written with NumPy's own correlation and least squares."""
    lengths = np.array(LENGTHS, dtype=np.float64)
    extremes = np.array([sign * (sign * np.convolve(z_first, np.ones(t), mode="valid")).max() for t in LENGTHS])
    kept = lengths.size
    while kept > 4 and sign * np.corrcoef(lengths[:kept], extremes[:kept])[0, 1] < 0.85:
        kept -= 1
    slope = np.polyfit(lengths[:kept], extremes[:kept], 1)[0]
    intercept = sign * (sign * (extremes[:kept] - slope * lengths[:kept])).max()
    return 1.0 - slope / (slope + intercept), 4.0 * sign / (slope + intercept)


def _rows(name):
    """The rows of one fixture file."""
    with (FIXTURES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(cell):
    """A printed cell as a number: blank is NaN and T (trace) is zero."""
    if not cell:
        return math.nan
    return 0.0 if cell == "T" else float(cell)


def _by_region(name, region, column):
    """One column of Table 2, 3 or 9 for one region: the twelve calendar months, January first."""
    cells = {row["month"]: row[column] for row in _rows(name) if row["region"] == region}
    return np.array([_number(cells[str(month)]) for month in range(1, 13)])


def _by_label(name):
    """The rows of Table 5, 6, 13 or 16 by their first cell: a year, or the name of a row beneath the table."""
    return {row["year"]: np.array([_number(row[month]) for month in MONTHS]) for row in _rows(name)}


def _series(table, region):
    """The years of a table from ``_by_label`` as one series, from January of the first year to December 1962."""
    return np.concatenate([table[str(year)] for year in range(FIRST_YEAR[region], 1963)])


def _labels(region, size):
    """The labels, as year and month, of a series from ``_series``."""
    return [f"{FIRST_YEAR[region] + month // 12}-{month % 12 + 1:02d}" for month in range(size)]


def _departures_as_used(region):
    """Table 5 or 6 as one series, with the cells of ``CORRECTED`` replaced."""
    d = _series(_by_label(DEPARTURES[region]), region)
    labels = _labels(region, d.size)
    for month, value in CORRECTED.get(region, {}).items():
        d[labels.index(month)] = value
    return d


def _table_12():
    """Table 12 (palmer-1965, p. 31): the month labels, and columns 2, 8, 12, 15, 18 and 19 by name."""
    rows = _rows(TABLE_12)
    columns = {"z": "z", "probability": "pe_pct", "x1": "x1", "x2": "x2", "x3": "x3", "x": "x"}
    labels = [row["year"] + "-" + row["month"].zfill(2) for row in rows]
    return labels, {name: np.array([_number(row[column]) for row in rows]) for name, column in columns.items()}


def _established(x3, probability):
    """Months in which a spell becomes established, from the columns for X3 and P_e."""
    return (x3 != 0.0) & ((np.concatenate(([0.0], x3[:-1])) == 0.0) | (probability == 100.0))


def _months(labels, chosen):
    """The labels of the months for which ``chosen`` is true."""
    return [labels[month] for month in np.flatnonzero(chosen)]


def _compare(name, computed, printed, labels, tolerance):
    """Compare a computed series with a printed one: whether all months are within the tolerance, and a report.

    The report names the largest difference and its month, then each run of months beyond the tolerance. It is also
    printed, so that ``pytest -rP`` shows the measured difference of a test that passes.
    """
    difference = np.abs(computed - printed)

    def largest(months):
        month = months[np.argmax(difference[months])]
        return f"{difference[month]:.4f} at {labels[month]} ({computed[month]:.4f} against {printed[month]:g})"

    lines = [f"{name}: largest difference {largest(np.arange(difference.size))}"]
    beyond = np.flatnonzero(~(difference <= tolerance))  # a blank printed cell is NaN and counts as beyond
    for run in np.split(beyond, np.flatnonzero(np.diff(beyond) > 1) + 1):
        if run.size:
            first, last = labels[run[0]], labels[run[-1]]
            lines.append(f"{name}: beyond {tolerance} from {first} to {last}, largest {largest(run)}")
    report = "\n".join(lines)
    print(report)
    return beyond.size == 0, report


def _departs(computed, printed, direct, step=0.03):
    """The months in which a computed series of Palmer's index departs from the printed one, as a boolean array.

    A month agrees when it is within ``direct`` of the print. It also agrees when its difference is 0.897 times the
    difference of the month before, to within ``step``: the print then took the step of Eq. 25 that the code took,
    from another previous value. A printed slip therefore counts once, in its own month, and the comparison starts
    again from the printed value in the month after it. A blank printed cell is NaN and departs.

    The ``step`` of 0.03 allows for Palmer's two-decimal arithmetic (OC-28) and is measured. The largest step that
    it has to pass is 0.028 (central Iowa, August 1943), and the smallest that it has to refuse is 0.036 (X2, June
    1890).
    """
    difference = computed - printed
    carried = difference - PALMER.p_dry * np.concatenate(([0.0], difference[:-1]))
    return ~((np.abs(difference) <= direct) | (np.abs(carried) <= step))


# ---------------------------------------------------------------------------------------------------------------
# Step 10: Palmer's worked examples with his own p and q
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("level", "anomaly"), [(-1.0, -0.309), (-3.0, -0.927)])
def test_check_3_anomaly_that_holds_the_index(level, anomaly):
    """Check 3 (palmer-1965, p. 22, Table 8): the same anomaly holds the index at t = 2 and at t = 10."""
    series = _index([3.0 * level] + [anomaly] * 9)
    np.testing.assert_allclose(series.x[[0, 1, 9]], level, rtol=0, atol=1e-9)
    assert (series.x == series.x3).all()
    assert (series.probability == 0.0).all()


def test_check_4_three_dry_months_of_1947():
    """Check 4 (palmer-1965, p. 27, Table 10), within 0.03 (OC-28 allows 0.04). The start is zero (10.1, OC-22)."""
    series = _index([-2.42, -3.15, -3.14])
    np.testing.assert_allclose(series.x, [-0.81, -1.78, -2.65], rtol=0, atol=0.03)
    np.testing.assert_allclose(series.x2[:2], [-0.81, -1.78], rtol=0, atol=0.03)
    assert series.x3[0] == 0.0  # -0.81 is not yet a drought: 10.3 (c), OC-13
    assert series.x3[1] == series.x2[1]  # established in August: 10.3 (b)
    assert series.x[2] == series.x3[2]  # 10.4


def test_check_5_dry_sequences_of_figure_2():
    """Check 5 (palmer-1965, p. 27): six months of -1.0 then four of -4.0, and the four alone."""
    both = _index([-1.0] * 6 + [-4.0] * 4).x
    assert both[5] == pytest.approx(-1.54, abs=0.03)
    assert both[9] == pytest.approx(-5.55, abs=0.03)
    alone = _index([-4.0] * 4).x[3]
    assert alone == pytest.approx(-4.56, abs=0.005)  # Eq. 25 unrounded (specification, check 5)
    assert alone == pytest.approx(-4.53, abs=0.04)  # as printed: 0.0345 from Eq. 25, inside the 0.04 of OC-28


def test_check_6_decay_under_normal_weather():
    """Check 6 (palmer-1965, p. 28): the recursion, and the end of the drought that it implies (10.7, OC-33)."""
    # The dry candidate follows the bare recursion while it is inside -1.00, so the example is run at 0.4 of its size.
    scaled = _index([0.4 * -3.3] + [0.0] * 7).x2 / 0.4
    assert scaled[0] == pytest.approx(-1.10, abs=1e-9)
    assert scaled[1] == pytest.approx(-0.99, abs=0.03)
    assert scaled[7] == pytest.approx(-0.52, abs=0.03)
    assert _index([0.4 * -3.3, 0.4 * 2.94]).x2[1] < 0.0  # Z = +2.97 brings -1.10 to zero, to within 0.03
    assert _index([0.4 * -3.3, 0.4 * 3.00]).x2[1] == 0.0
    # The whole routine: the drought of -1.10 ends in the seventh normal month, when X3 comes inside -(1 - p / 2).
    series = _index([-3.3] + [0.0] * 7)
    assert series.x3[1] == pytest.approx(-0.99, abs=0.03)
    assert ((series.probability[1:7] > 0.0) & (series.probability[1:7] < 100.0)).all()
    assert (np.diff(series.probability[1:8]) > 0.0).all()
    assert series.probability[7] == 100.0
    assert series.x3[7] == 0.0
    assert (series.x[1:] == 0.0).all()  # OC-21 case 1: both candidates are zero in the months of the ending period


def test_check_7_august_1933():
    """Check 7 (palmer-1965, pp. 29-30, 33): Z_e = 9.45 and U_w = 3.74 give 40 percent, and the index is -2.45."""
    series = _index([3.0 * -4.07, 3.59])
    assert series.x3[0] == pytest.approx(-4.07, abs=1e-9)
    assert series.probability[1] == pytest.approx(40.0, abs=0.5)
    assert series.x3[1] == pytest.approx(-2.45, abs=0.01)
    assert series.x1[1] == pytest.approx(1.20, abs=0.01)  # beyond 1.00, yet no wet spell begins: 10.7(ii), OC-18
    assert series.x[1] == series.x3[1]  # undecided when the record ends: OC-20 (a)


def test_check_8_values_confirmed_in_the_text():
    """Check 8, March to June 1888 (palmer-1965, p. 32). May's Z is column 2 of Table 12; the rest is in the text."""
    series = _index([0.81, 3.13, 1.20, -0.73])
    assert series.x1[0] == series.x[0] == pytest.approx(0.27, abs=0.005)
    assert series.x1[1] == series.x3[1] == series.x[1] == pytest.approx(1.28, abs=0.03)  # established in April
    assert (series.x2[:3] == 0.0).all()
    assert series.x3[2] == series.x[2] == pytest.approx(1.55, abs=0.03)
    assert series.x1[2] == 0.0  # the computation has moved to X3
    assert (series.probability[:3] == 0.0).all()
    assert series.probability[3] == pytest.approx(33.0, abs=0.5)  # Z_e = -2.67, U_d = -0.88: OC-16
    assert series.x2[3] == pytest.approx(-0.24, abs=0.03)
    assert series.x3[3] == pytest.approx(1.15, abs=0.03)


def test_check_8_table_12():
    """Check 8 (palmer-1965, p. 31, Table 12): every month of X1, X2, X3, P_e and X, and the decisions."""
    labels, printed = _table_12()
    assert (labels[0], labels[-1], len(labels)) == ("1888-04", "1891-07", 40)
    series = _index(np.concatenate(([0.81], printed["z"])))  # March 1888, Z = +0.81, gives the starting X1 of 0.27
    computed = {name: getattr(series, name)[1:] for name in ("x1", "x2", "x3", "x", "probability")}

    def decisions(columns):
        """The months in which a spell ends, stays open, or is established."""
        p_e = columns["probability"]
        return {
            "ended": _months(labels, p_e == 100.0),
            "open": _months(labels, (p_e > 0.0) & (p_e < 100.0)),
            "established": _months(labels, _established(columns["x3"], p_e)),
        }

    assert decisions(printed)["ended"] == ["1888-12", "1889-09", "1890-04", "1891-05"]  # (palmer-1965, pp. 32-33)
    assert decisions(computed) == decisions(printed)  # OC-28: decisions must match exactly

    # 0.03 for the four indices (OC-28, ``_departs``). Exactly the months of TABLE_12_SLIPS depart, and no other.
    for name, slips in TABLE_12_SLIPS.items():
        _, report = _compare(name, computed[name], printed[name], labels, 0.03)
        assert _months(labels, _departs(computed[name], printed[name], direct=0.03)) == slips, report
    within, report = _compare("probability", computed["probability"], printed["probability"], labels, 1.5)
    assert within, report  # measured: 1.41 percent in November 1888, where the table prints whole percentages


def test_check_8_slips_are_in_the_columns_of_table_12():
    """The evidence for ``TABLE_12_SLIPS``: each printed value disagrees with the columns of its own row."""
    cells = dict(zip(_table_12()[0], _rows(TABLE_12), strict=True))
    july = cells["1888-07"]  # X1 is printed as 0 with nothing in columns 10 and 11, although Z/3 is positive
    assert (july["z_over_3"], july["m103_x1"], july["dx1"], july["x1"]) == ("0.14", "", "", "0")
    assert cells["1888-10"]["z_over_3"] == cells["1888-10"]["x1"] == "0.23"  # the same case three months later
    assert float(cells["1889-05"]["x1"]) + float(cells["1889-06"]["dx1"]) == pytest.approx(1.20)
    assert cells["1889-06"]["x1"] == cells["1889-06"]["x3"] == "1.10"
    for month, printed in (("1890-06", -0.94), ("1891-07", 1.74)):  # column 9 is not column 2 divided by 3
        assert float(cells[month]["z_over_3"]) == printed
        assert abs(float(cells[month]["z"]) / 3 - printed) > 0.03


def test_corrected_departures_agree_with_the_printed_totals():
    """The evidence for ``CORRECTED``: only the replaced value gives the totals printed beneath Table 6."""
    table = _by_label(DEPARTURES["central_iowa"])
    for month, value in CORRECTED["central_iowa"].items():
        year, column = int(month[:4]), int(month[5:]) - 1
        entries = np.array([table[str(base)][column] for base in range(1931, 1958)])  # the base years of the footnote
        for used, agrees in ((entries[year - 1931], False), (value, True)):
            entries[year - 1931] = used
            totals = [entries[entries > 0.0].sum(), -entries[entries < 0.0].sum()]
            footer = [table["sum_plus"][column], table["sum_minus"][column]]
            assert np.allclose(totals, footer, rtol=0, atol=0.005) == agrees, (month, used, totals, footer)


@pytest.mark.parametrize(("region", "first"), [("western_kansas", -0.18), ("central_iowa", 0.13)])
def test_check_11_palmer_series(region, first):
    """Check 11 (palmer-1965, Tables 13 and 16): Palmer's own index from d, his K, and p = 0.897, q = 1/3.

    Every month is within 0.10 of the print or follows from the printed value of the month before (``_departs``),
    except the months of ``PRINTED_SLIPS`` and ``OTHER_COLUMN``, which must still differ as their entries say.
    """
    d = _departures_as_used(region)
    printed = _series(_by_label(SEVERITY[region]), region)
    labels = _labels(region, d.size)
    k = _by_region(TABLE_3, region, "k_weight")  # column 7 of Table 3 (palmer-1965, p. 12)
    z = d * np.tile(k, d.size // 12)
    series = _index(z)
    assert series.x[0] == pytest.approx(first, abs=0.005)  # the zero start: 10.1, OC-22

    computed = series.x.copy()
    for (first_month, last_month), reason in RESTARTS.get(region, {}).items():
        start, stop = labels.index(first_month), labels.index(last_month) + 1
        assert np.abs(computed[start:stop] - printed[start:stop]).max() > 0.10, f"no longer needed: {reason}"
        computed[start:stop] = _index(z[start:stop]).x

    # 0.10 is measured: no other month of either table is beyond it. The months that 0.03 would add are printed.
    departs = _departs(computed, printed, direct=0.10)
    columns = {name: _departs(getattr(series, name), printed, direct=0.03) for name in ("x1", "x2", "x3")}
    for month, (name, reason) in OTHER_COLUMN[region].items():
        position = labels.index(month)
        assert abs(series.x[position] - printed[position]) > 0.10, f"{month} no longer differs: {reason}"
        assert not columns[name][position], f"{month} is no longer the printed {name}: {reason}"
        departs[position] = False
    _, report = _compare("X", computed, printed, labels, 0.10)
    print("a direct tolerance of 0.03 would add:", _months(labels, _departs(computed, printed, direct=0.03) & ~departs))
    assert _months(labels, departs) == list(PRINTED_SLIPS[region]), report


# ---------------------------------------------------------------------------------------------------------------
# Step 10: one test per rule
# ---------------------------------------------------------------------------------------------------------------


def test_spell_is_established_at_one_on_unrounded_values():
    """10.3, OC-13, OC-28: the threshold is 1.00, tested without rounding."""
    assert _index([2.988]).x3[0] == 0.0  # X1 = 0.996 is not established
    assert _index([3.0]).x3[0] == 1.0
    assert _index([-3.0]).x3[0] == -1.0
    assert _index([-1.77]).x3[0] == 0.0  # X2 = -0.59, as in February 1890 (palmer-1965, p. 31)


def test_each_index_uses_the_factors_of_its_kind():
    """10.2, 10.4, OC-11, OC-12, OC-14: X1 uses the wet pair, X2 the dry pair, X3 the pair of its spell."""
    assert _index([1.0], UNEQUAL).x1[0] == pytest.approx(0.5)
    assert _index([1.0], UNEQUAL).x2[0] == 0.0
    assert _index([-1.0], UNEQUAL).x2[0] == pytest.approx(-0.1)
    assert _index([-1.0], UNEQUAL).x1[0] == 0.0
    drought = _index([-12.0, 1.0], UNEQUAL)
    assert drought.x3[0] == pytest.approx(-1.2)
    assert drought.x3[1] == pytest.approx(0.9 * -1.2 + 0.1 * 1.0)
    assert drought.x1[1] == pytest.approx(0.5)


def test_end_of_spell_constants_follow_the_factors():
    """10.6, OC-15 (b): with p = 0.5 and q = 1, Z_e = 0.5 and the offset is 0.25, so U = 0.35 gives 70 percent."""
    series = _index([-2.0, 0.1], HALVING)
    assert series.probability[1] == pytest.approx(70.0)
    assert series.x3[1] == pytest.approx(-0.9)


def test_offset_of_effective_wetness_is_not_rounded():
    """10.5, OC-31: with Palmer's factors an ending period opens at Z >= -0.1545, not at -0.15."""
    assert 0.0 < _index([-9.0, -0.152]).probability[1] < 1.0
    assert _index([-9.0, -0.155]).probability[1] == 0.0


def test_wet_spell_ending_period_closes_when_the_sum_changes_sign():
    """10.6, 10.7(i), OC-16: the mirror image of Palmer's rule for droughts."""
    series = _index([6.0, -1.0, 3.0])
    assert 0.0 < series.probability[1] < 100.0
    assert series.x2[1] == pytest.approx(-1 / 3)
    assert series.probability[2] == 0.0
    assert series.x1[2] == 0.0
    assert series.x2[2] == 0.0
    np.testing.assert_array_equal(series.x, series.x3)


def test_spell_ends_when_the_required_amount_is_not_positive():
    """OC-17 (a): Q <= 0 in a drought ends it once some effective wetness arrives, and not in a dry month."""
    series = _index([-3.0] + [-0.16] * 60 + [-0.10])
    assert -0.5 / 0.897 < series.x3[60] < -0.5  # Z_e is negative here, and the index is still beyond -0.50 (OC-31)
    assert (series.probability[:61] == 0.0).all()  # W is tested first
    assert series.probability[61] == 100.0
    assert series.x3[61] == 0.0
    assert series.x[61] == series.x2[61] == pytest.approx(-0.1 / 3)


def test_palmer_selection_rule_and_not_the_larger_absolute_value():
    """10.8, OC-19 (a): a waiting month takes its own X1 when X2 returns to zero, although its X2 is larger."""
    series = _index([-1.5, 0.6, 1.0])
    assert abs(series.x2[1]) > series.x1[1] > 0.0
    assert series.x2[2] == 0.0
    np.testing.assert_array_equal(series.x, [series.x2[0], series.x1[1], series.x1[2]])


def test_months_undecided_at_the_end_of_the_record():
    """10.9, OC-20 (a), OC-37: the larger candidate in absolute value, and X2 on a tie."""
    series = _index([-1.5, 1.2])
    assert series.x1[1] > -series.x2[1] > 0.0
    assert series.x[1] == series.x1[1]
    tie = _index([-0.8, 0.2], HALVING)
    assert tie.x1[1] == 0.2
    assert tie.x2[1] == -0.2
    assert tie.x[1] == -0.2


def test_months_of_a_closed_ending_period_that_wait_at_the_end_of_the_record():
    """10.7(iii), 10.9, OC-20 (a), OC-37: the spell of such a month has ended, so its candidates decide, not its X3.

    The wet spell of the first month is 89 and 61 percent ended in the next two, and ends in the fourth. The second
    month is settled by 10.8 (its X1 is zero). The third and the fourth have both candidates when the record ends.
    """
    series = _index([3.0, -0.9, 0.5, -0.3])
    np.testing.assert_allclose(series.probability, [0.0, 88.54, 61.07, 100.0], rtol=0, atol=0.05)
    np.testing.assert_allclose(series.x1, [1.0, 0.0, 0.1667, 0.0495], rtol=0, atol=5e-4)
    np.testing.assert_allclose(series.x2, [0.0, -0.3, -0.1024, -0.1919], rtol=0, atol=5e-4)
    np.testing.assert_allclose(series.x3, [1.0, 0.597, 0.7022, 0.0], rtol=0, atol=5e-4)
    # The third month has an X3 of 0.702 and takes its X1; the fourth takes its X2, the larger in absolute value.
    np.testing.assert_array_equal(series.x, [series.x3[0], series.x2[1], series.x1[2], series.x2[3]])


def test_cases_the_selection_rule_does_not_cover():
    """OC-21: cases 1, 3 and 4."""
    np.testing.assert_array_equal(_index([0.0, 0.0]).x, [0.0, 0.0])  # case 1
    series = _index([-5.0, 1.0, 1.2, -0.5], UNEQUAL)
    # month 1 waits
    assert series.x1[1] == pytest.approx(0.5)
    assert series.x2[1] == pytest.approx(-0.35)
    assert series.x3[2] == series.x1[2] == pytest.approx(1.05)  # the wet spell is established in month 2
    assert series.x2[2] == pytest.approx(-0.195)  # while the other candidate is not zero
    np.testing.assert_allclose(series.x[:3], [-0.5, 0.5, 1.05], rtol=0, atol=1e-12)  # case 3: its own X1
    assert series.x2[3] == pytest.approx(-0.05)  # case 4: X2 was carried as zero, not as -0.195
    assert series.x1[3] == 0.0


def test_gap_restarts_the_recursion():
    """OC-27 rules 1 and 3: a missing month is NaN and the runs on either side are separate records."""
    z = np.random.default_rng(27).normal(scale=2.0, size=400)
    whole = _index(np.concatenate((z[:150], [np.nan], z[150:])))
    for name in whole._fields:
        np.testing.assert_array_equal(getattr(whole, name)[:150], getattr(_index(z[:150]), name))
        assert np.isnan(getattr(whole, name)[150])
        np.testing.assert_array_equal(getattr(whole, name)[151:], getattr(_index(z[150:]), name))


@pytest.fixture(scope="module")
def random_index():
    z = np.random.default_rng(1965).normal(scale=2.0, size=3000)
    factors = selfcal.DurationFactors(p_dry=0.9, q_dry=0.3, p_wet=0.8, q_wet=0.4)
    return z, factors, _index(z, factors)


def test_properties_of_the_three_indices(random_index):
    """Stated properties of Section 6 (palmer-1965, pp. 32-33) on a synthetic series."""
    _, _, series = random_index
    in_spell = np.concatenate(([False], series.x3[:-1] != 0.0))  # a spell was established before the month
    quiet = in_spell & (series.probability == 0.0)
    begins = _established(series.x3, series.probability)
    assert quiet.sum() > 100
    assert begins.sum() > 20
    assert ((series.probability >= 0.0) & (series.probability <= 100.0)).all()
    assert (series.probability[~in_spell] == 0.0).all()
    assert (series.x1 >= 0.0).all()  # OC-12
    assert (series.x2 <= 0.0).all()  # OC-12
    # when P_e = 0 in a spell
    assert (series.x1[quiet] == 0.0).all()
    assert (series.x2[quiet] == 0.0).all()
    assert (series.x[quiet] == series.x3[quiet]).all()
    assert (series.x[begins] == series.x3[begins]).all()  # X = X3 from the month of establishment
    assert ((series.x == series.x1) | (series.x == series.x2) | (series.x == series.x3)).all()


def test_spell_ends_exactly_when_the_effective_amount_reaches_the_required_one(random_index):
    """Stated property of Section 6: with Q of its ordinary sign, P_e is 100 exactly when U has reached Z_e."""
    z, factors, series = random_index
    previous, current, ended = series.x3[:-1], z[1:], series.probability[1:] == 100.0
    for sign, p, q in ((-1.0, factors.p_dry, factors.q_dry), (1.0, factors.p_wet, factors.q_wet)):
        required = (sign * 0.5 - p * previous) / q  # Z_e
        effective = current - sign * 0.5 * (1.0 - p) / q  # U
        months = (sign * previous > 0.0) & (sign * required < 0.0) & (np.abs(effective - required) > 1e-9)
        assert ended[months].sum() > 10
        np.testing.assert_array_equal(ended[months], (sign * effective <= sign * required)[months])


# ---------------------------------------------------------------------------------------------------------------
# Steps 1 to 3: K'
# ---------------------------------------------------------------------------------------------------------------


def test_mean_absolute_departure_is_the_mean_of_absolute_values():
    """Step 1, OC-01: departures of +1 and -1 have a mean of zero and a D-bar of 1."""
    k_prime = _run(np.repeat([1.0, -1.0], 12), duration_factors=PALMER, **UNIT_MEANS).k_prime
    np.testing.assert_allclose(k_prime, 1.5 * math.log10(3.8) + 0.5, rtol=1e-12)


@pytest.mark.parametrize(
    ("demand", "supply", "d_bar", "printed"),
    [
        ((0.05, 0.34, 0.0), (0.37, 0.02), 0.26, 2.25),  # western Kansas, January (Table 2; RO is a trace)
        ((6.13, 0.0, 0.0), (3.44, 2.12), 1.12, 1.31),  # central Iowa, July (Table 2)
        ((6.37, 0.03, 0.0), (2.79, 0.85), 1.56, 1.20),  # western Kansas, July, with the D-bar of Table 9 (OC-32)
        ((6.37, 0.03, 0.0), (2.79, 0.85), 1.52, 1.22),  # the same with the D-bar of the Table 5 footer
        ((3.38, 0.38, 0.07), (2.83, 0.53), 1.34, 1.20),  # western Kansas, May (OC-32)
        ((3.38, 0.38, 0.07), (2.83, 0.53), 1.33, 1.21),
        ((3.27, 0.0, 0.0), (2.99, 0.0), 1.31, 1.21),  # western Tennessee, October: the two sums of p. 26
        ((7.57, 0.0, 0.0), (2.13, 0.0), 1.23, 1.57),  # southern Texas, July: the two sums of p. 26
    ],
)
def test_check_9_cells_quoted_in_the_specification(demand, supply, d_bar, printed):
    """Check 9 (palmer-1965, p. 25, Eq. 26 and Table 9): K' to the two decimals printed."""
    names = ("mean_pet", "mean_recharge", "mean_runoff", "mean_precip", "mean_loss")
    means = {name: np.full(12, value) for name, value in zip(names, demand + supply, strict=True)}
    k_prime = _run(np.repeat([d_bar, -d_bar], 12), duration_factors=PALMER, **means).k_prime
    np.testing.assert_allclose(k_prime, printed, rtol=0, atol=0.005)


@pytest.mark.parametrize("region", ["western_kansas", "central_iowa"])
def test_check_9_table_9(region):
    """Check 9: the 24 cells of Table 9 whose means are in Table 2, with the D-bar of Table 9 (OC-32)."""
    d_bar = _by_region(TABLE_9, region, "d_bar_in")
    printed = _by_region(TABLE_9, region, "k_prime")
    means = {name: _by_region(TABLE_2, region, column) for name, column in MEAN_COLUMNS.items()}
    k_prime = _run(np.concatenate((d_bar, -d_bar)), duration_factors=PALMER, **means).k_prime
    within, report = _compare("K'", k_prime, printed, MONTHS, 0.03)  # to be measured
    assert within, report


def test_check_9_table_9_north_dakota():
    """Check 9: the twelve cells of Table 9 for northwestern North Dakota, with the means of Table 20."""
    k_prime = []
    for *values, d_bar, _ in NORTH_DAKOTA.values():
        means = {name: np.full(12, value) for name, value in zip(MEAN_COLUMNS, values, strict=True)}
        k_prime.append(_run(np.repeat([d_bar, -d_bar], 12), duration_factors=PALMER, **means).k_prime[0])
    printed = np.array([cells[-1] for cells in NORTH_DAKOTA.values()])
    assert tuple(NORTH_DAKOTA) == MONTHS
    within, report = _compare("K'", np.array(k_prime), printed, list(NORTH_DAKOTA), 0.03)  # to be measured
    assert within, report


@pytest.mark.parametrize(("region", "base"), [("western_kansas", (1887, 1957)), ("central_iowa", (1931, 1957))])
def test_check_10_mean_absolute_departure(region, base):
    """Check 10 (palmer-1965, Tables 5 and 6): D-bar of each calendar month over the base years of the footnote.

    Every month is held to half a unit of the last printed decimal. The one printed cell that fails it, November
    1931 in Table 6, is replaced through ``CORRECTED``.
    """
    table = _by_label(DEPARTURES[region])
    start = FIRST_YEAR[region]
    calibration = (12 * (base[0] - start), 12 * (base[1] - start) + 11)
    result = _run(_departures_as_used(region), calibration=calibration, duration_factors=PALMER, **UNIT_MEANS)
    d_bar = 3.8 / 10 ** ((result.k_prime - 0.5) / 1.5)  # Eq. 1 solved for D-bar
    printed = table["mean_abs_d"]  # the last row beneath the table
    if region == "western_kansas":
        assert printed[6] == 1.52  # OC-32, July: the footer of Table 5, not the 1.56 of Table 9
        # OC-32, May: the 71 entries sum to 47.63 and 47.57, which is the printed 1.34. The printed positive total,
        # 46.63, is 1.00 less than its own column, and the 1.33 came from that total.
        assert printed[4] == 1.34
        assert abs((table["sum_plus"][4] + table["sum_minus"][4]) / 71 - d_bar[4]) > 0.005
    within, report = _compare("D-bar", d_bar, printed, MONTHS, 0.005)
    assert within, report


# ---------------------------------------------------------------------------------------------------------------
# Steps 4 to 9: duration factors
# ---------------------------------------------------------------------------------------------------------------


def test_checks_1_and_2_palmer_line_gives_palmer_factors():
    """Checks 1 and 2 (wells-2004, p. 2342, Eqs. 19-20; palmer-1965, p. 21): sums on Palmer's line give 0.897, 1/3."""
    result = selfcal.self_calibrated_palmer(**_location(_block(-12.0, -1.236, 48) + _block(12.0, 1.0, 48)))
    factors = result.duration_factors
    assert FLAG.FEWER_LENGTHS not in result.status
    assert factors.p_dry == pytest.approx(0.897, abs=1e-9)
    assert factors.q_dry == pytest.approx(1 / 3, abs=1e-9)
    assert factors.p_wet == pytest.approx(11 / 12, abs=1e-9)  # m = 1, b = 11, C = +4
    assert factors.q_wet == pytest.approx(1 / 3, abs=1e-9)
    slope = (1.0 - factors.p_dry) * -4.0 / factors.q_dry  # Eqs. 19-20 solved for m and b
    intercept = factors.p_dry * -4.0 / factors.q_dry
    assert slope == pytest.approx(-1.236, abs=1e-6)
    assert intercept == pytest.approx(-10.764, abs=1e-6)
    assert slope + intercept == pytest.approx(-12.0, abs=1e-6)  # t = 1
    assert 48 * slope + intercept == pytest.approx(-70.1, abs=0.05)  # t = 48
    assert 12 * slope + intercept == pytest.approx(-25.60, abs=0.005)  # t = 12 at X = -4.0 (p. 23)


def test_lower_intercept_gives_larger_p_and_smaller_q():
    """Stated property of Section 6 (wells-2004, p. 2343), for dry conditions."""
    wet = _block(12.0, 1.0, 48)
    original = selfcal.self_calibrated_palmer(**_location(_block(-12.0, -1.236, 48) + wet)).duration_factors
    lowered = selfcal.self_calibrated_palmer(**_location(_block(-14.0, -1.236, 48) + wet)).duration_factors
    assert lowered.p_dry == pytest.approx(1.0 - 1.236 / 14.0, abs=1e-9)
    assert lowered.q_dry == pytest.approx(4.0 / 14.0, abs=1e-9)
    assert lowered.p_dry > original.p_dry
    assert lowered.q_dry < original.q_dry


def test_correlation_screen_discards_the_longest_intervals():
    """Step 6, OC-07: the three longest dry points break the correlation and are dropped, as at Sidney (check 14)."""
    z_first = [17.0] + [5.0] * 59 + _block(-12.0, -1.236, 30) + [5.0] * 66
    factors = selfcal.self_calibrated_palmer(**_location(z_first)).duration_factors
    assert factors.p_dry == pytest.approx(0.897, abs=1e-9)  # the line of the seven shortest lengths
    assert factors.q_dry == pytest.approx(1 / 3, abs=1e-9)
    assert factors.p_wet == pytest.approx(12 / 17, abs=1e-9)  # all ten wet points: m = 5, b = 12
    assert factors.q_wet == pytest.approx(4 / 17, abs=1e-9)


def test_duration_factors_against_a_reference(location):
    """Steps 3 to 9, OC-06, OC-08, OC-34, OC-35 on a synthetic record."""
    d, result = location
    z_first = d * result.k_prime[np.arange(d.size) % 12]
    factors = result.duration_factors
    np.testing.assert_allclose(factors[:2], _reference_factors(z_first, -1.0), rtol=1e-8)
    np.testing.assert_allclose(factors[2:], _reference_factors(z_first, 1.0), rtol=1e-8)
    assert 0.0 < factors.p_dry < 1.0  # OC-09 test 5
    assert 0.0 < factors.p_wet < 1.0  # OC-09 test 5
    assert factors.q_dry > 0.0
    assert factors.q_wet > 0.0


def test_fewer_lengths():
    """OC-09 test 1: a record of 36 months supplies eight of the ten lengths. The flag is for calculated factors."""
    arguments = _location(_block(-12.0, -1.236, 18) + _block(12.0, 1.0, 18))
    result = selfcal.self_calibrated_palmer(**arguments)
    assert FLAG.FEWER_LENGTHS in result.status
    assert result.duration_factors.p_dry == pytest.approx(0.897, abs=1e-9)
    assert result.duration_factors.p_wet == pytest.approx(11 / 12, abs=1e-9)
    assert np.isfinite(result.x).all()
    supplied = selfcal.self_calibrated_palmer(**arguments, duration_factors=PALMER)
    assert FLAG.FEWER_LENGTHS not in supplied.status
    assert np.isfinite(supplied.x).all()


def test_too_short():
    """OC-09 test 2, OC-38: without a run of 12 months the location fails, also when the factors are supplied."""
    d = _departures(3, years=1)
    for failed in (_run(d[:11]), _run(d[:11], duration_factors=PALMER)):
        assert failed.status == FLAG.TOO_SHORT
        assert np.isnan(failed.x).all()
        assert np.isnan(failed.k_prime).all()
        assert np.isnan(failed.duration_factors).all()
    supplied = _run(d, duration_factors=PALMER)  # twelve months supply four lengths
    assert FLAG.TOO_SHORT not in supplied.status
    assert np.isfinite(supplied.x).all()


@pytest.mark.parametrize(("sign", "flag"), [(1.0, FLAG.FACTORS_BORROWED_DRY), (-1.0, FLAG.FACTORS_BORROWED_WET)])
def test_factors_borrowed_from_the_other_side(sign, flag):
    """OC-09 tests 3 and 6: a side whose slope has the wrong sign takes the pair of the other side."""
    result = selfcal.self_calibrated_palmer(**_location(sign * np.array([17.0] + [5.0] * 95)))
    assert result.status & (FLAG.FACTORS_BORROWED_DRY | FLAG.FACTORS_BORROWED_WET) == flag
    np.testing.assert_allclose(result.duration_factors, [12 / 17, 4 / 17, 12 / 17, 4 / 17], rtol=0, atol=1e-9)
    assert np.isfinite(result.x).all()


def test_no_duration_factors():
    """OC-09 test 6: both slopes have the wrong sign (0.1 per month away from each lone extreme month)."""
    z_first = [-0.1] * 48 + [10.0] + [-0.1] * 48 + [0.1] * 48 + [-10.0] + [0.1] * 58
    result = selfcal.self_calibrated_palmer(**_location(z_first, kappa=0.01))
    assert result.status == FLAG.NO_DURATION_FACTORS
    assert np.isnan(result.x).all()
    assert np.isnan(result.z).all()
    assert (result.severity_class == -1).all()
    assert np.isnan(result.duration_factors).all()
    assert math.isnan(result.percentile_low)


def test_no_duration_factors_when_the_computed_p_is_one():
    """OC-09 tests 5 and 6: a wet p that is computed as exactly 1.0 is degenerate, and the dry slope is positive.

    K' is 1.37 in January (D-bar = 1) and 27.1 in December (D-bar = 2**-57). The months between have no K' and
    a Z' of zero. Z'(December) is 0.85 of a unit in the last place of Z'(January), so the wettest sums are
    Z'(January) for 3, 6 and 9 months and one such unit more for 12. Then m is a tenth of the unit, b' is
    Z'(January), and 1 - m / (m + b') is 1.0 in double precision. The driest sums are 0, 0, 0 and the year's sum.
    """
    result = _run(np.array([1.0] + [0.0] * 10 + [2.0**-57]), **UNIT_MEANS)
    assert result.status == FLAG.NO_DURATION_FACTORS
    assert np.isnan(result.x).all()
    assert np.isnan(result.z).all()
    assert (result.severity_class == -1).all()
    assert np.isnan(result.duration_factors).all()


def test_factors_borrowed_when_the_computed_p_is_one():
    """OC-09 tests 5 and 6: the wet side of the test above, beside a dry side that is usable.

    K' is k = 1.37 from January to May (D-bar = 1) and 27.1 in June (D-bar = 2**-57). Z' is -2k in four months,
    then -k, then 0.85 of a unit in the last place of k, then ten zeros, then k. The wettest sums are k, k, k and
    k plus one such unit, so the wet p is 1.0 as above. The driest sums are -6k, -9k, -9k and -9k, which give
    m = -13.5k / 45 = -0.3k, b' = -9k - 6m = -7.2k, p = 1 - 0.3 / 7.5 = 0.96 and q = 4 / 7.5k = 8 / 15k.
    """
    result = _run(np.array([-2.0] * 4 + [-1.0, 2.0**-57] + [0.0] * 10 + [1.0]), **UNIT_MEANS)
    k = 1.5 * math.log10(3.8) + 0.5
    q = 8 / (15 * k)
    np.testing.assert_allclose(result.k_prime[:5], k, rtol=1e-12)
    assert 0.5 < result.k_prime[5] * 2.0**-57 / math.ulp(k) < 1.5  # Z' of June adds one unit to k, not 0 or 2
    assert result.status & (FLAG.FACTORS_BORROWED_DRY | FLAG.FACTORS_BORROWED_WET) == FLAG.FACTORS_BORROWED_WET
    np.testing.assert_allclose(result.duration_factors, [0.96, q, 0.96, q], rtol=0, atol=1e-9)
    assert np.isfinite(result.x).all()


def test_factors_borrowed_when_the_computed_q_is_infinite():
    """OC-09 tests 5 and 6: a wet q that overflows is degenerate, and the wet side takes the pair of the dry side.

    The wet sums are (11 + t) u with u = 2**-1040, a line of m = u and b' = 11u. Then p = 11/12, and q = 4 / 12u
    is 2**1040 / 3, beyond the largest double. The dry sums are on Palmer's line, as in checks 1 and 2.
    """
    u = 2.0**-1040
    result = selfcal.self_calibrated_palmer(**_location(_block(-12.0, -1.236, 48) + _block(12.0 * u, u, 48)))
    assert result.status & (FLAG.FACTORS_BORROWED_DRY | FLAG.FACTORS_BORROWED_WET) == FLAG.FACTORS_BORROWED_WET
    np.testing.assert_allclose(result.duration_factors, [0.897, 1 / 3, 0.897, 1 / 3], rtol=0, atol=1e-9)
    assert np.isfinite(result.x).all()


# ---------------------------------------------------------------------------------------------------------------
# Steps 11 to 14 and the rules of Section 5.1 for the whole calculation
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def location():
    d = _departures(11, years=100)
    return d, _run(d)


def test_synthetic_record_raises_no_flag(location):
    assert location[1].status == FLAG(0)
    assert isinstance(location[1].status, FLAG)  # OC-39


def test_percentiles_of_the_first_pass(location):
    """Step 11, OC-23, OC-24: ranks n f + 0.5 of the first-pass index, interpolated."""
    d, result = location
    first_pass = _index(d * result.k_prime[np.arange(d.size) % 12], result.duration_factors).x
    ordered = np.sort(first_pass)  # 1200 values: ranks 24.5 and 1176.5
    assert result.percentile_low == pytest.approx((ordered[23] + ordered[24]) / 2, rel=1e-12)
    assert result.percentile_high == pytest.approx((ordered[1175] + ordered[1176]) / 2, rel=1e-12)


def test_percentile_method():
    """OC-23: clamped at both ends, midway when 0.02 n is whole, and symmetric."""
    ordered = np.arange(1.0, 101.0)
    assert selfcal._percentile(ordered=ordered, fraction=0.02) == pytest.approx(2.5)
    assert selfcal._percentile(ordered=ordered, fraction=0.98) == pytest.approx(98.5)
    assert selfcal._percentile(ordered=ordered[:25], fraction=0.02) == 1.0  # n <= 25: the minimum and the maximum
    assert selfcal._percentile(ordered=ordered[:25], fraction=0.98) == 25.0
    assert selfcal._percentile(ordered=ordered[:60], fraction=0.02) == pytest.approx(1.7)
    assert selfcal._percentile(ordered=-ordered[::-1], fraction=0.98) == pytest.approx(-2.5)


def test_recalibrated_anomaly(location):
    """Step 12 (wells-2004, p. 2339, Eq. 9): K' times -4.00 / pi_2 for d < 0 and 4.00 / pi_98 otherwise."""
    d, result = location
    k = result.k_prime[np.arange(d.size) % 12]
    ratio = np.where(d < 0.0, -4.0 / result.percentile_low, 4.0 / result.percentile_high)
    assert result.percentile_low <= -0.5
    assert result.percentile_high >= 0.5
    np.testing.assert_allclose(result.z, d * k * ratio, rtol=1e-12)


def test_final_pass_reuses_the_duration_factors(location):
    """Step 13, OC-10, OC-40: the outputs are Step 10 applied to the final anomaly with the factors of Step 9."""
    _, result = location
    final = _index(result.z, result.duration_factors)
    for name in final._fields:
        np.testing.assert_array_equal(getattr(result, name), getattr(final, name))


def test_recursion_runs_both_passes(location):
    """Steps 10 and 13: a supplied ``recursion`` is called once in each pass, and the result is the default one."""
    d, result = location
    calls = 0

    def counted(anomalies, *, duration_factors):
        nonlocal calls
        calls += 1
        return selfcal.index_from_anomalies(anomalies=anomalies, duration_factors=duration_factors)

    supplied = _run(d, recursion=counted)
    assert calls == 2
    for name, value in vars(result).items():
        np.testing.assert_array_equal(getattr(supplied, name), value)


def test_classification():
    """Step 14, OC-26: contiguous classes on the unrounded value, each closed at the limit nearer zero."""
    wet = {9.0: 10, 4.0: 10, 3.995: 9, 3.0: 9, 2.0: 8, 1.0: 7, 0.996: 6, 0.5: 6, 0.495: 5, 0.0: 5}
    dry = {-0.495: 5, -0.5: 4, -1.0: 3, -2.0: 2, -3.0: 1, -3.995: 1, -4.0: 0, -9.0: 0, math.nan: -1}
    classes = selfcal._classify(np.array([*wet, *dry]))
    assert classes.dtype == np.int8
    np.testing.assert_array_equal(classes, [*wet.values(), *dry.values()])


def test_classes_of_the_result(location):
    _, result = location
    np.testing.assert_array_equal(result.severity_class, selfcal._classify(result.x))
    assert result.severity_class.dtype == np.int8
    assert set(result.severity_class) == set(range(11))  # 100 years reach every class


def test_extreme_frequencies_over_a_population():
    """First stated property of Section 6, OC-30: about 2 percent in each tail, over a population of locations."""
    results = {seed: _run(_departures(seed, years=100)) for seed in range(100, 124)}
    dry = np.mean([np.mean(result.x <= -4.0) for result in results.values()])
    wet = np.mean([np.mean(result.x >= 4.0) for result in results.values()])
    largest, seed = max((np.abs(result.x).max(), number) for number, result in results.items())
    position = int(np.argmax(np.abs(results[seed].x)))
    shares = f"share at or below -4.00: {dry:.4f}, at or above 4.00: {wet:.4f}"
    extreme = f"largest |X| {largest:.3f} with seed {seed} at position {position}"
    print(shares, extreme, sep="; ")
    assert 0.01 <= dry <= 0.03, shares  # to be measured
    assert 0.01 <= wet <= 0.03, shares  # to be measured
    assert largest < 8.0, extreme  # to be measured: "close to -5 to 5"


def test_calibration_interval(location):
    """OC-02: the interval governs K' and the duration factors; the index is computed for every month."""
    d = location[0][:720]
    whole = _run(d)
    part = _run(d, calibration=(0, 359))
    alone = _run(d[:360])
    np.testing.assert_allclose(part.k_prime, alone.k_prime, rtol=1e-12)
    np.testing.assert_allclose(part.duration_factors, alone.duration_factors, rtol=1e-12)
    # months outside are returned
    assert np.isfinite(part.x).all()
    assert (part.severity_class >= 0).all()
    assert not np.allclose(part.x, whole.x)  # changing the calibration period changes the index (wells-2004, p. 2340)
    assert not np.allclose(part.k_prime, whole.k_prime)


def test_start_month_sets_the_calendar_month(location):
    """OC-36: the same series three calendar months later, with the means moved with it."""
    d = location[0][:600]
    means = {name: values + np.linspace(0.0, 1.0, 12) for name, values in MEANS.items()}
    january = _run(d, **means)
    april = _run(d, start_month=4, **{name: np.roll(values, 3) for name, values in means.items()})
    np.testing.assert_allclose(april.k_prime, np.roll(january.k_prime, 3), rtol=1e-12)
    np.testing.assert_allclose(april.x, january.x, rtol=1e-9, atol=1e-12)
    assert np.ptp(january.k_prime) > 0.01


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1])
def test_invalid_means(location, value):
    """OC-04 test 1."""
    loss = MEANS["mean_loss"].copy()
    loss[3] = value
    result = _run(location[0], mean_loss=loss)
    assert result.status == FLAG.INVALID_MEANS
    assert all(np.isnan(getattr(result, name)).all() for name in ("x", "x1", "x2", "x3", "probability", "z"))
    assert (result.severity_class == -1).all()
    assert result.severity_class.dtype == np.int8
    assert np.isnan(result.k_prime).all()
    assert np.isnan(result.duration_factors).all()
    assert math.isnan(result.percentile_low)
    assert math.isnan(result.percentile_high)


def test_kprime_undefined():
    """OC-04 test 2: a calendar month without departures in the interval has no K'; d = 0 gives Z = 0."""
    d = _departures(5, years=30)
    july = np.arange(6, 360, 12)
    d[july] = 0.0
    d[july[28]] = 0.7  # outside the calibration interval, and not zero: a missing month
    result = _run(d, calibration=(0, 299), duration_factors=PALMER)
    assert FLAG.KPRIME_UNDEFINED in result.status
    assert FLAG.HAS_GAPS in result.status
    assert np.isnan(result.k_prime[6])
    assert np.isfinite(np.delete(result.k_prime, 6)).all()
    quiet = np.delete(july, 28)
    assert (result.z[quiet] == 0.0).all()
    assert np.isfinite(result.x[quiet]).all()
    assert np.isnan(result.x[july[28]])
    assert np.isnan(result.z[july[28]])
    assert result.severity_class[july[28]] == -1
    assert np.isfinite(np.delete(result.x, july[28])).all()


def test_kprime_undefined_without_supply():
    """OC-04 test 2: P + L = 0 leaves K' undefined, and a month with d != 0 is then missing."""
    means = {**MEANS, "mean_precip": MEANS["mean_precip"].copy(), "mean_loss": MEANS["mean_loss"].copy()}
    means["mean_precip"][0] = means["mean_loss"][0] = 0.0
    d = _departures(6, years=30)
    d[:120:12] = 0.0  # ten Januaries with d = 0 are not missing, so the record has a run of 12 months (OC-09 test 2)
    result = _run(d, duration_factors=PALMER, **means)
    assert FLAG.KPRIME_UNDEFINED in result.status
    assert FLAG.HAS_GAPS in result.status
    assert np.isnan(result.k_prime[0])
    assert np.isnan(result.x[120::12]).all()
    assert (result.z[:120:12] == 0.0).all()
    assert np.isfinite(result.x[:120]).all()
    assert np.isfinite(result.x.reshape(-1, 12)[:, 1:]).all()


def test_kprime_nonpositive():
    """OC-04 test 3: a D-bar of 60 inches gives a negative K'."""
    d = _departures(7, years=30)
    d[::12] = 60.0 * np.sign(d[::12])
    result = _run(d)
    assert result.status == FLAG.KPRIME_NONPOSITIVE
    assert np.isnan(result.x).all()
    assert np.isnan(result.k_prime).all()


@pytest.mark.parametrize("value", [math.nan, 0.0])
def test_no_departures(value):
    """OC-04 test 4: no calendar month has a K'."""
    result = _run(np.full(48, value))
    assert result.status == FLAG.NO_DEPARTURES
    assert np.isnan(result.x).all()
    assert (result.severity_class == -1).all()


@pytest.mark.parametrize(
    ("sign", "flag", "other"),
    [
        (1.0, FLAG.NO_RECALIBRATION_DRY, FLAG.NO_RECALIBRATION_WET),
        (-1.0, FLAG.NO_RECALIBRATION_WET, FLAG.NO_RECALIBRATION_DRY),
    ],
)
def test_no_recalibration(sign, flag, other):
    """OC-25: a percentile inside the normal class leaves K = K' on that side."""
    d = sign * np.abs(_departures(8, years=30))
    d[5] = -0.01 * sign
    result = _run(d, duration_factors=PALMER)
    assert flag in result.status
    assert other not in result.status
    limit = result.percentile_low if sign > 0 else result.percentile_high
    assert sign * limit > -0.5
    assert result.z[5] == pytest.approx(d[5] * result.k_prime[5], rel=1e-12)
    applied = 4.0 / (result.percentile_high if sign > 0 else -result.percentile_low)
    assert result.z[17] == pytest.approx(d[17] * result.k_prime[5] * applied, rel=1e-12)
    assert applied <= 8.0


@pytest.mark.parametrize(
    ("sign", "flag", "other"),
    [
        (-1.0, FLAG.NO_RECALIBRATION_DRY, FLAG.NO_RECALIBRATION_WET),
        (1.0, FLAG.NO_RECALIBRATION_WET, FLAG.NO_RECALIBRATION_DRY),
    ],
)
def test_no_recalibration_inside_the_floor(sign, flag, other):
    """OC-25: a percentile of the right sign and inside 0.50 leaves K = K'. A pure sign test would apply 4 / 0.3."""
    # With p = 0.5 and q = 1, each month of 1.5 in size establishes a spell (10.3), and the next month, of 0.3 and
    # the other sign, ends it (10.7(iii): W is 0.55 and Q is 0.25 in size). The first-pass index of every month is
    # therefore its own anomaly: 0.3 on the side of ``sign`` and 1.5 on the other.
    arguments = _location(-sign * np.tile([1.5, -0.3], 60), kappa=0.01)
    result = selfcal.self_calibrated_palmer(**arguments, duration_factors=HALVING)
    assert flag in result.status
    assert other not in result.status
    inside, beyond = sorted((result.percentile_low, result.percentile_high), key=abs)
    assert sign * inside == pytest.approx(0.3, rel=1e-9)  # the right sign, and smaller than 0.50
    assert sign * beyond == pytest.approx(-1.5, rel=1e-9)
    d = arguments["departures"]
    weak = sign * d > 0.0  # the months of the side that is not recalibrated
    np.testing.assert_allclose(result.z[weak], (d * result.k_prime[np.arange(d.size) % 12])[weak], rtol=1e-12)
    np.testing.assert_allclose(result.z[weak], sign * 0.3, rtol=1e-9)  # K = K'
    np.testing.assert_allclose(result.z[~weak], -sign * 4.0, rtol=1e-9)  # the other side: 1.5 times 4 / 1.5


def test_has_gaps():
    """OC-27: a missing month is NaN with the missing class, and the statistics skip it."""
    d = _departures(9, years=40)
    d[[100, 301]] = [math.nan, math.inf]
    result = _run(d)
    assert FLAG.HAS_GAPS in result.status
    assert np.isnan(result.x[[100, 301]]).all()
    assert np.isnan(result.z[[100, 301]]).all()
    assert (result.severity_class[[100, 301]] == -1).all()
    assert np.isfinite(np.delete(result.x, [100, 301])).all()
    np.testing.assert_array_equal(result.x[302:], _index(result.z[302:], result.duration_factors).x)


def test_short_calibration():
    """OC-38: fewer than 300 months in the calibration interval."""
    d = _departures(10, years=25)
    assert FLAG.SHORT_CALIBRATION not in _run(d, duration_factors=PALMER).status
    assert FLAG.SHORT_CALIBRATION in _run(d[:299], duration_factors=PALMER).status
    assert FLAG.SHORT_CALIBRATION in _run(d, calibration=(1, 299), duration_factors=PALMER).status


def test_inputs_are_not_modified(location):
    d = location[0].copy()
    d[40] = math.nan
    kept = d.copy()
    means = {name: values.copy() for name, values in MEANS.items()}
    _run(d, **means)
    np.testing.assert_array_equal(d, kept)
    for name, values in means.items():
        np.testing.assert_array_equal(values, MEANS[name])


@pytest.mark.parametrize(
    ("options", "received"),
    [
        ({"departures": np.zeros((2, 12))}, "(2, 12)"),
        ({"departures": np.array([])}, "(0,)"),
        ({"start_month": 0}, "received 0"),
        ({"start_month": 13}, "received 13"),
        ({"mean_runoff": np.zeros(11)}, "(11,)"),
        ({"mean_pet": np.zeros((12, 1))}, "(12, 1)"),
        ({"calibration": (5, 2)}, "(5, 2)"),
        ({"calibration": (0, 24)}, "(0, 24)"),
        ({"calibration": (-1, 5)}, "(-1, 5)"),
        ({"duration_factors": PALMER._replace(p_dry=1.0)}, "p_dry=1.0"),
        ({"duration_factors": PALMER._replace(p_wet=0.0)}, "p_wet=0.0"),
        ({"duration_factors": PALMER._replace(p_wet=math.nan)}, "p_wet=nan"),
        ({"duration_factors": PALMER._replace(q_dry=0.0)}, "q_dry=0.0"),
        ({"duration_factors": PALMER._replace(q_wet=-1.0)}, "q_wet=-1.0"),
        ({"duration_factors": PALMER._replace(q_wet=math.inf)}, "q_wet=inf"),
    ],
)
def test_caller_errors_state_the_received_value(options, received):
    arguments = {"departures": _departures(1, years=2), "start_month": 1, **MEANS, **options}
    with pytest.raises(ValueError, match=re.escape(received)):
        selfcal.self_calibrated_palmer(**arguments)
