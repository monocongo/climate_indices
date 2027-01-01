"""Compare ``pdsi()`` with nClimDiv on NCEI's own inputs (issue 1644).

The registered comparison (``../refimpl-31-palmer``) gives the library inputs that differ from the ones behind the
product: evapotranspiration from NCEI's 1998 heat-index constants, and a record that stops in December 2022. This
study removes both differences.

The rule, fixed and committed before the first run:

1. Constants: NCEI's ``soilconstdiv.`` (listed 2024-01-22), whole and unedited. No other constants are tried.
2. Potential evapotranspiration: the formula of NCEI's ``pdi_v2.f90``, with Gregorian leap years. It is stored
   without rounding, in its own file; ``tests/fixture/palmer/*/pet.npy`` is not changed.
3. Temperature, precipitation and the four indices come from the nClimDiv files stamped 2026-12-07. The record runs
   from January 1895 to November 2026. The calibration period is 1931-1990.
4. Three periods are reported: 1895-2022, as in the paper; the whole record; and the whole record without its last
   24 months.
5. The result is reported whatever it is.

It is post hoc. The constants were chosen after the difference on the old inputs was known, and the audit of
2026-12-23 had already compared the library with these same files. The evapotranspiration agrees with NCEI's by
construction, so this tests the water balance, the weighting and the recursion *given NCEI's inputs*.

NCEI's files are not in the repository: ``INPUTS`` holds their digests. ``--inputs`` names a directory that has them.

The record needs the recursion that ``scpdsi()`` used before #1765, so reproduce it at the ``v3.4.1`` tag.

usage:
    matched.py --inputs DIR [--results DIR] [--allow-dirty]
        writes RESULTS/matched.json, and the evapotranspiration to work/pe.npy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "refimpl-31-palmer"), str(ROOT / "scripts")]
import palmer_pdi_tools  # noqa: E402
import study  # noqa: E402
from study import _provenance, contract  # noqa: E402

RECORD = HERE / "results/matched.json"
# name -> (path under --inputs, SHA-256). Where each file came from: docs/research/reference-papers/sources/sources.yaml
INPUTS = {
    "tmpcdv": (
        "dl-nclimdiv-current-20261207/tmpcdv",
        "75957044bd7676bdb647159952e2d632b00a6548b069fa72eb64784cdedebf11",
    ),
    "pcpndv": (
        "dl-nclimdiv-current-20261207/pcpndv",
        "f8fb6e1026d12b9c7f0cf58f29adeb16107322f665b7b204fe2d039448a4f70b",
    ),
    "pdsidv": (
        "dl-nclimdiv-current-20261207/pdsidv",
        "231af2020a242f503b49459016d6e6300ba4cb35e69b827931bdc4751d4a8519",
    ),
    "phdidv": (
        "dl-nclimdiv-current-20261207/phdidv",
        "ebbb07f06c1a0cab28c2abd724ec3da3e5243a293a2c26690f220ae9448d4a8b",
    ),
    "pmdidv": (
        "dl-nclimdiv-current-20261207/pmdidv",
        "873dbac93b077ec1c842821cfa2ac50877be1b4adc6313b8cc66a5d5ac5b5d54",
    ),
    "zndxdv": (
        "dl-nclimdiv-current-20261207/zndxdv",
        "ad26da96451a563c5a6239d18a3b0f0685be65f8972d4c3978be86fa1333142a",
    ),
    "soil_2024": ("dl-v2data/soilconstdiv.", "3dfbb2759d6b7181bc395e475f481c96a4d6172d3bb4261c64c4183ea6a1190d"),
    # only for the attribution rows that keep the paper's evapotranspiration constants
    "soil_1998": ("dl-pdif/soilcnst.asc", "40fc3a55a0c91aa1f83ce753b45950b2dbebad7c2fb7d23c9e829416cae588c2"),
}
SOIL_1998_SKIP = 58  # rows of other series, whose ids collide with division ids (containers/palmer-ncei-pdi/run.sh)
INDEXES = ("pdsi", "phdi", "pmdi", "z")  # the order in which pdsi() returns them
PRODUCT = {"pdsi": ("pdsidv", "05"), "phdi": ("phdidv", "06"), "pmdi": ("pmdidv", "08"), "z": ("zndxdv", "07")}
FIXTURE_NAMES = {"pdsi": "pdsi", "phdi": "phdi", "pmdi": "pmdi", "z": "zindex"}
START, PAPER_MONTHS, TAIL = study.START_YEAR, study.MONTHS, 24
# Half of the last published decimal, with an allowance for the binary representation of a two-decimal value.
PUBLISHED = 0.0051
PUBLISHED_Z = 0.025  # for a recursion fed with Z rounded to two decimals

# pdi_v2.f90: monthly terms of the day length, and the days of each month
_PHI = np.array(
    [-0.3865982, -0.2316132, -0.0378180, 0.1715539, 0.3458803, 0.4308320,
     0.3916645, 0.2452467, 0.0535511, -0.15583436, -0.3340551, -0.4310691]
)  # fmt: skip
_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

Series = dict[str, np.ndarray]  # index name -> (division, month)


# --- inputs -----------------------------------------------------------------


def check_archive(archive: Path, inputs: Mapping[str, tuple[str, str]] = INPUTS) -> dict[str, Path]:
    """The path of each input, once its SHA-256 is the expected one."""
    paths = {}
    for name, (relative, expected) in inputs.items():
        path = archive / relative
        if not path.is_file():
            raise SystemExit(f"{path} is absent")
        if (actual := contract.sha256_file(path)) != expected:
            raise SystemExit(f"{path} has SHA-256 {actual}, expected {expected}")
        paths[name] = path
    return paths


def read_nclimdiv(path: Path, *, element: str, missing: float, divisions: Sequence[str]) -> np.ndarray:
    """One nClimDiv divisional file as ``(division, month)``, from January 1895 to its last month with data.

    Each line holds a division (4 characters), an element (2), a year (4) and twelve 7-column values. A value may be
    missing only after the last month, which must be the same month in every division.
    """
    wanted = set(divisions)
    rows: dict[str, dict[int, list[float]]] = {}
    for line in path.read_text().splitlines():
        if (division := line[:4]) not in wanted:
            continue
        if line[4:6] != element:
            raise SystemExit(f"{path}: element {line[4:6]}, expected {element}")
        rows.setdefault(division, {})[int(line[6:10])] = [float(line[10 + 7 * m : 17 + 7 * m]) for m in range(12)]
    if absent := sorted(wanted - rows.keys()):
        raise SystemExit(f"{path}: no rows for {', '.join(absent)}")
    last = max(max(years) for years in rows.values())
    if wrong := sorted(d for d, years in rows.items() if list(years) != list(range(START, last + 1))):
        raise SystemExit(f"{path}: the years of {', '.join(wrong)} do not run from {START} to {last}")
    values = np.array([[rows[d][year] for year in range(START, last + 1)] for d in divisions])
    values = values.reshape(len(divisions), -1)
    absent_months = np.isclose(values, missing)
    lengths = values.shape[1] - np.argmin(absent_months[:, ::-1], axis=1)
    if np.unique(lengths).size != 1:
        raise SystemExit(f"{path}: the divisions end in different months")
    if absent_months[:, : lengths[0]].any():
        raise SystemExit(f"{path}: a value is missing before the end of the record")
    trimmed: np.ndarray = values[:, : lengths[0]]
    return trimmed


def read_soil(path: Path, *, divisions: Sequence[str], skip: int = 0) -> np.ndarray:
    """``(division, 4)``: under-layer capacity, heat-index exponent B, heat index H, and -tan(latitude)."""
    rows = {
        f"{int(line[:5]):04d}": [float(line[5 + 8 * i : 13 + 8 * i]) for i in range(4)]
        for line in path.read_text().splitlines()[skip:]
    }
    if absent := sorted(set(divisions) - rows.keys()):
        raise SystemExit(f"{path}: no constants for {', '.join(absent)}")
    return np.array([rows[d] for d in divisions])


def fixture(name: str, divisions: Sequence[str]) -> np.ndarray:
    """One T1 fixture series, ``(division, month)``."""
    paths = [ROOT / "tests/fixture/palmer" / d / f"{name}.npy" for d in divisions]
    if name != "temps":
        return np.stack([np.load(path) for path in paths]).astype(np.float64)
    # a legacy object array that mixes floats with strings; parsed as containers/palmer-ncei-pdi/prep.py does
    return np.array([[float(str(v).split()[0]) for v in np.load(path, allow_pickle=True)] for path in paths])


# --- potential evapotranspiration -------------------------------------------


def potential_evapotranspiration(temperature: np.ndarray, soil: np.ndarray, *, julian_1900: bool = False) -> np.ndarray:
    """Monthly PE in inches from temperatures in degrees Fahrenheit, ``(division, month)`` from January 1895.

    The formula is that of NCEI's ``pdi_v2.f90`` in double precision, not rounded: zero up to 32 F, Thornthwaite's
    power law to 80 F, and a sine curve that needs no heat index from there. ``julian_1900`` gives February 1900 a
    29th day, as the public ``pdi.f`` does.
    """
    n_months = temperature.shape[1]
    month = np.arange(n_months) % 12
    year = START + np.arange(n_months) // 12
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0) | (julian_1900 & (year == 1900)))
    days = _DAYS[month] + ((month == 1) & leap)
    _, b, h, tangent = soil.T[:, :, np.newaxis]

    dum = _PHI[month] * tangent
    daylight = np.arctan(np.sqrt(1.0 - dum * dum) / dum)
    daylight = (np.where(daylight < 0, daylight + 3.141593, daylight) + 0.0157) / 1.57
    with np.errstate(invalid="ignore", divide="ignore"):
        power = np.exp(-3.863233 + b * 1.715598 - b * np.log(h) + b * np.log(temperature - 32.0))
    sine = np.sin(temperature / 57.3 - 0.166) - 0.76
    daily = np.where(temperature <= 32.0, 0.0, np.where(temperature >= 80.0, sine, power) * daylight)
    pe: np.ndarray = np.where(np.isnan(temperature), np.nan, daily * days)
    return pe


# --- the library ------------------------------------------------------------


def run_library(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: np.ndarray,
    *,
    calibration: tuple[int, int] = (study.CAL_FIRST, study.CAL_LAST),
) -> Series:
    """``pdsi()`` on ``(division, month)`` inputs, Python path, calibrated on 1931-1990 unless told otherwise."""
    from climate_indices.drought import palmer

    previous, palmer._native = palmer._native, None
    try:
        # one block of cells: the public function's (time, division, 1) layout
        results = palmer.pdsi(
            precips=precips.T[:, :, np.newaxis],
            pet=pet.T[:, :, np.newaxis],
            awc=awc[:, np.newaxis],
            data_start_year=START,
            calibration_year_initial=calibration[0],
            calibration_year_final=calibration[1],
            spatial_time_major=True,
        )
    finally:
        palmer._native = previous
    return {name: np.asarray(values)[:, :, 0].T for name, values in zip(INDEXES, results[:4], strict=True)}


def _pdi_rules(z: np.ndarray, module: Any = palmer_pdi_tools._palmer_pdi) -> np.ndarray:
    """PDSI from a Z series by the ``pdi.f`` recursion (or an edited copy of its module)."""
    pdi = palmer_pdi_tools.PdiDurationFactors.from_defaults()
    factors = module.PdiDurationFactors(pdi.wetm, pdi.wetb, pdi.drym, pdi.dryb)
    n_divisions, n_months = z.shape
    padded = np.full((n_divisions, -(-n_months // 12) * 12), np.nan)
    padded[:, :n_months] = z
    blocks = padded.T.reshape(-1, 12, n_divisions)
    result = module.calculate(blocks, factors, n_months=n_months).pdsi
    pdsi: np.ndarray = result.reshape(-1, n_divisions).T[:, :n_months]
    return pdsi


def _wells_rules(z: np.ndarray) -> np.ndarray:
    raise SystemExit("this study needs the scPDSI recursion that #1765 removed: run it at the v3.4.1 tag")


# --- measures ---------------------------------------------------------------


def _number(value: Any) -> float:
    return round(float(value), 6)


def difference(library: np.ndarray, published: np.ndarray) -> dict[str, float | int]:
    """How far two ``(division, month)`` series are apart, over the months where both have a value."""
    gap = np.abs(library - published)
    known = gap[np.isfinite(gap)]
    return {
        "months": int(known.size),
        "over_0.0051": int((known > PUBLISHED).sum()),
        # the allowance is for two-decimal series, whose gap of exactly 0.05 or 1 can be just above it in binary
        "over_0.05": int((known > 0.05 + 1e-9).sum()),
        "over_1": int((known > 1 + 1e-9).sum()),
        "max_abs": _number(known.max()),
        "median_abs": _number(np.median(known)),
        "median_division_mae": _number(np.median(np.nanmean(gap, axis=1))),
    }


def rounded_to_another_hundredth(library: np.ndarray, published: np.ndarray) -> int:
    """Months whose gap from the published two-decimal value is above 0.005 by more than 1e-9.

    Such a value rounds to another hundredth than the published one. One that is past the boundary by less than
    1e-9 is not counted.
    """
    gap = np.abs(library - published)
    return int((gap[np.isfinite(gap)] > 0.005 + 1e-9).sum())  # the allowance is for the binary form of 0.005


def same_category(library: np.ndarray, published: np.ndarray) -> dict[str, float]:
    """:func:`study.same_category`, to the six decimals of this record."""
    return {rule: _number(share) for rule, share in study.same_category(library, published).items()}


def by_period(library: Series, product: Series) -> dict[str, dict[str, Any]]:
    periods = {
        "1895-2022": slice(None, PAPER_MONTHS),
        "whole_record": slice(None),
        "without_last_24_months": slice(None, -TAIL),
    }
    out: dict[str, dict[str, Any]] = {}
    for period, months in periods.items():
        out[period] = {}
        for name in INDEXES:
            a, b = library[name][:, months], product[name][:, months]
            out[period][name] = difference(a, b)
            out[period][name]["rounded_to_another_hundredth"] = rounded_to_another_hundredth(a, b)
            if name != "z":  # the classes are the index's, not the anomaly's
                out[period][name]["same_category"] = same_category(a, b)
    return out


def at_the_end(library: Series, product: Series) -> dict[str, dict[str, int]]:
    """Where the months over ``PUBLISHED`` lie."""
    out = {}
    for name in INDEXES:
        over = np.abs(library[name] - product[name]) > PUBLISHED
        out[name] = {
            "months": int(over.sum()),
            "in_last_24_months": int(over[:, -TAIL:].sum()),
            "in_last_12_months": int(over[:, -12:].sum()),
            "divisions": int(over.any(axis=1).sum()),
        }
    return out


def published_z(z: np.ndarray, pdsi: np.ndarray) -> dict[str, Any]:
    """NCEI's published Z through both recursions, against NCEI's published PDSI. No input of ours is used."""
    errors = {"pdi": np.abs(_pdi_rules(z) - pdsi), "wells": np.abs(_wells_rules(z) - pdsi)}
    early = slice(None, -TAIL)
    apart = np.abs(_pdi_rules(z) - _wells_rules(z))[:, early] > PUBLISHED_Z

    def share(selected: np.ndarray) -> dict[str, float | int]:
        within = int((selected <= PUBLISHED_Z).sum())
        return {"months": int(selected.size), "within_0.025": within, "share": _number(within / selected.size)}

    return {
        rule: {
            "all_months": share(error),
            "before_last_24_months": share(error[:, early]),
            "before_last_24_months_where_the_rules_differ": share(error[:, early][apart]),
        }
        for rule, error in errors.items()
    }


def x2_at_establishment(z: np.ndarray, pdsi: np.ndarray, published: np.ndarray) -> dict[str, int]:
    """In the month X1 establishes a wet spell, X2 is set to zero (the library) or updated as in any other month."""
    updated = _pdi_rules(z, palmer_pdi_tools.build_pdi_variant(("C",)))[:, :PAPER_MONTHS]
    apart = np.abs(updated - pdsi) > 0.005
    return {
        "months": int(apart.sum()),
        "zero_matches": int((np.abs(pdsi - published)[apart] <= PUBLISHED).sum()),
        "updated_matches": int((np.abs(updated - published)[apart] <= PUBLISHED).sum()),
    }


def nearer_recursion(z: np.ndarray, pdsi: np.ndarray, published: np.ndarray) -> dict[str, float | int]:
    """Which recursion is nearer the product, in the months where the two disagree on one Z series."""
    wells = _wells_rules(z)[:, :PAPER_MONTHS]
    apart = np.abs(pdsi - wells) > palmer_pdi_tools.DISAGREE
    error_pdi, error_wells = np.abs(pdsi - published)[apart], np.abs(wells - published)[apart]
    return {
        "months": int(apart.sum()),
        "pdi_nearer": int((error_pdi < error_wells).sum()),
        "wells_nearer": int((error_wells < error_pdi).sum()),
        "pdi_nearer_share": _number(np.mean(error_pdi < error_wells)),
        "pdi_matches": int((error_pdi <= PUBLISHED).sum()),
        "wells_matches": int((error_wells <= PUBLISHED).sum()),
    }


def attribution(
    temperature: np.ndarray, precips: np.ndarray, soils: dict[int, np.ndarray], awc: np.ndarray, target: np.ndarray
) -> dict[str, dict[str, Any]]:
    """PDSI against the product of the paper, 1895-2022, as the inputs change one at a time and then together.

    The 1998 constants go with the leap-year rule of the program that used them, so the rows with the old constants
    keep the evapotranspiration of the paper's ``pet.npy``.
    """
    divisions = study.all_divisions()
    old_t, old_p = fixture("temps", divisions), fixture("precips", divisions)

    def pe(t: np.ndarray, constants: int) -> np.ndarray:
        return potential_evapotranspiration(t, soils[constants], julian_1900=constants == 1998)

    def extended(old: np.ndarray, new: np.ndarray) -> np.ndarray:
        return np.concatenate([old, new[:, PAPER_MONTHS:]], axis=1)

    new_t, new_p = temperature, precips
    to_2022, to_2023, to_2024 = (slice(None, PAPER_MONTHS + 12 * years) for years in (0, 1, 2))
    cases = {
        "paper": (old_p, fixture("pet", divisions)),
        "constants": (old_p, pe(old_t, 2024)),
        "revisions": (new_p[:, to_2022], pe(new_t, 1998)[:, to_2022]),
        "revisions_and_length": (new_p, pe(new_t, 1998)),
        "constants_and_revisions": (new_p[:, to_2022], pe(new_t, 2024)[:, to_2022]),
        "constants_and_length": (extended(old_p, new_p), pe(extended(old_t, new_t), 2024)),
        "constants_and_revisions_to_2023": (new_p[:, to_2023], pe(new_t, 2024)[:, to_2023]),
        "constants_and_revisions_to_2024": (new_p[:, to_2024], pe(new_t, 2024)[:, to_2024]),
        "constants_revisions_and_length": (new_p, pe(new_t, 2024)),
    }
    out = {}
    for name, (p, potential) in cases.items():
        pdsi = run_library(p, potential, awc)["pdsi"][:, :PAPER_MONTHS]
        gap = np.abs(pdsi - target)
        out[name] = {
            **difference(pdsi, target),
            "within_0.05": _number(np.mean(gap <= 0.05)),
            "over_0.05_before_2021": int((gap[:, :-TAIL] > 0.05).sum()),
        }
    return out


# --- the run ----------------------------------------------------------------


def load_archive(archive: Path) -> tuple[np.ndarray, np.ndarray, Series, dict[int, np.ndarray]]:
    """Temperature, precipitation, the four published indices and both constants files, checked against each other."""
    paths = check_archive(archive)
    divisions = study.all_divisions()
    temperature = read_nclimdiv(paths["tmpcdv"], element="02", missing=-99.90, divisions=divisions)
    precips = read_nclimdiv(paths["pcpndv"], element="01", missing=-9.99, divisions=divisions)
    product = {
        name: read_nclimdiv(paths[file], element=element, missing=-99.99, divisions=divisions)
        for name, (file, element) in PRODUCT.items()
    }
    if len(shapes := {a.shape for a in (temperature, precips, *product.values())}) != 1:
        raise SystemExit(f"the files do not cover the same months: {sorted(shapes)}")
    soils = {
        1998: read_soil(paths["soil_1998"], divisions=divisions, skip=SOIL_1998_SKIP),
        2024: read_soil(paths["soil_2024"], divisions=divisions),
    }
    capacities = json.loads((ROOT / "tests/fixture/palmer_awc.json").read_text())
    if not np.allclose(soils[2024][:, 0] + 1.0, [capacities[d] for d in divisions], rtol=0, atol=1e-3):
        raise SystemExit("the capacities of soilconstdiv. are not those of tests/fixture/palmer_awc.json")
    check_archive(archive)  # the readers open the files again, so no file may have changed since the first check
    return temperature, precips, product, soils


def study_document(archive: Path, *, work: Path) -> dict[str, Any]:
    divisions = study.all_divisions()
    temperature, precips, product, soils = load_archive(archive)
    awc = soils[2024][:, 0] + 1.0

    pet = potential_evapotranspiration(temperature, soils[2024])
    work.mkdir(parents=True, exist_ok=True)
    np.save(stored_pet := io.BytesIO(), pet)
    (work / "pe.npy").write_bytes(stored_pet.getvalue())

    library = run_library(precips, pet, awc)
    if not np.array_equal(_pdi_rules(library["z"]), library["pdsi"]):
        raise SystemExit("the recursion does not give pdsi() back from its own Z")
    # the paper's product: the same series in the files stamped 2026-07-07, as the repository stores them
    stored = {
        name: np.round(np.load(ROOT / f"tests/fixture/nclimdiv/{file}.npy").astype(np.float64), 2)
        for name, file in FIXTURE_NAMES.items()
    }
    to_2022 = slice(None, PAPER_MONTHS)
    pdsi, target = library["pdsi"][:, to_2022], product["pdsi"][:, to_2022]
    old_pet, rebuilt = (
        fixture("pet", divisions),
        potential_evapotranspiration(fixture("temps", divisions), soils[1998], julian_1900=True),
    )
    last = temperature.shape[1] - 1
    return {
        "schema_version": 1,
        "inputs": {name: {"path": relative, "sha256": digest} for name, (relative, digest) in INPUTS.items()},
        "record": {
            "divisions": len(divisions),
            "first_month": f"{START}-01",
            "last_month": f"{START + last // 12}-{last % 12 + 1:02d}",
            "division_months": int(temperature.size),
            "calibration_years": [study.CAL_FIRST, study.CAL_LAST],
        },
        "backend": "python",
        "pe": {
            "sha256": hashlib.sha256(stored_pet.getvalue()).hexdigest(),  # of this run, if another one shares work/
            "note": "last-bit differences between math libraries can change this digest on another platform",
        },
        "matched": by_period(library, product),
        "over_published_precision": at_the_end(library, product),
        "attribution": attribution(temperature, precips, soils, awc, stored["pdsi"]),
        "published_z": published_z(stored["z"], stored["pdsi"]),
        "x2_at_establishment": x2_at_establishment(library["z"], pdsi, target),
        "nearer_recursion": nearer_recursion(library["z"], pdsi, target),
        "files_against_fixtures": {
            **{
                f"{name}_months_changed": int((np.abs(product[name][:, to_2022] - stored[name]) > 1e-6).sum())
                for name in INDEXES
            },
            "temperature_months_changed": int(
                (np.abs(temperature[:, to_2022] - fixture("temps", divisions)) > 1e-6).sum()
            ),
            "precipitation_months_changed": int(
                (np.abs(precips[:, to_2022] - fixture("precips", divisions)) > 1e-6).sum()
            ),
            "pet_max_abs_from_1998_constants": _number(np.abs(old_pet - rebuilt).max()),
        },
    }


def write_records(documents: Mapping[Path, Callable[[], dict[str, Any]]], *, allow_dirty: bool) -> None:
    """Write each document with one environment, from a clean checkout that does not change during the run."""
    started_at = _provenance.snapshot(ROOT)
    environment = _provenance.environment(ROOT)
    if environment["git_dirty"] and not allow_dirty:
        raise SystemExit("the checkout has uncommitted files; commit them first, or pass --allow-dirty")
    contents = {path: document() for path, document in documents.items()}
    study._require_unchanged(started_at)
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        contract.write_json(path, {**content, "environment": environment})
    for path in contents:  # only when all are written: a caller may remove them after a failure
        print(f"wrote {path}")


def write_record(path: Path, document: Callable[[], dict[str, Any]], *, allow_dirty: bool) -> None:
    """``write_records`` for one document."""
    write_records({path: document}, allow_dirty=allow_dirty)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare pdsi() with nClimDiv on NCEI's own inputs.")
    parser.add_argument("--inputs", type=contract.path_arg, required=True, help="directory that has NCEI's files")
    parser.add_argument("--results", type=contract.path_arg, default=RECORD.parent)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    write_record(
        arguments.results / RECORD.name,
        lambda: study_document(arguments.inputs, work=HERE / "work"),
        allow_dirty=arguments.allow_dirty,
    )


if __name__ == "__main__":
    main()
