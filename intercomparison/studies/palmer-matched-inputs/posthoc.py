"""Three post hoc additions to the comparison on NCEI's inputs (issue 2049).

1. Constants and calendar. The second row of the paper's inputs table changes the heat-index constants (1998 to 2024)
   and the length of February 1900 (29 days in ``pdi.f``, 28 in the calendar) together. Here each has its own row. The
   1998 rows use the registered evapotranspiration, ``tests/fixture/palmer/*/pet.npy``, and the row with 28 days scales
   its February 1900 by 28/29, so that the two rows differ in that month only. The 2024 rows use the formula. A fifth
   row, the 1998 constants through the formula, is a check: it shows what the formula does in place of the registered
   series, and between it and the 2024 row with 29 days only the constants change.
2. Latest months. Each month of the whole record in which PDSI or PHDI differs from the product by more than 0.05, with
   its Palmer class. A value on a class boundary belongs to the class farther from zero.
3. Extract. Division 0101 of the nClimDiv files, with its constants, for the companion notebook.

The rule and the results are in ``docs/research/reference-papers/palmer-matched-inputs.md``.

usage:
    posthoc.py --inputs DIR --results DIR
        --inputs has NCEI's files, as for matched.py. --results must be a new directory outside the checkout, which has
        to stay clean. A run that fails before it has written both records removes the directory it made.
        Writes posthoc-v3.4.1.json, constants-calendar-months-v3.4.1.npz, division-0101.csv and
        division-0101.provenance.json. Needs the package source of v3.4.1, newly extracted with ``git archive``, on
        PYTHONPATH (and so no ``-I``). It refuses a package whose Python source has another digest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import shutil
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import structlog

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "refimpl-46-pdi-fidelity")]
import matched  # noqa: E402
from fidelity import source_sha256  # noqa: E402
from matched import INDEXES, INPUTS, PAPER_MONTHS, START, contract, study  # noqa: E402

# the digest is that of results/fidelity-v3.4.1.json in ../refimpl-46-pdi-fidelity
LIBRARY = {
    "tag": "v3.4.1",
    "commit": "e27bcd9a876d152bc6275bd92c6f976d0b40edc4",
    "source_sha256": "32dc76c8284a5716671a69a81e10c50098b113460864a7893ca8ce8a7b2fae1f",
}
RECORD, MASKS = "posthoc-v3.4.1.json", "constants-calendar-months-v3.4.1.npz"
EXTRACT, EXTRACT_PROVENANCE = "division-0101.csv", "division-0101.provenance.json"
LIMIT = 0.05 + 1e-9  # the limit of "over_0.05" in matched.difference()
REGISTERED = "1998_29"  # constants and days of February 1900 of the registered comparison
FEBRUARY_1900 = (1900 - START) * 12 + 1
CLASS_EDGES = (0.5, 1.0, 2.0, 3.0, 4.0)
CLASSES = {
    "-5": "extreme drought", "-4": "severe drought", "-3": "moderate drought", "-2": "mild drought",
    "-1": "incipient drought", "0": "near normal", "1": "incipient wet spell", "2": "slightly wet",
    "3": "moderately wet", "4": "very wet", "5": "extremely wet",
}  # fmt: skip
DIVISION = "0101"
UNITS = {"temperature": "degrees Fahrenheit, monthly mean", "precipitation": "inches, monthly total"} | dict.fromkeys(
    INDEXES, "dimensionless, as published"
)
RETRIEVED = "2026-12-23"


def require_tagged_library() -> None:
    import climate_indices

    package = Path(climate_indices.__file__).resolve().parent
    if (digest := source_sha256(package)) != LIBRARY["source_sha256"]:
        raise SystemExit(f"{package} is not the source of {LIBRARY['tag']}: its digest is {digest}")


def month_name(index: int) -> str:
    return f"{START + index // 12}-{index % 12 + 1:02d}"


# --- constants and calendar -------------------------------------------------


def february_1900_of_28_days(pet: np.ndarray) -> np.ndarray:
    """``pet``, made with 29 days in February 1900, with that month scaled to 28."""
    changed = pet.copy()
    changed[:, FEBRUARY_1900] *= 28 / 29
    return changed


def crossings(over: np.ndarray, registered: np.ndarray) -> dict[str, int]:
    """Of two masks of months over the limit: those in both, in the registered one only, and in the other only."""
    return {
        "remaining": int((over & registered).sum()),
        "resolved": int((registered & ~over).sum()),
        "new": int((over & ~registered).sum()),
    }


def constants_and_calendar(
    soils: dict[int, np.ndarray], target: np.ndarray
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """PDSI on the registered temperature and precipitation against the product, 1895-2022, and the months over 0.05."""
    divisions = study.all_divisions()
    temperature, precips, pet = (matched.fixture(name, divisions) for name in ("temps", "precips", "pet"))

    def formula(constants: int, *, julian_1900: bool) -> np.ndarray:
        return matched.potential_evapotranspiration(temperature, soils[constants], julian_1900=julian_1900)

    cases = {
        REGISTERED: pet,
        "1998_28": february_1900_of_28_days(pet),
        "2024_29": formula(2024, julian_1900=True),
        "2024_28": formula(2024, julian_1900=False),
        "1998_29_formula": formula(1998, julian_1900=True),  # the check
    }
    awc = soils[2024][:, 0] + 1.0
    pdsi = {name: matched.run_library(precips, potential, awc)["pdsi"] for name, potential in cases.items()}
    masks = {name: np.abs(values - target) > LIMIT for name, values in pdsi.items()}
    rows = {
        name: {**matched.difference(values, target), **crossings(masks[name], masks[REGISTERED])}
        for name, values in pdsi.items()
    }
    return rows, masks


# --- the latest months ------------------------------------------------------


def palmer_class(values: np.ndarray) -> np.ndarray:
    """The key of each value in ``CLASSES``, as an integer. A boundary belongs to the class farther from zero.

    ``study.PDSI_EDGES`` puts a positive boundary in the class nearer to zero, so it is not used here.
    """
    classes: np.ndarray = (np.sign(values) * np.digitize(np.abs(values), CLASS_EDGES)).astype(int)
    return classes


def latest_months(library: np.ndarray, published: np.ndarray, *, divisions: Sequence[str]) -> dict[str, Any]:
    """The months over the limit, and how the library's class compares with the product's in them."""
    classes = {
        "as_computed": palmer_class(library),
        "after_rounding": palmer_class(np.round(library, 2)),
        "published": palmer_class(published),
    }
    over = np.abs(library - published) > LIMIT
    changes = {}
    for rule in ("as_computed", "after_rounding"):
        step = (classes[rule] - classes["published"])[over]
        changes[rule] = {
            "library_drier": int((step < 0).sum()),
            "library_wetter": int((step > 0).sum()),
            "same": int((step == 0).sum()),
        }
    return {
        "months": [
            {
                "division": divisions[row],
                "month": month_name(int(month)),
                "library": matched._number(library[row, month]),
                "published": matched._number(published[row, month]),
                "class": {name: int(values[row, month]) for name, values in classes.items()},
            }
            for row, month in np.argwhere(over)
        ],
        "class_changes": changes,
    }


# --- the documents ----------------------------------------------------------


def posthoc_document(archive: Path, *, results: Path) -> dict[str, Any]:
    divisions = study.all_divisions()
    temperature, precips, product, soils = matched.load_archive(archive)
    rows, masks = constants_and_calendar(soils, product["pdsi"][:, :PAPER_MONTHS])
    stored = io.BytesIO()
    np.savez_compressed(stored, divisions=np.array(divisions), **masks)
    (results / MASKS).write_bytes(stored.getvalue())

    pet = matched.potential_evapotranspiration(temperature, soils[2024])
    library = matched.run_library(precips, pet, soils[2024][:, 0] + 1.0)
    return {
        "schema_version": 1,
        "library": {**LIBRARY, "backend": "python"},
        "inputs": {name: {"path": relative, "sha256": digest} for name, (relative, digest) in INPUTS.items()},
        "constants_and_calendar": {
            "rows": rows,
            "months_over_0.05": {
                "file": MASKS,
                "sha256": hashlib.sha256(stored.getvalue()).hexdigest(),
                "first_month": month_name(0),
                "last_month": month_name(PAPER_MONTHS - 1),
            },
        },
        "latest_months": {
            "last_month": month_name(temperature.shape[1] - 1),
            "classes": CLASSES,
            **{name: latest_months(library[name], product[name], divisions=divisions) for name in ("pdsi", "phdi")},
        },
    }


def extract_document(archive: Path, *, results: Path) -> dict[str, Any]:
    """Write the series of one division as CSV, and return where they and its constants come from."""
    row = study.all_divisions().index(DIVISION)
    temperature, precips, product, soils = matched.load_archive(archive)
    series = {"temperature": temperature, "precipitation": precips, **{name: product[name] for name in INDEXES}}
    n_months = temperature.shape[1]
    lines = [",".join(("year", "month", *series))]
    for month in range(n_months):
        values = (f"{values[row, month]:.2f}" for values in series.values())
        lines.append(",".join((str(START + month // 12), str(month % 12 + 1), *values)))
    (results / EXTRACT).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    names = ("under_layer_capacity_inches", "heat_index_exponent_b", "heat_index_h", "minus_tangent_of_latitude")
    return {
        "schema_version": 1,
        "division": DIVISION,
        "file": EXTRACT,
        "sha256": contract.sha256_file(results / EXTRACT),
        "months": n_months,
        "first_month": month_name(0),
        "last_month": month_name(n_months - 1),
        "units": UNITS,
        "source": {
            "citation": "NOAA NCEI, nClimDiv monthly divisional files v1.0.0, stamped 2026-12-07",
            "doi": "10.7289/V5M32STR",
            "url": "https://www.ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/",
            "retrieved": RETRIEVED,
            "license": "US Government work, public domain",
            "sha256": {name: digest for name, (_, digest) in INPUTS.items() if not name.startswith("soil")},
        },
        "constants": {
            **dict(zip(names, map(float, soils[2024][row]), strict=True)),
            "note": "The available water capacity that pdsi() takes is the under layer's plus 1 inch for the surface.",
            "source": {
                "citation": "NOAA NCEI, soilconstdiv., dated 2024-01-22",
                "url": "https://web.archive.org/web/20250803222745id_/"
                "https://www.ncei.noaa.gov/pub/data/cirs/software/palmer/soilconstdiv.",
                "retrieved": RETRIEVED,
                "license": "NCEI states no licence for this file",
                "sha256": INPUTS["soil_2024"][1],
            },
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Post hoc additions to the comparison on NCEI's inputs.")
    parser.add_argument("--inputs", type=contract.path_arg, required=True, help="directory that has NCEI's files")
    parser.add_argument("--results", type=contract.path_arg, required=True, help="new directory outside the checkout")
    arguments = parser.parse_args(argv)
    if arguments.results.is_relative_to(matched.ROOT):
        raise SystemExit(f"{arguments.results} is inside the checkout, where a run could replace a stored record")
    require_tagged_library()
    try:  # a new directory has no earlier output to replace, and no second run can use it
        arguments.results.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"{arguments.results} exists; name a new directory") from None
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    documents = {RECORD: posthoc_document, EXTRACT_PROVENANCE: extract_document}
    try:
        matched.write_records(
            {
                arguments.results / name: partial(document, arguments.inputs, results=arguments.results)
                for name, document in documents.items()
            },
            allow_dirty=False,
        )
    except BaseException:  # also Ctrl-C and SystemExit: no series may stay without the record that describes it
        if not all((arguments.results / name).is_file() for name in documents):
            shutil.rmtree(arguments.results)
        raise


if __name__ == "__main__":
    main()
