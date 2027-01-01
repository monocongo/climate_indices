"""Where the largest PDSI difference between ``JonKing93/pdsi`` and the library comes from (issue 2050, post hoc).

The largest difference of the registered pair is one month of one division. This finds it in the arrays of the v3.4.1
rerun, checks the division's units, missing values and soil balance, names the first month and stage at which the two
calculations part, and splits the month's climatically appropriate (CAFEC) precipitation into its four terms. It then
runs the division again with the package's loss kept from going below zero, the edit that ``variants.py`` makes.

Two calculations part where they differ by more than 0.005 in a monthly value, half of the last decimal that NCEI
publishes, or by more than 0.0005 in a coefficient: on 11 inches, the largest soil capacity of the divisions, that is
about 0.005 inches. The maintainer approved both limits before this ran. The counts over 1e-6, the protocol's limit for
equivalent values, are beside them.

usage:
    largest.py --work DIR [--results DIR] [--allow-dirty]
        DIR is the work directory of the v3.4.1 rerun (see ``../refimpl-31-palmer/rebuilt.py``). Needs git, docker and
        the network for the upstream clone. Writes RESULTS/largest-difference-v3.4.1.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog

HERE = Path(__file__).resolve().parent
SIBLINGS = ("palmer-jonking93-variants", "palmer-matched-inputs", "refimpl-31-palmer", "palmer-recursion-categories")
sys.path[:0] = [str(HERE.parent / name) for name in SIBLINGS]
import matched  # noqa: E402
import rebuilt  # noqa: E402
import variants  # noqa: E402
from categories import month_name  # noqa: E402
from matched import contract, study  # noqa: E402

NAME = "largest-difference-v3.4.1.json"
STORED = HERE / "results/variants-v3.4.1.json"
MONTHLY_LIMIT, COEFFICIENT_LIMIT, EQUIVALENT = 0.005, 0.0005, 1e-6
COEFFICIENTS = ("alpha", "beta", "gamma", "delta", "trat", "kprime", "k")
# the registered order of the stages (study.STAGES), over those that the package's driver writes
ORDER = ("pr", "pro", "pl", "alpha", "beta", "gamma", "delta", "trat", "d", "kprime", "k", "z", "pdsi", "pmdi")
CALIBRATION = slice((study.CAL_FIRST - study.START_YEAR) * 12, (study.CAL_LAST + 1 - study.START_YEAR) * 12)
BALANCE = ("loss", "ploss", "et", "r", "pr", "ro", "pro")  # the columns of soil_balance.m


def number(value: Any) -> float:
    return round(float(value), 6) + 0.0  # no negative zero


def parting(library: dict[str, np.ndarray], package: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Per stage of one division, in the registered order: the months over each limit, the first, and the largest gap."""
    rows = []
    for stage in ORDER:
        gap = np.abs(library[stage] - package[stage])
        coefficient = stage in COEFFICIENTS
        over = np.flatnonzero(gap > (COEFFICIENT_LIMIT if coefficient else MONTHLY_LIMIT))
        at = int(gap.argmax())
        row = {
            "stage": stage,
            "over_limit": len(over),
            "over_1e-6": int((gap > EQUIVALENT).sum()),
            "max_abs": number(gap.max()),
        }
        if coefficient:
            row |= {"calendar_months_over_limit": [int(m) + 1 for m in over], "largest_in_calendar_month": at + 1}
        else:
            row |= {
                "first_over_limit": month_name(int(over[0])) if len(over) else None,
                "last_over_limit": month_name(int(over[-1])) if len(over) else None,
                "largest_in": month_name(at),
            }
        rows.append(row)
    return rows


def first_parting(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The earliest month over the limit, and the monthly stages that are over it then, in the registered order."""
    months = [(row["first_over_limit"], row["stage"]) for row in rows if row.get("first_over_limit")]
    month = min(month for month, _ in months)
    return {"month": month, "stages": [stage for first, stage in months if first == month]}


def cafec_terms(stages: dict[str, np.ndarray], *, precip: float, pet: float, month: int) -> dict[str, float]:
    """The four terms of the month's CAFEC precipitation, inches, and the departure they leave."""
    m = month % 12
    terms = {
        "evapotranspiration": stages["alpha"][m] * pet,
        "recharge": stages["beta"][m] * stages["pr"][month],
        "runoff": stages["gamma"][m] * stages["pro"][month],
        "loss": -stages["delta"][m] * stages["pl"][month],
    }
    departure = precip - sum(terms.values())
    if abs(departure - stages["d"][month]) > EQUIVALENT:
        raise SystemExit(f"the terms give a departure of {departure}, the run has {stages['d'][month]}")
    return {name: number(value) for name, value in {**terms, "departure": departure}.items()}


def inputs(division: str, row: int, work: Path) -> dict[str, Any]:
    """Whether both calculations read the same inches, and whether a missing-value code is among them."""
    out: dict[str, Any] = {}
    for name, file in (("precips", "precip_in"), ("pet", "pet_in")):
        fixture = np.load(study.ROOT / f"tests/fixture/palmer/{division}/{name}.npy").astype(float)
        read = np.loadtxt(work / f"jonking93/data/{file}.txt", skiprows=row, max_rows=1)
        if not np.array_equal(fixture, read):
            raise SystemExit(f"division {division}: the two calculations did not read the same {name}")
        out[name] = {
            "unit": "inches",
            "same_in_both": True,
            "min": number(read.min()),
            "max": number(read.max()),
            "missing_or_negative": int((~(read >= 0)).sum()),  # the files' missing-value codes are negative
            "months_at_zero": int((read == 0).sum()),
        }
    capacity = json.loads((study.ROOT / "tests/fixture/palmer_awc.json").read_text())[division]
    if float(np.loadtxt(work / "jonking93/data/awc.txt")[row]) != capacity:
        raise SystemExit(f"division {division}: the two calculations did not read the same soil capacity")
    return {**out, "soil_capacity_inches": capacity}


def balance(path: Path, month: int) -> dict[str, Any]:
    """The calibration years' loss and potential loss in one calendar month, as the package averages them."""
    table = np.loadtxt(path)
    values = {name: table[month % 12 :: 12, i] for i, name in enumerate(BALANCE)}
    loss, potential = values["loss"], values["ploss"]
    return {
        "years": len(loss),
        "mean_loss": float(loss.mean()),
        "mean_potential_loss": float(potential.mean()),
        "delta": float(loss.mean() / potential.mean()) if potential.mean() else 0.0,
        "years_with_a_negative_loss": int((loss < 0).sum()),
        "years_with_a_potential_loss": int((potential > 0).sum()),
        "months_with_a_negative_loss_in_all_calendar_months": int((table[:, 0] < 0).sum()),
    }


def octave(directory: Path, *, source: str, data: str, image: str) -> Path:
    """``soil_balance.m`` on ``data`` with the published or the edited copy of the package."""
    out = directory / f"balance-{source}"
    variants.octave(HERE / "soil_balance.m", upstream=directory / source, data=directory / data, out=out, image=image)
    return out / "balance_1.txt"


def document(work: Path, scratch: Path) -> dict[str, Any]:
    arrays = rebuilt.accept(work)
    divisions = study.all_divisions()
    library, package = (study.load_run(name, work, divisions) for name in (study.LIBRARY_PDSI, "jonking93"))
    if library is None or package is None:
        raise SystemExit("a run is absent")
    gap = np.abs(library["pdsi"] - package["pdsi"])
    row, month = (int(i) for i in np.unravel_index(gap.argmax(), gap.shape))
    division = divisions[row]
    one = [{stage: run[stage][row] for stage in ORDER} for run in (library, package)]

    parted = parting(*one)

    # the two baselines: the package's own recursion, and the library's recursion on the package's Z
    stored = contract.read_json(STORED)["registered_inputs"]["as_published"]
    baselines = {
        name: matched.difference(pdsi, library["pdsi"])
        for name, pdsi in (("own_recursion", package["pdsi"]), ("library_recursion", matched._pdi_rules(package["z"])))
    }
    for name, found in baselines.items():
        for key in ("median_division_mae", "max_abs"):
            if abs(found[key] - stored[name][key]) > EQUIVALENT:
                raise SystemExit(f"{name}: {key} is {found[key]}, the stored value is {stored[name][key]}")

    checked = inputs(division, row, work)
    fixtures = {name: matched.fixture(name, [division]) for name in ("precips", "pet")}
    commit, image = variants.pins()
    variants.checkout(scratch, commit)
    variants.write_inputs(scratch / "data-division", **fixtures, awc=np.array([checked["soil_capacity_inches"]]))
    floored_pdsi, floored_z = (
        np.atleast_2d(x) for x in variants.run_octave(scratch, inputs="division", variant="loss_floored", image=image)
    )
    floored = {"own_recursion": floored_pdsi, "library_recursion": matched._pdi_rules(floored_z)}
    unfloored = {"own_recursion": package["pdsi"][[row]], "library_recursion": matched._pdi_rules(package["z"][[row]])}

    def against_library(pdsi: np.ndarray) -> dict[str, Any]:
        d = np.abs(pdsi[0] - library["pdsi"][row])
        return {
            "pdsi": number(pdsi[0, month]),
            "difference": number(d[month]),
            "largest_in_division": number(d.max()),
            "largest_in_division_month": month_name(int(d.argmax())),
        }

    precip, pet = (float(fixtures[name][0, month]) for name in ("precips", "pet"))
    return {
        "schema_version": 1,
        "post_hoc": True,
        "arrays": arrays,
        "upstream": {"repository": variants.UPSTREAM, "commit": commit, "image": image},
        "edit": [variants.LOSS, variants.FLOORED],
        "limits": {"monthly": MONTHLY_LIMIT, "coefficient": COEFFICIENT_LIMIT},
        "typical_difference": baselines,
        "largest": {
            "division": division,
            "month": month_name(month),
            "difference": number(gap[row, month]),
            **{
                name: {stage: number(run[stage][month]) for stage in ("z", "pdsi")}
                for name, run in zip(("library", "package"), one, strict=True)
            },
        },
        "inputs": checked,
        "first_parting": first_parting(parted),
        "parting": parted,
        "month": {
            "precipitation": number(precip),
            "potential_evapotranspiration": number(pet),
            "potential_loss": number(one[0]["pl"][month]),
            "delta": {"library": number(one[0]["delta"][month % 12]), "package": number(one[1]["delta"][month % 12])},
            "cafec_precipitation": {
                name: cafec_terms(run, precip=precip, pet=pet, month=month)
                for name, run in zip(("library", "package"), one, strict=True)
            },
        },
        "calibration_balance_in_that_calendar_month": {
            "library": {
                "mean_loss": float(library["tl"][row, CALIBRATION][month % 12 :: 12].mean()),
                "mean_potential_loss": float(library["pl"][row, CALIBRATION][month % 12 :: 12].mean()),
            },
            "package": balance(octave(scratch, source="upstream", data="data-division", image=image), month),
            "package_loss_floored": balance(
                octave(scratch, source="floored", data="data-division", image=image), month
            ),
        },
        "the_month_with_the_loss_floored": {name: against_library(x) for name, x in floored.items()},
        "the_month_as_published": {name: against_library(x) for name, x in unfloored.items()},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Trace the largest PDSI difference of JonKing93/pdsi.")
    parser.add_argument("--work", type=contract.path_arg, required=True)
    parser.add_argument("--results", type=contract.path_arg, default=HERE / "results")
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    with tempfile.TemporaryDirectory() as scratch:
        matched.write_record(
            arguments.results / NAME,
            lambda: document(arguments.work.resolve(), Path(scratch)),
            allow_dirty=arguments.allow_dirty,
        )


if __name__ == "__main__":
    main()
