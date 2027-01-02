"""The Octave driver of the registered comparison against ``pdsi()``, the package's own entry point (issue 2050, post hoc).

The comparison with ``JonKing93/pdsi`` does not call ``pdsi()``, which computes its own potential evapotranspiration
(PE) from temperature. Its driver ``jk_run_all.m`` repeats the steps of ``pdsi.m`` on the PE of the comparison. This
runs ``pdsi()`` on three divisions, gives the driver the PE that ``pdsi()`` returned, in inches, and compares the two.

``pdsi()`` does not return its coefficients. A copy of ``pdsi.m`` that differs only in its name and in one added output
gives them, and the run stops unless the copy returns the index, Z and PE of ``pdsi()`` bit for bit.

The divisions are 0101, which the registered recipe uses; the one of the largest difference (``largest.py``); and the
warmest, whose months above 26.5 degrees C take another branch of the package's PE. The latitude is the one that NCEI's
soil file implies. The maintainer approved the limits, 0.005 in Z and 0.0005 in a coefficient or K, before this ran.

usage:
    entry_point.py --work DIR [--results DIR] [--allow-dirty]
        DIR is the work directory of the v3.4.1 rerun (see ``../refimpl-31-palmer/rebuilt.py``). Needs git, docker and
        the network for the upstream clone. Reads RESULTS/largest-difference-v3.4.1.json, which ``largest.py`` writes.
        Writes RESULTS/entry-point-v3.4.1.json.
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
import largest  # noqa: E402
import matched  # noqa: E402
import rebuilt  # noqa: E402
import variants  # noqa: E402
from categories import month_name  # noqa: E402
from largest import COEFFICIENT_LIMIT, COEFFICIENTS, EQUIVALENT, MONTHLY_LIMIT, ORDER  # noqa: E402
from matched import contract, study  # noqa: E402

NAME = "entry-point-v3.4.1.json"
MM = 25.4
# the edit of pdsi.m: each text is in the file once
EDITS = (
    ("function[X, Xm, Z, PE] = pdsi(", "function[X, Xm, Z, PE, stages] = pdsi_stages("),
    (
        "Z = K .* D;",
        "Z = K .* D;\nstages = struct('alpha',alpha,'beta',beta,'gamma',gamma,'delta',delta,'w',w,'Kprime',Kprime,"
        "'K',K,'pr',pr,'pro',pro,'ploss',ploss,'D',D);",
    ),
)


def with_stages(source: str) -> str:
    """``pdsi.m`` under another name, with its coefficients as a fifth output."""
    for old, new in EDITS:
        if source.count(old) != 1:
            raise SystemExit(f"pdsi.m has {source.count(old)} times {old!r}, expected 1")
        source = source.replace(old, new)
    return source


def latitudes(soil: Path, divisions: Sequence[str]) -> np.ndarray:
    """Degrees north of the divisions, from the negative tangent in NCEI's soil file."""
    if contract.sha256_file(soil) != matched.INPUTS["soil_1998"][1]:
        raise SystemExit(f"{soil} is not the soil file of the registered recipe")
    tangents = -matched.read_soil(soil, divisions=divisions, skip=matched.SOIL_1998_SKIP)[:, 3]
    degrees: np.ndarray = np.degrees(np.arctan(tangents))
    return degrees


def differences(driver: dict[str, np.ndarray], entry: dict[str, np.ndarray]) -> dict[str, Any]:
    """Per stage of one division: the largest difference and where it is."""
    out = {}
    for stage in ORDER:
        gap = np.abs(driver[stage] - entry[stage])
        at, coefficient = int(gap.argmax()), stage in COEFFICIENTS
        out[stage] = {
            "max_abs": float(gap.max()),
            "where": at + 1 if coefficient else month_name(at),
            "over_1e-6": int((gap > EQUIVALENT).sum()),
            "over_limit": int((gap > (COEFFICIENT_LIMIT if coefficient else MONTHLY_LIMIT)).sum()),
        }
    return out


def document(work: Path, scratch: Path, results: Path) -> dict[str, Any]:
    arrays = rebuilt.accept(work)
    temperature = matched.fixture("temps", study.all_divisions())
    warmest = study.all_divisions()[int(temperature.mean(axis=1).argmax())]
    found = contract.read_json(results / largest.NAME)
    if found["arrays"] != arrays:
        raise SystemExit(f"{largest.NAME} was not made from the arrays in {work}")
    divisions = ["0101", found["largest"]["division"], warmest]
    if len(set(divisions)) != 3 or not set(divisions) <= set(study.all_divisions()):
        raise SystemExit(f"three divisions are needed, the rules give {divisions}")
    north = latitudes(work / "pdi_f-supplied-dp/upstream/soilcnst.asc", divisions)
    capacities = json.loads((study.ROOT / "tests/fixture/palmer_awc.json").read_text())
    awc = np.array([capacities[d] for d in divisions])
    precips = matched.fixture("precips", divisions)
    celsius = (matched.fixture("temps", divisions) - 32.0) * 5.0 / 9.0

    commit, image = variants.pins()
    variants.checkout(scratch, commit)
    variants.write_inputs(scratch / "data-entry", precips=precips, pet=np.zeros_like(precips), awc=awc)
    (scratch / "data-entry/pet_in.txt").unlink()  # pdsi() computes it
    np.savetxt(scratch / "data-entry/temp_c.txt", celsius, fmt="%.17g")
    np.savetxt(scratch / "data-entry/lat.txt", north, fmt="%.17g")
    (scratch / "extra").mkdir()
    (scratch / "extra/pdsi_stages.m").write_text(with_stages((scratch / "upstream/pdsi.m").read_text()))
    variants.octave(
        HERE / "entry_point.m",
        upstream=scratch / "upstream",
        data=scratch / "data-entry",
        out=scratch / "out-entry",
        image=image,
        extra=scratch / "extra",
    )
    pet = np.loadtxt(scratch / "out-entry/supplied_pe_PE.txt") / MM
    variants.write_inputs(scratch / "data-driver", precips=precips, pet=pet, awc=awc)
    variants.run_octave(scratch, inputs="driver", variant="as_published", image=image)
    entry, driver = (study.load_jonking93(scratch / name) for name in ("out-entry", "out-driver-as_published"))

    registered = work / "jonking93/out"
    earlier = np.loadtxt(registered / "published_0101_Z.txt") - np.loadtxt(registered / "supplied_pe_Z.txt")[0]
    rows = {}
    for i, division in enumerate(divisions):
        rows[division] = {
            "latitude": round(float(north[i]), 4),
            "mean_temperature_f": round(float(matched.fixture("temps", [division]).mean()), 2),
            "months_above_26.5_c": int((celsius[i] > 26.5).sum()),
            "months_with_no_pe": int((pet[i] == 0).sum()),
            "stages": differences({k: v[i] for k, v in driver.items()}, {k: v[i] for k, v in entry.items()}),
        }
    worst = {stage: max(row["stages"][stage]["max_abs"] for row in rows.values()) for stage in ORDER}
    return {
        "schema_version": 1,
        "post_hoc": True,
        "arrays": arrays,
        "upstream": {"repository": variants.UPSTREAM, "commit": commit, "image": image},
        "limits": {"monthly": MONTHLY_LIMIT, "coefficient": COEFFICIENT_LIMIT},
        "the_copy_repeats_pdsi_bit_for_bit": True,  # entry_point.m stops otherwise
        "earlier_check_0101": {"median_abs_z_difference": round(float(np.median(np.abs(earlier))), 6)},
        "divisions": rows,
        "largest": worst,
        "within_limits": all(s["over_limit"] == 0 for row in rows.values() for s in row["stages"].values()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the Octave driver with the package's pdsi().")
    parser.add_argument("--work", type=contract.path_arg, required=True)
    parser.add_argument("--results", type=contract.path_arg, default=HERE / "results")
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    with tempfile.TemporaryDirectory() as scratch:
        matched.write_record(
            arguments.results / NAME,
            lambda: document(arguments.work.resolve(), Path(scratch), arguments.results),
            allow_dirty=arguments.allow_dirty,
        )


if __name__ == "__main__":
    main()
