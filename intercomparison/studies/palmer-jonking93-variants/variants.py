"""Separate the causes of the difference between ``JonKing93/pdsi`` and the library (issue 1644, post hoc).

Four variants of the registered Octave run (``../refimpl-31-palmer``) each remove a rule that the library does not
have:

* ``loss_floored``: ``soilMoisture.m`` floors the change of the under layer at zero but records the loss without that
  floor, so a month can have a negative loss. The variant edits a copy of the file, and stops if the line is absent.
* ``monthly_t``: ``pdsi.m`` divides two rows as matrices, which gives one ratio of demand to supply per site. The
  variant forms one per calendar month, as Palmer does.
* ``one_run``: ``pdsi.m`` runs the calibration years as a separate water balance, and starts both runs from ten years of
  mean climate. The variant takes the calibration years from one run, with the soil full in the first month.
* ``all_three``.

Each runs on the registered inputs and on NCEI's inputs (``../palmer-matched-inputs``). The driver needs whole years,
so on NCEI's inputs the record stops in December 2025, and 1895-2022 is compared. Every result is reported with the
upstream recursion and with the library's recursion on the same Z.

usage:
    variants.py --inputs DIR [--results DIR] [--allow-dirty]
        DIR has NCEI's files, as for matched.py. Needs git, docker and the network for the upstream clone.
        Runs in a temporary directory of work/, and writes RESULTS/variants.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import subprocess  # nosec B404 # git and docker, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "palmer-matched-inputs"))
import matched  # noqa: E402
from matched import PAPER_MONTHS, contract, study  # noqa: E402

RECORD = HERE / "results/variants.json"
RECIPE = matched.ROOT / "docs/research/reference-papers/containers/palmer-jonking93"
UPSTREAM = "https://github.com/JonKing93/pdsi.git"
# name -> (whether the loss is floored, the driver's switches)
VARIANTS: dict[str, tuple[bool, tuple[str, ...]]] = {
    "as_published": (False, ()),
    "loss_floored": (True, ()),
    "monthly_t": (False, ("JK_MONTHLY_T",)),
    "one_run": (False, ("JK_ONE_RUN",)),
    "all_three": (True, ("JK_MONTHLY_T", "JK_ONE_RUN")),
}
LOSS, FLOORED = "losses(m,:) = es + eu;", "losses(m,:) = es + max(eu, 0);"
WORKERS = 5  # ponytail: containers at once, each one emulated core; raise it on a host with more


def pins() -> tuple[str, str]:
    """The upstream commit and the image of the registered recipe."""
    text = (RECIPE / "run.sh").read_text()
    commit, image = re.search(r"^UPSTREAM_SHA=(\w{40})", text, re.M), re.search(r"^IMAGE=(\S+)", text, re.M)
    if not commit or not image:
        raise SystemExit("run.sh does not state the upstream commit and the image")
    return commit[1], image[1]


def floor_loss(source: str) -> str:
    if source.count(LOSS) != 1:
        raise SystemExit(f"soilMoisture.m has {source.count(LOSS)} lines {LOSS!r}, expected 1")
    return source.replace(LOSS, FLOORED)


def checkout(directory: Path, commit: str) -> None:
    """A fresh clone at ``commit``, with an edited copy beside it."""
    for name in ("upstream", "floored"):
        shutil.rmtree(directory / name, ignore_errors=True)
    git = ["git", "-c", "core.autocrlf=false"]
    subprocess.run([*git, "clone", "-q", UPSTREAM, str(directory / "upstream")], check=True)  # nosec B603
    subprocess.run([*git, "-C", str(directory / "upstream"), "checkout", "-q", commit], check=True)  # nosec B603
    shutil.copytree(directory / "upstream", directory / "floored")
    path = directory / "floored/soilMoisture.m"
    path.write_text(floor_loss(path.read_text()))


def write_inputs(directory: Path, *, precips: np.ndarray, pet: np.ndarray, awc: np.ndarray) -> int:
    """The driver's three matrices, cut to whole years; returns the number of months."""
    months = precips.shape[1] // 12 * 12
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    for name, values in (("precip_in", precips[:, :months]), ("pet_in", pet[:, :months]), ("awc", awc)):
        np.savetxt(directory / f"{name}.txt", values, fmt="%.17g")
    return months


def octave(
    script: Path,
    *,
    upstream: Path,
    data: Path,
    out: Path,
    image: str,
    switches: Sequence[str] = (),
    extra: Path | None = None,
) -> None:
    """Run one script of ours in the image, without a network, on ``data``; it writes into an empty ``out``."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    command = ["docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none"]
    command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    for switch in switches:
        command += ["--env", f"{switch}=1"]
    volumes = [(upstream, "/work/upstream:ro"), (data, "/work/data:ro"), (out, "/work/out")]
    volumes += [(script, f"/work/{script.name}:ro")]
    if extra is not None:
        volumes.append((extra, "/work/extra:ro"))
    for source, target in volumes:
        command += ["--volume", f"{source}:{target}"]
    command += [image, "octave-cli", "--no-gui", f"/work/{script.name}"]
    done = subprocess.run(command, capture_output=True, text=True)  # nosec B603
    if done.returncode:
        raise SystemExit(f"{out.name}: octave failed\n{done.stderr[-2000:]}")


def run_octave(work: Path, *, inputs: str, variant: str, image: str) -> tuple[np.ndarray, np.ndarray]:
    """PDSI and Z, ``(division, month)``, of one variant on one set of inputs."""
    floored, switches = VARIANTS[variant]
    out = work / f"out-{inputs}-{variant}"
    octave(
        RECIPE / "jk_run_all.m",
        upstream=work / ("floored" if floored else "upstream"),
        data=work / f"data-{inputs}",
        out=out,
        image=image,
        switches=switches,
    )
    return np.loadtxt(out / "supplied_pe_X.txt"), np.loadtxt(out / "supplied_pe_Z.txt")


def _against(pdsi: np.ndarray, reference: np.ndarray, *, categories: bool) -> dict[str, Any]:
    out: dict[str, Any] = matched.difference(pdsi, reference)
    out["divisions_over_5"] = int((np.abs(pdsi - reference).max(axis=1) > 5).sum())
    if categories:
        out["same_category"] = matched.same_category(pdsi, reference)
    return out


def measures(pdsi: np.ndarray, z: np.ndarray, reference: np.ndarray, *, categories: bool) -> dict[str, Any]:
    """PDSI against a reference, by the upstream recursion and by the library's on the same Z, 1895-2022."""
    return {
        name: _against(values[:, :PAPER_MONTHS], reference[:, :PAPER_MONTHS], categories=categories)
        for name, values in (("own_recursion", pdsi), ("library_recursion", matched._pdi_rules(z)))
    }


def variants_document(archive: Path, *, work: Path) -> dict[str, Any]:
    commit, image = pins()
    divisions = study.all_divisions()
    temperature, precips, product, soils = matched.load_archive(archive)
    awc = soils[2024][:, 0] + 1.0
    old_precips, old_pet = (matched.fixture(name, divisions) for name in ("precips", "pet"))
    capacities = json.loads((matched.ROOT / "tests/fixture/palmer_awc.json").read_text())
    old_awc = np.array([capacities[d] for d in divisions])
    new_pet = matched.potential_evapotranspiration(temperature, soils[2024])

    work.mkdir(parents=True, exist_ok=True)
    checkout(work, commit)
    write_inputs(work / "data-registered", precips=old_precips, pet=old_pet, awc=old_awc)
    months = write_inputs(work / "data-ncei", precips=precips, pet=new_pet, awc=awc)
    jobs = [(inputs, variant) for inputs in ("registered", "ncei") for variant in VARIANTS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = dict(
            zip(
                jobs,
                pool.map(lambda job: run_octave(work, inputs=job[0], variant=job[1], image=image), jobs),
                strict=True,
            )
        )
    library = matched.run_library(old_precips, old_pet, old_awc)["pdsi"]
    return {
        "schema_version": 1,
        "upstream": {"repository": UPSTREAM, "commit": commit, "image": image, "edit": [LOSS, FLOORED]},
        "inputs": {name: {"path": path, "sha256": digest} for name, (path, digest) in matched.INPUTS.items()},
        "registered_inputs": {  # against the library on the same inputs
            v: measures(*results["registered", v], reference=library, categories=False) for v in VARIANTS
        },
        "ncei_inputs": {  # against nClimDiv
            v: measures(*results["ncei", v], reference=product["pdsi"], categories=True) for v in VARIANTS
        },
        "ncei_inputs_months": months,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Separate the causes of the JonKing93/pdsi difference.")
    parser.add_argument("--inputs", type=contract.path_arg, required=True, help="directory that has NCEI's files")
    parser.add_argument("--results", type=contract.path_arg, default=RECORD.parent)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    scratch = HERE / "work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:  # two runs at once must not share files
        matched.write_record(
            arguments.results / RECORD.name,
            lambda: variants_document(arguments.inputs, work=Path(work)),
            allow_dirty=arguments.allow_dirty,
        )


if __name__ == "__main__":
    main()
