"""R `SPEI` 1.8.1 adapter: SPI, SPEI and PET under the method positions SPEI supports (REFIMPL-13, issue 1615).

Runs in the repository environment (standard library and contract.py only). The computation is R, in the
container of the Dockerfile beside this file, started with ``--network none``; data pass by CSV file, never
through an in-process bridge:

    docker build -t climate-indices-intercomparison-r-spei:1.8.1 intercomparison/adapters/r_spei
    python intercomparison/adapters/r_spei/adapter.py run <request.json> <out_dir>

mapping.py turns the positions into arguments and the effective method; compute.R calls SPEI. README.md
has the table.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import subprocess  # nosec B404 # runs only docker, no shell
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import contract  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402
import mapping  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: E402

IMAGE = "climate-indices-intercomparison-r-spei:1.8.1"
COMPUTE_R = HERE / "compute.R"
DOCKER_SECONDS = 60  # a docker command that computes nothing
R_SECONDS = 600  # one compute.R run, ended inside the container (exit 124) so it cannot outlive a killed client
_R_VALUES = {"NA": math.nan, "NaN": math.nan, "Inf": math.inf, "-Inf": -math.inf}
_VERSION_KEYS = ("R", "SPEI", "lmom", "TLMoments", "lmomco")  # every version a result records

Inputs = dict[str, tuple[list[str], list[float]]]


def _docker(*args: str, timeout: float = DOCKER_SECONDS) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # nosec B603 B607 # docker from PATH, argv built here, no shell
            ["docker", *args], capture_output=True, text=True, check=False, timeout=timeout
        )
    except FileNotFoundError as error:
        raise contract.ContractError("r_spei: docker is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise contract.ContractError(f"r_spei: docker {args[0]} did not finish in {timeout} s") from error


def _image() -> tuple[str, str]:
    """The local image's id and platform; running by id cannot pull, or pick up a rebuilt tag."""
    found = _docker("image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", IMAGE)
    if found.returncode != 0:
        raise contract.ContractError(
            f"r_spei: image {IMAGE} is not available ({found.stderr.strip()}); build it with: "
            f"docker build -t {IMAGE} {HERE}"
        )
    fields = found.stdout.split()
    if len(fields) != 2:  # "<id> <os>/<arch>"
        raise contract.ContractError(f"r_spei: docker image inspect printed {found.stdout.strip()!r}")
    image_id, platform = fields
    return image_id, platform


def _mount(path: Path) -> str:
    """A ``-v`` host path; docker reads a colon in it as another field of the mount."""
    if ":" in str(path):
        raise contract.ContractError(f"r_spei: {path} cannot be mounted, because its path contains ':'")
    return str(path)


def _output(path: Path, what: str) -> Path:
    """A file compute.R wrote. What the container leaves in the shared mount is not trusted."""
    if path.is_symlink() or not path.is_file():
        raise contract.ContractError(f"r_spei: compute.R did not write {what} as a regular file")
    return path


def _text(path: Path, what: str) -> str:
    """Read one of compute.R's files as UTF-8 text, reporting anything else as a contract error."""
    try:
        return _output(path, what).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise contract.ContractError(f"r_spei: compute.R wrote {what} that is not UTF-8") from error


def _to_float(text: str) -> float:
    return _R_VALUES[text] if text in _R_VALUES else float(text)


def _run_r(
    image: str, index: str, times: list[str], series: dict[str, list[float]], arguments: dict[str, str]
) -> dict[str, Any]:
    """Run compute.R in the container on one CSV file per series; return its output, warnings and versions."""
    with tempfile.TemporaryDirectory(prefix="r_spei_") as scratch:
        work = Path(scratch)
        for name, values in series.items():
            contract.write_series(work / f"{name}.csv", times, values)
        (work / "out").mkdir()
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        command = [
            "run", "--rm", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *user,
            "-v", f"{_mount(work)}:/work", "-v", f"{_mount(COMPUTE_R)}:/opt/compute.R:ro",
            image, "timeout", "--kill-after=10", str(R_SECONDS),
            "Rscript", "/opt/compute.R", index, "/work", "/work/out",
            *(f"{key}={value}" for key, value in arguments.items()),
        ]  # fmt: skip
        ran = _docker(*command, timeout=R_SECONDS + 60)
        if ran.returncode != 0:
            raise contract.ContractError(f"r_spei: Rscript failed ({ran.returncode}): {ran.stderr.strip()}")
        out = work / "out"
        with _output(out / "series.csv", "series.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        if not rows or rows[0] != ["time", "value"] or any(len(row) != 2 for row in rows[1:]):
            raise contract.ContractError("r_spei: compute.R returned a malformed series")
        if [row[0] for row in rows[1:]] != times:
            raise contract.ContractError("r_spei: compute.R returned a series on another time axis")
        written = _text(out / "versions.tsv", "versions.tsv").splitlines()
        if not written or written[0].split("\t") != ["name", "version"]:
            raise contract.ContractError("r_spei: compute.R returned no versions.tsv header")
        versions: dict[str, str] = {}
        for line in written[1:]:
            row = line.split("\t")
            if len(row) != 2 or not row[0].strip() or not row[1].strip():
                raise contract.ContractError(f"r_spei: compute.R returned a malformed version row {line!r}")
            versions[row[0]] = row[1]
        if absent := sorted(set(_VERSION_KEYS) - versions.keys()):
            raise contract.ContractError(f"r_spei: compute.R reported no version for {absent}")
        notes = [line for line in _text(out / "warnings.txt", "warnings.txt").splitlines() if line]
        try:
            values = [_to_float(row[1]) for row in rows[1:]]
        except ValueError as error:
            raise contract.ContractError(f"r_spei: compute.R returned a value that is not a number: {error}") from error
        return {"values": values, "versions": versions, "notes": notes}


def compute(request: dict[str, Any], inputs: Inputs) -> dict[str, Any]:
    index = request["index"]
    times = next(iter(inputs.values()))[0]
    if any(series_times != times for series_times, _ in inputs.values()):
        raise contract.ContractError("r_spei: the input series do not share one time axis")
    units = {name: request["inputs"][name].get("units") for name in inputs}
    series = {name: values for name, (_, values) in inputs.items()}
    notes: list[str] = []
    if index == "pet":
        arguments, effective = mapping.pet_call(request["positions"])
        mapping.check_inputs(index, times, units, arguments["pet_method"])
    else:
        mapping.check_inputs(index, times, units)
        arguments, effective = mapping.standardized_call(index, request["positions"], times)
        if index == "spei":  # SPEI takes the water balance
            series = {"input": [p - e for p, e in zip(series["precip"], series["pet"], strict=True)]}
        else:
            series = {"input": series["precip"]}
    image, container_platform = _image()
    ran = _run_r(image, index, times, series, arguments)
    versions = ran["versions"]
    # SPEI says nothing when every fit fails
    if index != "pet" and not any(math.isfinite(value) for value in ran["values"]):
        notes.append("SPEI returned no finite value (README.md)")
    return {
        "version": versions["SPEI"],
        "effective_method": effective,
        "software": {
            "R": versions["R"],
            "lmom": versions["lmom"],
            "TLMoments": versions["TLMoments"],
            "lmomco": versions["lmomco"],
            "image": IMAGE,
            "image_id": image,
            "container_platform": container_platform,  # where R ran; `platform` is the host
            "compute_r_sha256": hashlib.sha256(COMPUTE_R.read_bytes()).hexdigest(),
        },
        "warnings": [*notes, *(f"R: {note}" for note in ran["notes"])],
        "series": {index: (times, ran["values"])},
    }


if __name__ == "__main__":
    raise SystemExit(contract.run_adapter("r_spei", compute, sys.argv[1:], index=("spi", "spei", "pet")))
