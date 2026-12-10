"""Verify the T2 regional-grid input subsets (REFIMPL-10 follow-up, issue 1719).

T2 has two subsets. Neither is committed, and each is pinned by the ``checksum_sha256`` in its
``inputs/t2/<subset>/provenance.json`` (selection rule and limits in
``docs/research/reference-papers/inputs.md``):

* ``morocco-chirps3``: the SHA-256 of the bytes of ``mar_cli_chirps3_month1_1981_2024c.nc``.
* ``acf-gridmet``: the values digest ``input_checksum()`` of ``scripts/earthengine_climate_engine_pilot.py``
  over the monthly ``pr``, ``eto`` and ``etr`` sums that ``providers.read_gridmet_inputs`` reads from
  Earth Engine over the pilot box. Earth Engine's asset revision moves whenever images are appended, so
  it is printed and never compared.

Usage:
    python intercomparison/t2_regional.py verify [--chirps mar_cli_chirps3_month1_1981_2024c.nc] [--gridmet]

Give ``--chirps``, ``--gridmet`` or both. ``--gridmet`` reads through ``intercomparison/providers.py``:
it needs Earth Engine credentials unless ``intercomparison/cache/earthengine/`` already holds a read of the
pilot box, and a cached read is checked against its own recorded digest, not against the live collection.
To check the live collection, move that cache file aside first. Exits 1 if a checked subset does not
match, and a read that does not match is not ``T2/acf-gridmet``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
T2_DIR = HERE / "inputs" / "t2"


def recorded_digest(subset: str) -> str:
    """The ``checksum_sha256`` of ``inputs/t2/<subset>/provenance.json``."""
    path = T2_DIR / subset / "provenance.json"
    try:
        return str(json.loads(path.read_text())["checksum_sha256"])
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"{path}: cannot read the provenance record: {error}") from error


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_gridmet_meta() -> dict[str, Any]:
    """Metadata of the pilot-box gridMET read: ``values_sha256`` and the asset ``revision``.

    Imported late: ``providers`` loads the pilot script, and the Morocco check needs neither it nor
    Earth Engine.
    """
    sys.path.insert(0, str(HERE))  # providers imports contract by bare name
    import providers  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]

    return dict(providers.read_gridmet_inputs(providers.pilot.PILOT_BBOX)[1])


def _verify(args: argparse.Namespace) -> int:
    found: dict[str, str] = {}
    if args.chirps:
        found["morocco-chirps3"] = file_sha256(args.chirps)
    if args.gridmet:
        meta = read_gridmet_meta()
        print(f"acf-gridmet: Earth Engine asset revision {meta['revision']} (not compared)")
        found["acf-gridmet"] = str(meta["values_sha256"])
    failures = 0
    for subset, digest in found.items():
        recorded = recorded_digest(subset)
        failures += digest != recorded
        print(f"{subset}: {'MATCH' if digest == recorded else 'MISMATCH, recorded ' + recorded} {digest}")
    return int(failures > 0)


def main(argv: list[str] | None = None) -> int:
    """Run the ``verify`` command of the T2 input CLI.

    Args:
        argv: Arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit status: 0 when every checked subset matches its record, 1 on a mismatch.

    Raises:
        SystemExit: On a usage error, or a record or input that cannot be read.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verify = parser.add_subparsers(dest="command", required=True).add_parser("verify")
    verify.add_argument("--chirps", type=Path, help="the Morocco CHIRPS3 NetCDF file")
    verify.add_argument("--gridmet", action="store_true", help="read the pilot-box gridMET input and check it")
    verify.set_defaults(func=_verify)
    args = parser.parse_args(argv)
    if not (args.chirps or args.gridmet):
        verify.error("give --chirps, --gridmet or both")
    try:
        return int(args.func(args))
    except OSError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
