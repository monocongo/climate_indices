"""Record what NCEI's public pdi.f does when a value falls exactly on one of its branch limits (#1644).

The 344 divisions never land on a limit, so they cannot show which side of it the program takes.
These short Z sequences do. pdi.f is changed only so that it takes Z from the precipitation file,
covers 1901-1906, and reads and writes 17 digits. The recursion statements are the published ones,
compiled in double precision, one process per sequence. No NCEI source is stored.

usage: uv run python scripts/record_palmer_tie_sequences.py <pdi.f> [--out FILE]
"""

import argparse
import hashlib
import json
import math
import subprocess  # nosec B404 # runs gfortran and the program it builds, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "intercomparison"))
import contract  # noqa: E402

PDI_SHA256 = "e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e"
YEARS = (1901, 1906)
MONTHS = 12 * (YEARS[1] - YEARS[0] + 1)
FLAGS = ("-std=legacy", "-O0", "-w", "-fdefault-real-8", "-fdefault-double-8")
UNITS = {"pmdi": 21, "pdsi": 22, "phdi": 24}
SUBSTITUTIONS = (
    ("nbcaly=1931,necaly=1990,nbegyr=1895,nendyr=2000,", "nbcaly=1901,necaly=1906,nbegyr=1901,nendyr=1906,"),
    ("nendmo= 9,", "nendmo=12,"),
    ("ioutbyr=1895,iouteyr=2000)", "ioutbyr=1901,iouteyr=1906)"),
    ("(i4,1x,i4,12f7.2)", "(i4,1x,i4,12e26.17)"),
    ("(I4.4,I5,12F7.2)", "(I4.4,I5,12E26.17)"),
    ("Z(j,m)   = AK(M) * CD", "Z(j,m)   = prec(j,m)"),
)


def _step(x: float, z: float) -> float:
    return 0.897 * x + z / 3.0


def _solve(function: Callable[[float], float], target: float, guess: float) -> float:
    """The double nearest ``guess`` for which ``function`` returns ``target`` exactly."""
    up = down = guess
    for _ in range(1000):
        if function(up) == target:
            return up
        if function(down) == target:
            return down
        up, down = math.nextafter(up, math.inf), math.nextafter(down, -math.inf)
    raise SystemExit(f"no double near {guess} gives {target}")


def _decay_to_the_spell_limit(last: float) -> list[float]:
    """A wet spell that Z = 0.15 lets decay without abatement, and a last Z that puts X3 on ``last``."""
    z, x3 = [3.0], 1.0
    while 3.0 * (last - 0.897 * x3) < 0.15:
        z.append(0.15)
        x3 = _step(x3, 0.15)
    z.append(_solve(lambda value: _step(x3, value), last, 3.0 * (last - 0.897 * x3)))
    return [*z, 0.6, 0.6, -0.9, 3.0]


def wet_sequences() -> dict[str, tuple[str, list[float]]]:
    """Each sequence with the comparison it settles; :func:`sequences` adds the same with every sign reversed.

    A sequence ends with a month that settles every index before it. If months stay pending, the end-of-record rule
    decides them, in which the library departs from ``pdi.f`` on purpose, and the program stops after 40 of them.
    """
    end = -2.691 * 1.5 + 1.5  # Ze after X3 = 1.5
    return {
        "x1_reaches_1": ("X1 = 1 establishes a spell", [3.0, -0.9, 0.3, 3.0]),
        "x1_just_below_1": (
            "X1 just below 1 does not",
            [_solve(lambda z: _step(0.0, z), math.nextafter(1, 0), 3.0), -0.9, 0.3, 3.0],
        ),
        "z_is_0.15_in_a_wet_spell": ("Z = 0.15 does not start abatement", [6.0, 0.15, -6.0, -3.0]),
        "z_just_below_0.15": ("Z just below 0.15 starts abatement", [6.0, math.nextafter(0.15, 0), -6.0, -3.0]),
        "x3_reaches_0.5": ("X3 = 0.5 ends a spell", _decay_to_the_spell_limit(0.5)),
        "x3_just_above_0.5": ("X3 just above 0.5 does not", _decay_to_the_spell_limit(math.nextafter(0.5, 1))),
        "abatement_cancels_to_0": (
            "an accumulated deficit of 0 returns Pe to 0",
            [6.0, -0.9, _solve(lambda z: (z - 0.15) + (-0.9 - 0.15), 0.0, 1.2), -6.0, -3.0],
        ),
        "pe_reaches_100": (
            "a deficit equal to Ze ends a spell",
            [4.5, _solve(lambda z: z - 0.15, end, end + 0.15), 0.6, 3.0],
        ),
        "x1_equals_minus_x2": ("|X1| = |X2| with no spell", [0.63, -0.282555, 0.3, 3.6]),
        "spell_ends_as_x1_reaches_1": ("X1 = 1 in the month a drought ends", [-3.0, 3.0, 0.3, -6.0]),
        "z_is_0": ("Z = 0 from the start and in a spell", [0.0, 0.0, 6.0, 0.0, 0.0, 3.0]),
    }


def sequences() -> dict[str, tuple[str, list[float]]]:
    out = {}
    for name, (settles, z) in wet_sequences().items():
        out[name] = (settles, z)
        out[f"{name}_reversed"] = (f"{settles}, with every sign reversed", [0.0 - value for value in z])
    return out


def z_driven(source: str) -> str:
    for old, new in SUBSTITUTIONS:
        if (count := source.count(old)) != 1:
            raise SystemExit(f"pdi.f: {old!r} matches {count} times, expected 1")
        source = source.replace(old, new)
    return source


def run(executable: Path, z: list[float]) -> dict[str, list[float]]:
    padded = [*z, *[0.0] * (MONTHS - len(z))]
    years = [padded[i : i + 12] for i in range(0, MONTHS, 12)]
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        for unit, rows in ((10, [[50.0] * 12] * len(years)), (11, years)):
            lines = (f"   1 {YEARS[0] + i:4d}" + "".join(f"{v:26.17e}" for v in row) for i, row in enumerate(rows))
            (directory / f"fort.{unit}").write_text("\n".join(lines) + "\n")
        (directory / "fort.14").write_text("    1  5.0000  1.0000 40.0000  0.8000\n")
        subprocess.run([str(executable)], check=True, cwd=directory, capture_output=True)  # nosec B603
        return {
            name: [
                float(line[9 + 26 * m : 35 + 26 * m])
                for line in (directory / f"fort.{unit}").read_text().splitlines()
                for m in range(12)
            ][: len(z)]
            for name, unit in UNITS.items()
        }


def record(pdi_f: Path) -> dict[str, dict[str, object]]:
    data = pdi_f.read_bytes()  # NOSONAR (S8707) from path_arg, and refused below if its digest differs
    if hashlib.sha256(data).hexdigest() != PDI_SHA256:
        raise SystemExit(f"{pdi_f} is not the registered pdi.f ({PDI_SHA256})")
    with tempfile.TemporaryDirectory() as scratch:
        source, executable = Path(scratch) / "pdi_z.f", Path(scratch) / "pdi_z"
        source.write_text(z_driven(data.decode()))
        subprocess.run(["gfortran", *FLAGS, "-o", str(executable), str(source)], check=True)  # nosec B603 B607
        version = subprocess.run(["gfortran", "--version"], check=True, capture_output=True, text=True)  # nosec B603 B607
        return {
            "source": {
                "program": "https://www.ncei.noaa.gov/pub/data/nidis/software/ncei/palmer/pdi.f",
                "sha256": PDI_SHA256,
                "generated_by": "scripts/record_palmer_tie_sequences.py",
                "gfortran": version.stdout.splitlines()[0],
                "flags": list(FLAGS),
            },
            "sequences": {
                name: {"settles": settles, "z": z, **run(executable, z)} for name, (settles, z) in sequences().items()
            },
        }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdi_f", type=contract.path_arg)
    parser.add_argument("--out", type=contract.path_arg, default=ROOT / "tests/fixture/palmer_ties/pdi_ties.json")
    arguments = parser.parse_args(argv)
    document = json.dumps(record(arguments.pdi_f), indent=1) + "\n"
    arguments.out.write_text(document, newline="\n")  # NOSONAR (S8707) operator-chosen output through path_arg


if __name__ == "__main__":
    main()
