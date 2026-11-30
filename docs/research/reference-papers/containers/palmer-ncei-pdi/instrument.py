"""REFIMPL-31: derive the instrumented pdi.f from a scratch copy of the pinned upstream source.

Exact substitutions, each required to match once, so no upstream line is stored as patch
context. Two changes of behaviour and nothing else:

1. PE is the supplied value, read in the temperature input (prep.py ``supplied``), instead of
   pdi.f's own Thornthwaite.
2. The inputs and outputs are 20 columns with 12 decimals instead of 7 columns with 2, and the
   coefficient record (unit 20) also carries K' (AKHAT), the mean absolute departure and T.

usage: instrument.py <pdi.f> <out.f>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python -I adds neither the script dir nor cwd
from _safe_path import path_arg as _path  # type: ignore[import-not-found]  # noqa: E402

SUBSTITUTIONS = (
    ("(i4,1x,i4,12f7.2)", "(i4,1x,i4,12f20.12)"),
    ("C     2 - PL  POTENTIAL LOSS", "      PE = T\nC     2 - PL  POTENTIAL LOSS"),
    ("(I4.4,I5,12F7.2)", "(I4.4,I5,12F20.12)"),
    ("(i4.4,i3,4f9.4,f9.3,9f9.2)", "(i4.4,i3,17f20.12)"),
    ("3              ROSUM(MO)", "3              ROSUM(MO), AKHAT(MO),\n     4              SABSD(MO)/NUMYR, TRAT(MO)"),
)


def instrument(source: str) -> str:
    for old, new in SUBSTITUTIONS:
        count = source.count(old)
        if count != 1:
            raise SystemExit(f"instrument.py: {old!r} matches {count} times, expected 1")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    source, out = _path(sys.argv[1]), _path(sys.argv[2])
    Path(out).write_text(instrument(source.read_text()))
