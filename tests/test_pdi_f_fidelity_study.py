"""Offline test of the REFIMPL-46 attribution (issue 1661): no pdi.f is downloaded or run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "refimpl46_fidelity", ROOT / "intercomparison/studies/refimpl-46-pdi-fidelity/fidelity.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
fidelity = importlib.util.module_from_spec(_SPEC)
sys.modules["refimpl46_fidelity"] = fidelity
_SPEC.loader.exec_module(fidelity)


def test_attribute_names_the_step_where_an_unbroken_run_of_differences_began() -> None:
    nan = np.nan
    #                   0     1    2    3     4     5    6    7
    reference = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, nan, 0.0]])
    r0 = np.array([[0.0, 0.0, 9.0, 0.0, 0.0, 9.0, nan, 0.0]])
    r1 = np.array([[0.0, 5.0, 9.0, 0.0, 5e-7, 0.0, nan, 0.0]])
    r2 = np.array([[0.0, 5.0, 9.0, 5.0, 5e-7, 0.0, nan, 0.0]])
    main = np.array([[0.0, 5.0, 9.0, 5.0, 5e-7, 5.0, nan, nan]])

    named = fidelity.attribute(reference, [("r0", r0), ("a", r1), ("b", r2), ("c", main)])

    assert named == {
        "a": [(0, 1)],  # matched at r0, differs from the change "a" on
        "b": [(0, 3)],  # matched until the change "b"
        "unattributed": [(0, 2)],  # never matched
        "c": [(0, 5), (0, 7)],  # differed, matched again, then differs after "c"; a value on one side only differs
    }
    # month 0 matched throughout, month 4 is within the tolerance and month 6 is NaN on both sides: none is listed
    assert {month for months in named.values() for _, month in months}.isdisjoint({0, 4, 6})
