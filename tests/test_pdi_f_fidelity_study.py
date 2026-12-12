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
    #                    0     1    2    3     4     5    6    7    8
    reference = np.zeros((2, 9))
    reference[0, 6] = nan
    r0 = np.array([[0.0, 0.0, 9.0, 0.0, 0.0, 9.0, nan, 0.0, 9.0], [0.0] * 9])
    r1 = np.array([[0.0, 5.0, 9.0, 0.0, 5e-7, 0.0, nan, 0.0, 9.0], [0.0] * 9])
    r2 = np.array([[0.0, 5.0, 9.0, 5.0, 5e-7, 0.0, nan, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    main = np.array([[0.0, 5.0, 9.0, 5.0, 5e-7, 5.0, nan, nan, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    named = fidelity.attribute(reference, [("r0", r0), ("a", r1), ("b", r2), ("c", main)])

    assert named == {
        "a": [(0, 1)],  # matched at r0, differs from the change "a" on
        "b": [(0, 3), (1, 2)],  # matched until the change "b"; the same in a second division
        "unattributed": [(0, 2)],  # never matched
        "c": [(0, 5), (0, 7)],  # differed, matched again, then differs after "c"; a value on one side only differs
    }
    # month 0 matched throughout, month 4 is within the tolerance, month 6 is NaN on both sides, and month 8 differed
    # until the change "b" fixed it: none is listed, because only a difference at the end counts
    assert {month for months in named.values() for _, month in months}.isdisjoint({0, 4, 6, 8})


def test_stepwise_counts_the_months_a_revision_changed() -> None:
    before = np.array([[0.0, 1.0, 2.0, np.nan]])
    after = np.array([[0.0, 1.0, 7.0, 3.0]])

    (step,) = fidelity._stepwise([("R0", "", before), ("R1", "a change", after)])

    # month 2 changed by 5; month 3 appeared where there was no value, which counts but has no size
    assert step == {"from": "R0", "to": "R1", "change": "a change", "months_changed": 2, "max_abs_change": 5.0}


def test_first_visible_difference_names_no_month_when_nothing_is_visible() -> None:
    stages = {"pdsi": np.zeros((1, 3)), "z": np.zeros((1, 3))}
    near = {"pdsi": np.full((1, 3), 0.001), "z": np.zeros((1, 3))}
    far = {"pdsi": np.array([[0.0, 0.0, 1.0]]), "z": np.zeros((1, 3))}

    assert "first_year" not in fidelity.first_visible_difference(near, stages, 0)
    seen = fidelity.first_visible_difference(far, stages, 0)
    assert (seen["first_month"], seen["last_month"], seen["months_over_reporting_precision"]) == (3, 3, 1)


def test_the_source_digest_ignores_bytecode_and_extensions(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    (package / "__pycache__").mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    (package / "__pycache__" / "a.cpython-314.pyc").write_bytes(b"one")
    (package / "_native.so").write_bytes(b"one")
    digest = fidelity.source_sha256(package)

    (package / "__pycache__" / "a.cpython-314.pyc").write_bytes(b"two")
    (package / "_native.so").write_bytes(b"two")
    assert fidelity.source_sha256(package) == digest

    (package / "a.py").write_text("x = 2\n")
    assert fidelity.source_sha256(package) != digest
