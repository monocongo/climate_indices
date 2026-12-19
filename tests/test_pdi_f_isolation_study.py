"""Offline test of the REFIMPL-48 isolation (issue 1942): no pdi.f is downloaded, built or run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "refimpl48_isolate", ROOT / "intercomparison/studies/refimpl-46-pdi-fidelity/isolate.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
isolate = importlib.util.module_from_spec(_SPEC)
sys.modules["refimpl48_isolate"] = isolate
_SPEC.loader.exec_module(isolate)


def test_variant_inserts_after_the_one_line_that_equals_the_numbered_upstream_line() -> None:
    upstream = "a\nb \nc\n"
    patched = "a\nadded by instrument.py\nb \nc\n"  # the patched source is longer, so upstream numbers do not index it

    assert isolate.variant(patched, upstream, ((2, "x\ny\n"),)) == "a\nadded by instrument.py\nb \nx\ny\nc\n"
    assert isolate.variant(patched, upstream, ((3, "z\n"), (1, "x\n"))) == "a\nx\nadded by instrument.py\nb \nc\nz\n"


def test_variant_refuses_an_anchor_that_is_absent_or_repeated() -> None:
    upstream = "a\nb \nc\n"

    with pytest.raises(SystemExit, match="line 2 matches 0 lines"):
        isolate.variant("a\nb\nc\n", upstream, ((2, "x\n"),))  # trailing blanks are part of the line
    with pytest.raises(SystemExit, match="line 2 matches 2 lines"):
        isolate.variant("a\nb \nb \nc\n", upstream, ((2, "x\n"),))


def test_every_inserted_statement_is_valid_fixed_form() -> None:
    lines = [line for inserts in isolate.VARIANTS.values() for _, text in inserts for line in text.splitlines()]

    assert lines
    for line in lines:
        assert len(line) <= 72, line  # gfortran drops what follows column 72 without a word under -w
        assert line[:5] == "     ", line  # no label: column 6 is blank or a continuation mark, then the statement
    assert all(text.endswith("\n") for inserts in isolate.VARIANTS.values() for _, text in inserts)


def _input(ids: list[int]) -> str:
    """Rows as prep.py writes them: a division id, a year, then values; 128 years to a division."""
    return "".join(f"{division:4d} {1895 + year:4d}   1.00\n" for division in ids for year in range(isolate.YEARS))


def test_blocks_hold_one_division_each_and_reverse_keeps_the_years_in_order() -> None:
    text = _input([101, 102, 4509])

    blocks = isolate.blocks(text)

    assert [block[:9] for block in blocks] == [" 101 1895", " 102 1895", "4509 1895"]
    assert all(block.count("\n") == isolate.YEARS for block in blocks)
    assert isolate.reverse(text) == _input([4509, 102, 101])


def test_blocks_refuse_input_that_is_not_whole_divisions() -> None:
    rows = _input([101, 102, 4509]).splitlines(keepends=True)

    with pytest.raises(SystemExit, match="not 128 rows to a division"):
        isolate.blocks("".join(rows[:-1]))
    with pytest.raises(SystemExit, match="not 128 rows to a division"):
        # the right row count, but the first row sits among the second division's; the third block is whole
        isolate.blocks("".join(rows[1:129] + rows[:1] + rows[129:]))


def test_trace_check_compares_each_read_with_what_the_previous_division_left() -> None:
    dumps = np.zeros((3, isolate.YEARS, 12))
    dumps[0, 4, 5] = -1.5  # division 101 left -1.5 in its fifth year, June
    dumps[1, 9, 0] = -0.25
    reads = np.array(
        [
            [101.0, 3.0, 2.0, 0.0],  # the first division has no predecessor: zero is what it should read
            [102.0, 5.0, 6.0, -1.5],  # what 101 left
            [102.0, 7.0, 1.0, 0.0],  # 101 left zero there
            [4509.0, 10.0, 1.0, -0.25],  # what 102 left
            [4509.0, 5.0, 6.0, -1.5],  # 102 left zero there: this is two divisions old, so it is not equal
        ]
    )

    assert isolate.trace_check(reads, dumps, [101, 102, 4509]) == {
        "reads": 5,
        "equal_to_what_the_previous_division_left": 4,
        "nonzero": 3,
        "reads_in_the_first_division": 1,
        "nonzero_in_the_first_division": 0,
    }

    reads[0, 3] = 2.0  # the first division read something
    checked = isolate.trace_check(reads, dumps, [101, 102, 4509])
    assert (checked["equal_to_what_the_previous_division_left"], checked["nonzero_in_the_first_division"]) == (3, 1)


def test_compare_rules_counts_visible_differences_and_which_rule_is_nearer_the_product() -> None:
    product = np.array([[0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0]])
    a = np.array([[0.0, 0.04, 1.0, 0.002, 1.0, 0.01, 0.5]])
    b = np.array([[0.0, 0.30, 0.01, 0.0, 2.5, 0.50, 0.8]])

    # month 0 is the same; month 3 differs by less than the reporting precision; month 4 has no product value;
    # of the other four, a is nearer in three (months 1, 5, 6) and within 0.05 in two, b is nearer and within in one
    assert isolate.compare_rules(a, b, product) == {
        "months": 5,
        "max_abs": 1.5,
        "months_with_product": 4,
        "a_within_0.05": 0.5,
        "b_within_0.05": 0.25,
        "a_closer": 3,
        "b_closer": 1,
    }


def test_class_changes_counts_months_whose_palmer_class_differs_under_each_boundary_rule() -> None:
    a = np.array([[-3.85, 0.01, -1.0, -1.0, np.nan]])
    b = np.array([[0.01, 0.40, -1.0, -1.01, 1.0]])

    # month 0 leaves severe drought; -1.00 against -1.01 changes class only when -1.00 belongs to the class above;
    # the month with a value on one side only is not a class change
    assert isolate.class_changes(a, b) == {"upper_inclusive": 1, "lower_inclusive": 2}


def test_check_flags_a_value_that_does_not_print_as_the_ticket_printed_it() -> None:
    document = {"a": {"months": 5, "max_abs": 3.8634, "share": 0.8806}, "same": True}

    checked = isolate.check(document, {"a/months": 5, "a/max_abs": "3.86", "a/share": "0.882", "same": True})

    assert checked["a/months"] == {"observed": 5, "expected": 5, "reproduced": True}
    assert checked["a/max_abs"] == {"observed": 3.8634, "expected": "3.86", "reproduced": True}
    assert checked["a/share"]["reproduced"] is False  # prints as 0.881
    assert checked["same"]["reproduced"] is True
    assert isolate.check(document, {"a/months": 6})["a/months"]["reproduced"] is False
    with pytest.raises(KeyError):
        isolate.check(document, {"a/absent": 1})  # a misspelt expectation must not pass unseen


def test_isolate_refuses_modified_fixtures_even_with_allow_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance = isolate.study._provenance
    monkeypatch.setattr(provenance, "snapshot", lambda repo: "head+dirty")
    monkeypatch.setattr(provenance, "environment", lambda repo: {"git_commit": "head", "git_dirty": True})
    monkeypatch.setattr(isolate.fidelity, "fixtures_modified", lambda: True)

    with pytest.raises(SystemExit, match="tests/fixture differs from HEAD"):
        isolate.isolate(tmp_path / "work", tmp_path / "results", allow_dirty=True)
