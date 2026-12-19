"""Offline test of the REFIMPL-48 isolation (issue 1942): no pdi.f is downloaded, built or run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
    # as the trace build does it: the first insert moves the line the second one goes after
    assert (
        isolate.variant(patched, upstream, ((1, "x\ny\n"), (3, "z\n"))) == "a\nx\ny\nadded by instrument.py\nb \nc\nz\n"
    )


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


def _input(ids: list[int], value: float = 1.0) -> str:
    """Rows as prep.py writes them: a division id, a year, then values; 128 years to a division."""
    return "".join(
        f"{division:4d} {1895 + year:4d} {value:6.2f}\n" for division in ids for year in range(isolate.YEARS)
    )


def test_blocks_hold_one_division_each_and_reverse_keeps_the_years_in_order() -> None:
    text = _input([101, 102, 4509])

    blocks = isolate.blocks(text)

    assert [block[:9] for block in blocks] == [" 101 1895", " 102 1895", "4509 1895"]
    assert all(block.count("\n") == isolate.YEARS for block in blocks)
    assert isolate.reverse(text) == _input([4509, 102, 101])


def test_blocks_refuse_input_that_is_not_whole_divisions() -> None:
    rows = _input([101, 102, 4509]).splitlines(keepends=True)
    short = "".join(rows[:-1])
    # the right row count, but the first row sits among the second division's; the third block is whole
    shuffled = "".join(rows[1:129] + rows[:1] + rows[129:])

    with pytest.raises(SystemExit, match="not 128 rows to a division"):
        isolate.blocks(short)
    with pytest.raises(SystemExit, match="not 128 rows to a division"):
        isolate.blocks(shuffled)


def _no_program(monkeypatch: pytest.MonkeyPatch, stdout: str = "") -> list[list[str]]:
    """Run nothing in place of a program, and return the commands that would have run."""
    commands: list[list[str]] = []

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(isolate.subprocess, "run", run)
    return commands


def test_execute_stages_each_input_under_the_unit_pdi_f_reads_it_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = _no_program(monkeypatch)
    soil = tmp_path / "soilcnst"
    soil.write_bytes(b"soil constants")

    staged = isolate.execute(
        executable=tmp_path / "pdi",
        soil=soil,
        temperature="temperature rows",
        precipitation="precipitation rows",
        load=lambda run: {path.name: path.read_bytes() for path in run.iterdir()},
    )

    assert staged == {
        "fort.10": b"temperature rows",
        "fort.11": b"precipitation rows",
        isolate.exploratory.FORT14: b"soil constants",
    }
    assert commands == [[str(tmp_path / "pdi")]]


def test_per_division_gives_each_process_its_own_rows_and_keeps_the_order_of_the_divisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_program(monkeypatch)
    soil = tmp_path / "soilcnst"
    soil.write_bytes(b"")
    ids = [4509, 101, 102]

    def load(run: Path, divisions: Sequence[str]) -> dict[str, np.ndarray]:
        def staged(name: str) -> list[float]:
            rows = (run / name).read_text().splitlines()
            assert len(rows) == isolate.YEARS
            return [float(rows[0].split()[0]), float(rows[0].split()[2])]  # the division id and the value

        (division,) = divisions
        return {name: np.array([[float(division), *staged(name)]]) for name in ("fort.10", "fort.11")}

    stages = isolate.per_division(
        executable=tmp_path / "pdi",
        soil=soil,
        temperature=_input(ids, value=1.0),
        precipitation=_input(ids, value=2.0),
        divisions=[f"{division:04d}" for division in ids],
        load=load,
    )

    # per division, in the order given: the division the loader was asked for, whose rows it found, and their value
    assert stages["fort.10"].tolist() == [[division, division, 1.0] for division in ids]
    assert stages["fort.11"].tolist() == [[division, division, 2.0] for division in ids]


def test_trace_check_compares_each_read_with_what_the_previous_division_left() -> None:
    ids = [4509, 101, 102]  # the order the divisions ran in, which is not the numeric order
    dumps = np.zeros((3, isolate.YEARS, 12))
    dumps[0, 4, 5] = -1.5  # division 4509 left -1.5 in its fifth year, June
    dumps[1, 9, 0] = -0.25
    reads = np.array(
        [
            [4509.0, 3.0, 2.0, 0.0],  # the first division has no predecessor: zero is what it should read
            [101.0, 5.0, 6.0, -1.5],  # what 4509 left
            [101.0, 7.0, 1.0, 0.0],  # 4509 left zero there
            [102.0, 10.0, 1.0, -0.25],  # what 101 left
            [102.0, 5.0, 6.0, -1.5],  # 101 left zero there: this is two divisions old, so it is not equal
        ]
    )

    assert isolate.trace_check(reads, dumps, ids) == {
        "reads": 5,
        "equal_to_what_the_previous_division_left": 4,
        "nonzero": 3,
        "reads_in_the_first_division": 1,
        "nonzero_in_the_first_division": 0,
    }

    reads[0, 3] = 2.0  # the first division read something
    checked = isolate.trace_check(reads, dumps, ids)
    assert (checked["equal_to_what_the_previous_division_left"], checked["nonzero_in_the_first_division"]) == (3, 1)


def test_compare_rules_counts_visible_differences_and_which_rule_is_nearer_the_product() -> None:
    product = np.array([[0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0]])
    a = np.array([[0.0, 0.04, 1.0, 0.002, 1.0, 0.01, 0.5, np.nan]])
    b = np.array([[0.0, 0.30, 0.01, 0.0, 2.5, 0.50, 0.8, 0.3]])

    # month 0 is the same; month 3 differs by less than the reporting precision; month 4 has no product value;
    # of the other four, a is nearer in three (months 1, 5, 6) and within 0.05 in two, b is nearer and within in one;
    # month 7 has a value under one rule only: it cannot be a difference in size, so it is counted on its own
    assert isolate.compare_rules(a, b, product) == {
        "months": 5,
        "max_abs": 1.5,
        "value_under_one_rule_only": 1,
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


def test_the_stored_results_hold_what_check_makes_of_the_expected_values() -> None:
    """Every expected path is in the committed results, and each stored flag is the one ``check`` gives."""
    stored = json.loads((isolate.fidelity.RESULTS / "isolation.json").read_text(encoding="utf-8"))

    assert isolate.check(stored, isolate.EXPECTED) == stored["expectations"]


def test_isolate_refuses_modified_fixtures_even_with_allow_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance = isolate.study._provenance
    monkeypatch.setattr(provenance, "snapshot", lambda repo: "head+dirty")
    monkeypatch.setattr(provenance, "environment", lambda repo: {"git_commit": "head", "git_dirty": True})
    monkeypatch.setattr(isolate.fidelity, "fixtures_modified", lambda: True)

    with pytest.raises(SystemExit, match="tests/fixture differs from HEAD"):
        isolate.isolate(tmp_path / "work", tmp_path / "results", allow_dirty=True)


COMPILER = "GNU Fortran (test) 1.2.3"


def _runs(
    work: Path, divisions: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """The two pdi.f runs as far as the input checks read them: their provenance records and their directories."""
    records: dict[str, dict[str, Any]] = {}
    runs: dict[str, Path] = {}
    for name in (isolate.DOUBLE, isolate.PUBLISHED):
        run = isolate.study.run_directory(name, work)
        (run / "../upstream").mkdir(parents=True)
        (run / "pdi").write_bytes(name.encode())
        (run / "../upstream/pdi.f").write_bytes(b"the program")
        (run / "divisions.json").write_text(json.dumps({"divisions": divisions}), encoding="utf-8")
        records[name] = {
            "pdi_executable_sha256": hashlib.sha256(name.encode()).hexdigest(),
            "pdi_f_sha256": hashlib.sha256(b"the program").hexdigest(),
            "soilcnst_sha256": "soil",
            "gfortran": COMPILER,
            "gfortran_flags": "-std=legacy -O0 -w",
        }
        runs[name] = run
    (runs[isolate.DOUBLE] / "pdi_patched.f").write_bytes(b"instrumented program")
    monkeypatch.setattr(isolate, "PATCHED_SHA256", hashlib.sha256(b"instrumented program").hexdigest())
    return records, runs


def test_input_problems_names_each_way_the_runs_cannot_be_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    divisions = ["0101", "4509"]
    records, runs = _runs(tmp_path, divisions, monkeypatch)
    _no_program(monkeypatch, stdout=COMPILER + "\nCopyright\n")

    assert isolate._input_problems(records, runs, divisions) == []

    (runs[isolate.DOUBLE] / "pdi_patched.f").write_bytes(b"extra trace write")
    (runs[isolate.DOUBLE] / "pdi").write_bytes(b"built again")
    (runs[isolate.PUBLISHED] / "../upstream/pdi.f").write_bytes(b"another program")
    (runs[isolate.PUBLISHED] / "divisions.json").write_text(json.dumps({"divisions": ["4509"]}), encoding="utf-8")
    records[isolate.PUBLISHED]["soilcnst_sha256"] = "another soil file"
    records[isolate.DOUBLE]["gfortran_flags"] = "-std=legacy -O2 -w"  # nothing for the -O2 builds to change
    records[isolate.PUBLISHED]["gfortran"] = "GNU Fortran (test) 9.9.9"

    assert isolate._input_problems(records, runs, divisions) == [
        "pdi_f-supplied-dp: the executable is not the one its provenance names",
        "pdi_f-published: upstream/pdi.f is not the file the run recorded",
        f"pdi_f-published: built by 'GNU Fortran (test) 9.9.9'; the variants would be built by {COMPILER!r}",
        "pdi_f-published: it did not run the 2 divisions of the study (PALMER_DIVISIONS must be unset)",
        "the two pdi.f runs used different soilcnst_sha256",
        "pdi_f-supplied-dp: pdi_patched.f is not the instrumented source for this study",
        "pdi_f-supplied-dp: not built with -O0, so there is no flag to change for the -O2 builds",
    ]


def test_isolate_refuses_runs_of_a_subset_of_the_divisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records, _ = _runs(tmp_path / "work", ["4508", "4509"], monkeypatch)  # includes the example division
    provenance = isolate.study._provenance
    monkeypatch.setattr(provenance, "snapshot", lambda repo: "head")
    monkeypatch.setattr(provenance, "environment", lambda repo: {"git_commit": "head", "git_dirty": False})
    monkeypatch.setattr(isolate.fidelity, "fixtures_modified", lambda: False)
    monkeypatch.setattr(isolate.fidelity, "_check_run", lambda work, name, commit, mode: records[name])
    _no_program(monkeypatch, stdout=COMPILER + "\n")

    with pytest.raises(SystemExit, match="pdi_f-supplied-dp: it did not run the 344 divisions of the study"):
        isolate.isolate(tmp_path / "work", tmp_path / "results", allow_dirty=False)


def _trace_run(
    run: Path, original: Path, reads: list[tuple[int, int, int, float]], left: np.ndarray, ids: list[int]
) -> None:
    """What the trace build leaves: unit 50, unit 51 and the four index files, beside the run they should equal."""
    for directory in (run, original):
        directory.mkdir()
        for name in isolate.OUTPUTS:
            (directory / name).write_text(f"the contents of {name}")
    (run / "fort.50").write_text(
        "".join(f"{d:04d}{year:5d}{month:5d}{value:26.17E}\n" for d, year, month, value in reads)
    )
    (run / "fort.51").write_text(
        "".join(
            f"{division:04d}{year + 1:5d}" + "".join(f"{value:26.17E}" for value in left[row, year]) + "\n"
            for row, division in enumerate(ids)
            for year in range(isolate.YEARS)
        )
    )


def test_load_trace_reads_the_reads_the_array_each_division_left_and_the_run_order(tmp_path: Path) -> None:
    ids = [4509, 101]
    left = np.zeros((2, isolate.YEARS, 12))
    left[0, 4, 5] = -1.5  # 4509, fifth year, June
    left[1, 127, 11] = 0.25  # 101, last year, December
    _trace_run(tmp_path / "trace", tmp_path / "run", [(101, 5, 6, -1.5), (101, 128, 12, 0.0)], left, ids)

    reads, dumps, order = isolate.load_trace(tmp_path / "trace", tmp_path / "run")

    assert reads.tolist() == [[101.0, 5.0, 6.0, -1.5], [101.0, 128.0, 12.0, 0.0]]
    assert np.array_equal(dumps, left)
    assert order == ids


def _stored_run(directory: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A run whose index files are what a fake ``pdi`` makes of its staged ``fort.10`` and ``fort.11``."""

    def run(command: list[str], *, cwd: Path, **_: object) -> subprocess.CompletedProcess[str]:
        staged = (cwd / "fort.10").read_text() + (cwd / "fort.11").read_text()
        for name in isolate.OUTPUTS:
            (cwd / name).write_text(f"{name} of {staged}")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(isolate.subprocess, "run", run)
    directory.mkdir()
    (directory / "fort.10").write_text("temperature rows")
    (directory / "fort.11").write_text("precipitation rows")
    (directory / isolate.exploratory.FORT14).write_bytes(b"soil constants")
    for name in isolate.OUTPUTS:
        (directory / name).write_text(f"{name} of temperature rowsprecipitation rows")
    return directory


def test_check_rerun_passes_a_run_whose_files_are_what_its_program_makes_of_its_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate.check_rerun(_stored_run(tmp_path / "run", monkeypatch))


def test_check_rerun_refuses_an_input_that_changed_after_the_run_and_names_every_index_file_it_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _stored_run(tmp_path / "run", monkeypatch)
    (run / "fort.11").write_text("edited precipitation rows")

    with pytest.raises(SystemExit) as refused:
        isolate.check_rerun(run)

    assert str(run) in str(refused.value)
    assert all(name in str(refused.value) for name in isolate.OUTPUTS)


def test_check_rerun_refuses_an_index_file_that_changed_after_the_run_and_names_only_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _stored_run(tmp_path / "run", monkeypatch)
    (run / "fort.22").write_text("edited PDSI")

    with pytest.raises(SystemExit, match=r"does not give back fort\.22$"):
        isolate.check_rerun(run)


def test_load_trace_refuses_a_trace_build_whose_index_files_are_not_the_runs(tmp_path: Path) -> None:
    _trace_run(tmp_path / "trace", tmp_path / "run", [(101, 5, 6, -1.5)], np.zeros((1, isolate.YEARS, 12)), [101])
    (tmp_path / "trace/fort.23").write_text("another PHDI")  # pdi_patched.f is not what made the run

    with pytest.raises(SystemExit, match=r"the trace build's fort\.23 is not the run's"):
        isolate.load_trace(tmp_path / "trace", tmp_path / "run")
