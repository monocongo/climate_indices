"""Offline test of the REFIMPL-46 attribution (issue 1661): no pdi.f is downloaded or run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import palmer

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


def _inputs() -> tuple[dict, dict, dict]:
    """A consistent set of inputs for `_check_inputs`: four extracted revisions, `main`, and two pdi.f builds."""
    loaded = {
        label: (
            {"z": np.zeros((1, 1))},
            {"package": f"/w/{label}/src/climate_indices", "source_sha256": f"digest-{label}"},
        )
        for label in ("R0", "R1")
    }
    package = fidelity.study.ROOT / "src" / "climate_indices"
    loaded["main"] = (
        {"z": np.zeros((1, 1))},
        {"package": str(package), "source_sha256": fidelity.source_sha256(package)},
    )
    shared = {"pdi_f_sha256": "p", "soilcnst_sha256": "s"}
    records = {
        fidelity.DOUBLE: {**shared, "pdi_executable_sha256": "dp"},
        fidelity.SINGLE: {**shared, "pdi_executable_sha256": "sp"},
    }
    return loaded, records, {fidelity.DOUBLE: "dp", fidelity.SINGLE: "sp"}


def test_check_inputs_accepts_the_chain_and_names_each_way_it_can_be_wrong() -> None:
    loaded, records, digests = _inputs()
    pinned = {"R0": "digest-R0", "R1": "digest-R1"}
    fidelity._check_inputs(loaded, records, digests, {"z"}, pinned)

    def refused(**changes: object) -> str:
        bad_loaded, bad_records, bad_digests = _inputs()
        bad_loaded.update(changes.get("loaded", {}))  # type: ignore[arg-type]
        bad_digests.update(changes.get("digests", {}))  # type: ignore[arg-type]
        stages = changes.get("stages", {"z"})
        with pytest.raises(SystemExit) as raised:
            fidelity._check_inputs(bad_loaded, bad_records, bad_digests, stages, pinned)  # type: ignore[arg-type]
        return str(raised.value)

    assert "not an extracted R1/src/climate_indices" in refused(
        loaded={"R1": ({"z": np.zeros((1, 1))}, {"package": "/w/R0/src/climate_indices", "source_sha256": "digest-R1"})}
    )
    assert "not the source of its commit" in refused(
        loaded={"R1": ({"z": np.zeros((1, 1))}, {"package": "/w/R1/src/climate_indices", "source_sha256": "other"})}
    )
    assert "the same source tree" in refused(
        loaded={"R1": ({"z": np.zeros((1, 1))}, {"package": "/w/R1/src/climate_indices", "source_sha256": "digest-R0"})}
    )
    assert "not the one its provenance names" in refused(digests={fidelity.SINGLE: "someone else's executable"})
    assert "stages ['pdsi'] are absent" in refused(stages={"z", "pdsi"})


def test_first_spell_state_difference_finds_the_month_the_states_part_ways(monkeypatch: pytest.MonkeyPatch) -> None:
    # the recursion under test pins the Python backend on the library's module global; restore it afterwards
    monkeypatch.setattr(palmer, "_native", palmer._native)
    quiet = np.zeros(24)
    dry = quiet.copy()
    dry[5] = -4.0  # X2 = -4/3 reaches -1 with X3 zero, so a drought is established in month 6

    assert fidelity.first_spell_state_difference({"a": quiet, "b": quiet.copy()}) is None
    damp = quiet.copy()
    damp[0] = 0.1  # the recursion takes another branch in month 1 but leaves the same state: not reported
    assert fidelity.first_spell_state_difference({"a": quiet, "b": damp}) is None
    found = fidelity.first_spell_state_difference({"a": quiet, "b": dry})
    assert found is not None
    assert (found["year"], found["month"]) == (fidelity.study.START_YEAR, 6)
    assert found["a"]["z"] == 0.0
    assert found["b"]["z"] == -4.0
    assert found["a"]["x3"] == 0.0
    assert found["b"]["x3"] < -1.0


def test_the_bounds_and_revision_tables_count_what_the_report_quotes() -> None:
    reference = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, np.nan]])
    library = np.array([[0.0, 1.004, 0.0], [0.0, 0.0, 5.0]])  # 0.004 is over the tolerance, under the precision

    bounds = fidelity._bounds(library, reference, ["0101", "0102"])

    assert bounds["max_abs"] == 1.0  # the month that is NaN on one side has no size, but it still differs
    assert bounds["worst_division"] == "0102"
    assert bounds["median_over_divisions"] == pytest.approx(0.502)
    assert bounds["divisions_over_tolerance"] == 2
    assert bounds["months_over_tolerance"] == 3
    assert bounds["months_over_reporting_precision"] == 1
    assert bounds["mask_mismatch"] == 1

    early = np.zeros((1, fidelity.study.MONTHS))
    early[0, 0] = 1.0  # a difference before the last 24 months only

    (revision,) = fidelity._by_revision({"R0": early}, np.zeros_like(early)).values()

    assert revision == {"months": 1, "months_in_last_24": 0, "divisions": 1, "max_abs": 1.0, "mask_mismatch": 0}


def test_soil_problems_names_a_capacity_file_edited_after_the_run(tmp_path: Path) -> None:
    run, upstream = tmp_path / "run", tmp_path / "upstream"
    run.mkdir()
    upstream.mkdir()
    header = b"header\n" * fidelity.exploratory.SOIL_HEADER_ROWS
    (upstream / "soilcnst.asc").write_bytes(header + b"0101 1.0\n")
    for path in (upstream / "soilcnst_div.asc", run / fidelity.exploratory.FORT14):
        path.write_bytes(b"0101 1.0\n")
    digest = fidelity.study.contract.sha256_file(upstream / "soilcnst.asc")
    assert fidelity.exploratory.soil_problems(run, digest) == []

    (run / fidelity.exploratory.FORT14).write_bytes(b"0101 9.0\n")

    (problem,) = fidelity.exploratory.soil_problems(run, digest)
    assert "is not the fort.14 that soilcnst.asc gives" in problem


def test_check_library_runs_refuses_an_earlier_revision_run_from_another_state_of_the_checkout() -> None:
    wanted = {"R0": "r0", "main": "head"}

    def loaded(**changed: object) -> dict:
        clean = {"git_commit": "head", "git_dirty": False, "fixtures_modified": False}
        meta = {label: {"revision": rev, **clean} for label, rev in wanted.items()}
        meta["R0"].update(changed)
        return {label: ({}, run) for label, run in meta.items()}

    fidelity._check_library_runs(loaded(), wanted, "head", False)
    for changed, message in (
        ({"git_dirty": True}, "R0: made from another state"),
        ({"git_commit": "older"}, "R0: made from another state"),
        ({"revision": "other"}, "R0: recorded revision other"),
        ({"fixtures_modified": True}, "R0: read fixtures that differ"),
    ):
        runs = loaded(**changed)
        with pytest.raises(SystemExit, match=message):
            fidelity._check_library_runs(runs, wanted, "head", False)


def test_compare_refuses_modified_fixtures_even_with_allow_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance = fidelity.study._provenance
    monkeypatch.setattr(provenance, "snapshot", lambda repo: "head+dirty")
    monkeypatch.setattr(provenance, "environment", lambda repo: {"git_commit": "head", "git_dirty": True})
    monkeypatch.setattr(fidelity, "fixtures_modified", lambda: True)

    with pytest.raises(SystemExit, match="tests/fixture differs from HEAD"):
        fidelity.compare(tmp_path / "work", tmp_path / "results", allow_dirty=True)
