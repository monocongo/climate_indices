"""The post hoc categories, single-rule episodes and traces of the two recursions: the class rule and the stored record."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "intercomparison/studies/palmer-recursion-categories"
STORED = ROOT / "docs/research/reference-papers/palmer-recursion-divergence-results-v3.4.1.json"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("palmer_recursion_categories", STUDY / "categories.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load()


@pytest.fixture(scope="module")
def record() -> dict[str, Any]:
    return json.loads(study.RECORD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stored() -> dict[str, Any]:
    return json.loads(STORED.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("value", "name"),
    [
        (2.0, "moderately wet"),
        (-2.0, "moderate drought"),
        (np.nextafter(2.0, 0), "slightly wet"),
        (np.nextafter(-2.0, 0), "mild drought"),
        (0.49, "near normal"),
        (-0.5, "incipient drought"),
        (4.0, "extremely wet"),
        (-4.0, "extreme drought"),
    ],
)
def test_a_boundary_value_belongs_to_the_class_farther_from_zero(value: float, name: str) -> None:
    assert study.CLASSES[int(study.category(value)) + 5] == name


def test_transitions_count_pdi_rules_by_row_and_wells_rules_by_column() -> None:
    matrix = study.transitions(np.array([2.0, -2.0, 0.0]), np.array([1.9, -2.0, -4.0]))
    assert matrix.sum() == 3
    assert (matrix[8, 7], matrix[2, 2], matrix[5, 0]) == (1, 1, 1)


def test_the_stored_matrix_reproduces_the_registered_counts(record: dict[str, Any], stored: dict[str, Any]) -> None:
    matrix = np.array(record["category_matrix"]["months"])
    assert matrix.shape == (11, 11)
    assert matrix.sum() == record["months"] == stored["months"] == 528_384
    assert matrix.sum() - np.trace(matrix) == stored["category_changes"]["months"] == 9_860
    for edge, last in (("-2", 3), ("-3", 2), ("-4", 1)):  # the drought classes at or below the edge come first
        row = {"months": matrix[:last].sum(), "leave": matrix[:last, last:].sum(), "enter": matrix[last:, :last].sum()}
        assert row == stored["post_hoc"]["drought_classes"][edge]
    assert record["category_matrix"]["boundary_cases"] == {"+2.00": "moderately wet", "-2.00": "moderate drought"}


def test_the_divisions_add_up(record: dict[str, Any], stored: dict[str, Any]) -> None:
    changes = record["category_changes"]
    rows = changes["by_division"].values()
    assert len(rows) == 344
    assert sum(row["changed"] for row in rows) == changes["months"]
    assert sum(row["established_changed"] for row in rows) == changes["established"]["changed"]
    assert sum(row["established_months"] for row in rows) == changes["established"]["months"]
    assert changes["established"]["months"] == stored["hypotheses"]["H5"]["n"]
    assert all(row["share"] == round(row["changed"] / record["months_per_division"], 6) for row in rows)


def test_single_rules_reproduce_the_stored_months_and_episodes(record: dict[str, Any], stored: dict[str, Any]) -> None:
    attribution = stored["attribution"]
    assert record["single_rules"]["episodes"] == stored["episodes"] == 3_789
    for name, rule in record["single_rules"]["rules"].items():
        months = attribution["remaining_disagreeing_months"]
        assert rule["only_this_changed"]["months_left"] == months[f"only {name}"]
        assert rule["all_but_this_changed"]["months_left"] == months[f"all but {name}"]
        labels = {k: n for k, n in attribution["episodes_by_label"].items() if ":" not in k and name in k.split("+")}
        assert rule["all_but_this_changed"]["episodes_remaining"] == sum(labels.values())


def test_the_traces_start_and_end_where_the_states_agree(record: dict[str, Any]) -> None:
    trace = record["traces"]["0501"]
    fields = ("x1", "x2", "x3", "end_probability")
    same = [all(row["pdi"][f] == row["wells"][f] for f in fields) for row in trace["months"]]
    assert (same[0], same[-1], any(same[1:-1])) == (True, True, False)
    assert trace["months"][1]["month"] == trace["first_different_state"] == trace["largest_difference"] == "1915-10"
    assert trace["first_different_fields"] == ["end_probability"]
    peak = trace["months"][1]
    assert peak["pdi"]["pdsi"] - peak["wells"]["pdsi"] == pytest.approx(8.135099, abs=2e-6)
    example = {row["month"]: row for row in record["traces"]["0101"]["months"]}
    assert len(example) == 22
    assert round(example["1919-03"]["wells"]["x3"], 3) == 0.704  # the value of issue 1949


def test_a_checkout_that_differs_from_the_tag_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(code: int) -> None:
        monkeypatch.setattr(study, "git", lambda *_: subprocess.CompletedProcess([], code, "", "bad revision"))

    answer(1)
    with pytest.raises(SystemExit, match=r"_palmer_pdi.py in .* differs from v3.4.1"):
        study.verify_checkout(ROOT)
    answer(128)
    with pytest.raises(SystemExit, match="cannot compare"):
        study.verify_checkout(ROOT)


def test_a_run_that_does_not_give_a_stored_value_stops() -> None:
    with pytest.raises(SystemExit, match="episodes: this run gives 1, the stored v3.4.1 results give 2"):
        study.require_equal("episodes", 1, 2)
