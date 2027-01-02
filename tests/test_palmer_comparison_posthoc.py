"""The post hoc checks of issue 2050 on the comparison of release 3.4.1: two boundary rules, and two orders of pdi.f.

Nothing is downloaded, built or run. The checks of JonKing93/pdsi are in test_palmer_jonking93_variants.py.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("matplotlib")  # category_rule.py reads the pairs and the printed precision of the paper's tables

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "intercomparison/studies"


def _load(name: str, path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, STUDIES / path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


category_rule = _load("palmer_category_rule", "refimpl-31-palmer/category_rule.py")
order_pair = _load("pdi_f_order_pair", "refimpl-46-pdi-fidelity/order_pair.py")
rebuilt = sys.modules["rebuilt"]


def _records(**values: Any) -> list[dict[str, Any]]:
    options = {"pair": "library-python/pdsi vs nclimdiv", "stage": "pdsi"}
    return [{"options": options, "unit": "0101", "row": row, "values": {"d": value}} for row, value in values.items()]


def _numbered(records: list[dict[str, Any]], *rows: int) -> list[dict[str, Any]]:
    return [{**record, "row": row} for record, row in zip(records, rows, strict=True)]


def test_a_rebuild_may_differ_by_half_a_decimal_but_not_in_a_category_value() -> None:
    stored = _numbered(_records(a=0.25, b=0.97), 1, 6)
    near, far, category = (copy.deepcopy(stored) for _ in range(3))
    near[0]["values"]["d"] += 0.004
    far[0]["values"]["d"] += 0.006
    category[1]["values"]["d"] += 1e-12

    found = rebuilt.compare_records(stored, near)
    assert (found["category_values_identical"], found["other_values"], found["other_values_that_differ"]) == (1, 1, 1)
    assert found["largest_difference"]["difference"] == pytest.approx(0.004)
    for outside in (far, category):
        with pytest.raises(SystemExit, match="outside the approved limits"):
            rebuilt.compare_records(stored, outside)


def test_a_rebuild_lists_moved_labels_and_leaves_out_the_self_calibrating_runs() -> None:
    stored = _numbered(_records(a=9.9e-7, b=0.5), 1, 1)
    stored[0]["values"]["class"] = "equivalent"
    stored[1]["options"] = {**stored[1]["options"], "pair": "library-python/scpdsi vs wells-oracle"}
    moved = copy.deepcopy(stored)
    moved[0]["values"] = {"d": 1.1e-6, "class": "reportable"}
    moved[1]["values"]["d"] = 5.0

    labels = rebuilt.compare_records(stored, moved)["difference_classes_that_moved"]
    assert [(label["stored"], label["rebuilt"]) for label in labels] == [("equivalent", "reportable")]


def test_a_rebuild_must_give_the_same_month_counts() -> None:
    counts = {index: {"a vs b": {"months": 10, "median": 0.1}, rebuilt.SINGLE: 5} for index in rebuilt.study.INDEXES}
    other = copy.deepcopy(counts)
    other["pdsi"][rebuilt.SINGLE] = 7  # the single-precision builds differ between platforms
    other["pdsi"]["a vs b"]["median"] += 0.001
    assert rebuilt.compare_counts(counts, other)["double_precision_values_checked"] == 2 * len(counts)
    other["pdsi"]["a vs b"]["months"] = 11
    with pytest.raises(SystemExit, match="pdsi/a vs b/months is 11, stored 10"):
        rebuilt.compare_counts(counts, other)


def test_arrays_that_changed_after_the_comparison_are_refused() -> None:
    pair, rng = "library-python/pdsi vs nclimdiv", np.random.default_rng(0)
    runs = {name: {"z": rng.normal(size=(2, 24))} for name in pair.split(" vs ")}
    records = [
        {
            "options": {"pair": pair, "stage": "z"},
            "row": rebuilt.AGREEMENT_ROW,
            "unit": unit,
            "values": rebuilt.study.metrics.pair_agreement(*(run["z"][i] for run in runs.values())),
        }
        for i, unit in enumerate(("0101", "0102"))
    ]
    found = rebuilt.compare_arrays(runs, records, ["0101", "0102"])
    assert found == {"statistics_recomputed_from_the_arrays": 2}
    runs["nclimdiv"]["z"][1, 3] += 1e-6  # one month, far from the largest difference
    with pytest.raises(SystemExit, match="z, 0102: metrics.json was not made from these arrays"):
        rebuilt.compare_arrays(runs, records, ["0101", "0102"])


def test_the_two_rules_differ_on_a_wet_boundary_only() -> None:
    values = np.array([[-4.0, -2.0, -0.5, 0.0, 0.49, 0.5, 2.0, 2.01, 4.0]])
    first, second = (rule(values)[0].tolist() for rule in category_rule.RULES.values())
    assert first == [-5, -3, -1, 0, 0, 0, 2, 3, 4]
    assert second == [-5, -3, -1, 0, 0, 1, 3, 3, 5]


def test_columns_count_the_months_that_only_one_rule_counts() -> None:
    a, b = np.array([[2.0, 2.0, 1.2, 3.5]]), np.array([[2.1, 1.9, 1.5, 3.5]])
    row = category_rule.columns(a, b, product=True)
    assert row["drier"]["months_in_different_classes"] == 1  # 2.00 against 2.1
    assert row["farther_from_zero"]["months_in_different_classes"] == 1  # 2.00 against 1.9
    assert row["only_the_drier_rule_counts_a_change"] == row["only_the_farther_rule_counts_a_change"] == 1
    assert row["a_printed_percentage_changes"] is False
    with pytest.raises(SystemExit, match="without a value"):
        category_rule.columns(np.array([[np.nan]]), np.array([[1.0]]), product=False)


def test_a_registered_column_that_is_not_reproduced_stops_the_run() -> None:
    row = {"drier": {"median_share": 0.03}}
    category_rule.require_stored("a vs b", "pdsi", row, {"median_share": 0.03, "median_mae": 1.0})
    with pytest.raises(SystemExit, match="median_share is 0.03, the stored value is 0.04"):
        category_rule.require_stored("a vs b", "pdsi", row, {"median_share": 0.04})


def test_the_writer_is_the_last_earlier_division_that_assigned_the_element() -> None:
    reads = {(3, 7): -0.5, (2, 7): -0.5, (0, 9): 0.0}
    assert order_pair.writer(reads, 3, 7) == 1  # division 2 did not assign it either
    assert order_pair.writer(reads, 3, 8) == 2
    assert order_pair.writer(reads, 0, 9) is None  # as storage started
    found = order_pair.distances(order_pair.Run(("a", "b", "c", "d"), {}, reads))
    assert found == {
        "reads": 3,
        "never_written": 1,
        "by_divisions_back": {"1": 1, "2": 1},
        "nonzero_by_divisions_back": {"1": 1, "2": 1},
    }


def test_the_pair_comes_from_the_largest_difference_and_the_read_before_it() -> None:
    cleared = np.zeros((3, 24))
    published = cleared.copy()
    published[2, 5:8] = [0.1, -3.0, 0.2]  # an episode that the read of month 4 starts
    published[1, 15] = 0.3
    reads = {(2, 4): -0.5, (1, 4): -0.5, (2, 2): 0.0, (1, 14): 0.1}
    names = ("0101", "0102", "0103")
    found = order_pair.choose(
        order_pair.Run(names, {"pdsi": published}, reads), order_pair.Run(names, {"pdsi": cleared}, {})
    )
    assert found["pair"] == ["0101", "0103"]
    assert (found["read_in"], found["first_differing_month"], found["last_differing_month"]) == (
        "1895-05",
        "1895-06",
        "1895-08",
    )
    assert found["divisions_back"] == 2


def test_spans_are_half_open() -> None:
    assert order_pair.spans(np.array([True, True, False, True])) == [(0, 2), (3, 4)]
    assert order_pair.spans(np.zeros(3, dtype=bool)) == []


@pytest.fixture(scope="module")
def rules() -> dict[str, Any]:
    return json.loads((STUDIES / "refimpl-31-palmer/results" / category_rule.NAME).read_text())


@pytest.fixture(scope="module")
def orders() -> dict[str, Any]:
    return json.loads((STUDIES / "refimpl-46-pdi-fidelity/results" / order_pair.NAME).read_text())


def test_both_records_are_clean_post_hoc_and_say_that_the_digest_was_not_reproduced(
    rules: dict[str, Any], orders: dict[str, Any]
) -> None:
    for record in (rules, orders):
        assert record["environment"]["git_dirty"] is False
        assert record["post_hoc"] is True
        assert record["arrays"]["stored_record_sha256"] == rebuilt.STORED_SHA256
        assert record["arrays"]["stored_digest_reproduced"] is False
        assert record["arrays"]["largest_difference"]["difference"] < rebuilt.LIMIT


def test_the_registered_category_columns_are_reproduced_exactly(rules: dict[str, Any]) -> None:
    stored = json.loads(category_rule.STORED.read_text())
    assert set(rules["pairs"]) == set(category_rule.PAIRS_M2)
    for pair, indices in rules["pairs"].items():
        assert set(indices) == set(stored[pair]) & set(category_rule.study.INDEXES)
        for index, row in indices.items():
            for key in ("median_share", "median_same_class"):
                assert row["drier"].get(key) == stored[pair][index].get(key)
            net = row["only_the_farther_rule_counts_a_change"] - row["only_the_drier_rule_counts_a_change"]
            old, new = (row[name]["months_in_different_classes"] for name in category_rule.RULES)
            assert new - old == net


def test_a_printed_percentage_changes_only_beside_a_two_decimal_series(rules: dict[str, Any]) -> None:
    rounded = {"nclimdiv", "pdi_f-published"}
    changed = {
        pair for pair, rows in rules["pairs"].items() if any(r["a_printed_percentage_changes"] for r in rows.values())
    }
    assert changed
    assert all(set(pair.split(" vs ")) & rounded for pair in changed)


def test_the_second_division_of_each_order_changes_and_the_first_does_not(orders: dict[str, Any]) -> None:
    pair = orders["all_divisions"]["choice"]["pair"]
    assert [run["order"] for run in orders["runs"]] == [pair, pair[::-1]]
    for run in orders["runs"]:
        first, second = run["order"]
        assert run["divisions"][first]["changed_months"] == []
        found = run["divisions"][second]
        assert found["pdsi"]["months_over_1e-6"] > 0
        assert found["pdsi_episodes"][0]["first"] == found["pdsi"]["first"]
        assert all(e["written_by"] == first and e["value_read"] != 0 for e in found["pdsi_episodes"])
        assert len(found["changed_months"]) >= found["pdsi"]["months_over_1e-6"]


def test_the_run_of_all_divisions_is_that_of_the_stored_isolation(orders: dict[str, Any]) -> None:
    stored = json.loads(order_pair.STORED.read_text())
    found = orders["all_divisions"]
    assert found["pdsi_months_over_1e-6"] == stored["one_process_vs_per_division"]["pdsi"]["months_over_tolerance"]
    reads = found["unassigned_reads"]
    assert (
        reads["reads"] == stored["trace"]["reads"] == reads["never_written"] + sum(reads["by_divisions_back"].values())
    )
    assert sum(reads["nonzero_by_divisions_back"].values()) == stored["trace"]["nonzero"]
