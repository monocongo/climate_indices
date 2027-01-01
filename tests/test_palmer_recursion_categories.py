"""The post hoc categories, single-rule episodes and traces of the two recursions: the class rule and the stored record."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "intercomparison/studies/palmer-recursion-categories"
STORED = ROOT / "docs/research/reference-papers/palmer-recursion-divergence-results-v3.4.1.json"
REPORT = ROOT / "docs/research/reference-papers/palmer-recursion-divergence.md"
ROWS = [17892, 28184, 54266, 81578, 50824, 68154, 37619, 73773, 57827, 32975, 25292]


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
    # Months in each class under the pdi.f rules, from extreme drought to extremely wet.
    assert matrix.sum(axis=1).tolist() == ROWS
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


def _fake_study(masks: dict[tuple[str, ...], list[int]]) -> SimpleNamespace:
    """A study of two rules and one division, with the differing months that each change of rules leaves."""

    def episodes(mask: np.ndarray) -> list[tuple[int, int]]:
        edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
        return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]

    return SimpleNamespace(
        MECH_NAMES=("E", "A"),
        episodes=episodes,
        variant_masks=lambda rules, _: {"0101": np.array(masks.get(rules, [0] * 6), dtype=bool)},
    )


def test_a_rule_removes_an_episode_only_when_no_month_of_its_span_still_differs() -> None:
    base = {"0101": np.array([1, 1, 0, 1, 0, 0], dtype=bool)}  # two episodes
    fake = _fake_study({("E",): [0, 1, 0, 0, 1, 1], ("A",): [1, 1, 0, 1, 0, 0]})
    result = study.single_rules(fake, {}, base)
    assert result["episodes"] == 2
    # Changing E alone shortens the first episode, removes the second, and makes two other months differ.
    assert result["rules"]["E"] == {
        "only_this_changed": {"months_left": 3, "months_new": 2, "episodes_removed": 1},
        "all_but_this_changed": {"months_left": 3, "months_new": 0, "episodes_remaining": 2},
    }
    assert result["rules"]["A"] == {
        "only_this_changed": {"months_left": 3, "months_new": 0, "episodes_removed": 0},
        "all_but_this_changed": {"months_left": 3, "months_new": 2, "episodes_remaining": 1},
    }


def test_months_that_all_the_rules_leave_stop_the_run() -> None:
    fake = _fake_study({("E", "A"): [0, 0, 0, 0, 0, 1]})
    with pytest.raises(SystemExit, match="months still differ after all the rules are changed"):
        study.single_rules(fake, {}, {"0101": np.zeros(6, dtype=bool)})


def test_month_names_count_from_january_1895() -> None:
    assert [study.month_name(index) for index in (0, 11, 249, 1535)] == ["1895-01", "1895-12", "1915-10", "2022-12"]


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


@pytest.fixture(scope="module")
def section() -> str:
    """The report's section on this study."""
    text = REPORT.read_text(encoding="utf-8").split("\n### Post hoc: categories, single changes and traces\n")[1]
    return text.split("\n## ")[0]


def _table(section: str, header: str) -> list[list[int]]:
    """The numbers of the table whose first heading is ``header``, without its column of names."""
    rows = section[section.index(f"| {header} |") :].split("\n\n")[0].splitlines()[2:]
    return [[int(cell.replace(",", "")) for cell in row.strip("| ").split("|")[1:]] for row in rows]


def test_the_report_prints_the_stored_tables(record: dict[str, Any], section: str) -> None:
    assert _table(section, "`pdi.f` rules ↓, Wells rules →") == record["category_matrix"]["months"]
    rules = record["single_rules"]["rules"]
    assert _table(section, "Rule") == [
        [only["months_left"], only["episodes_removed"], but["months_left"], but["episodes_remaining"]]
        for only, but in (
            (rules[n]["only_this_changed"], rules[n]["all_but_this_changed"]) for n in "E A C T Tol".split()
        )
    ]


def test_the_report_prints_the_stored_values(record: dict[str, Any], section: str) -> None:
    rules = record["single_rules"]["rules"]
    only, but = ({n: rules[n][k] for n in rules} for k in ("only_this_changed", "all_but_this_changed"))
    changes = record["category_changes"]
    divisions = changes["by_division"]
    highest = max(divisions, key=lambda d: divisions[d]["established_share"])
    unchanged = sum(row["established_changed"] == 0 for row in divisions.values())
    wet = {row["month"]: row for row in record["traces"]["0501"]["months"]}
    example = {row["month"]: row for row in record["traces"]["0101"]["months"]}
    for text in (
        f"only E changed, {only['E']['months_new']} of the {only['E']['months_left']:,} months are new",
        f"only A changed, {only['A']['months_new']} of the {only['A']['months_left']:,}",
        f"{but['E']['months_new']} for E, {but['A']['months_new']} for A, {but['C']['months_new']} of the "
        f"{but['C']['months_left']} for C and {but['T']['months_new']} for T",
        f"{changes['established']['changed']} of {changes['established']['months']:,} "
        f"({changes['established']['share']:.2%})",
        f"In {unchanged} divisions no such month changes class; "
        f"the highest share is {divisions[highest]['established_share']:.1%} ({highest})",
        f"{record['over']['0.005']:,} months differ by more than 0.005, and {record['over']['0.05']:,} by more than 0.05",
        "{:.3f} under the `pdi.f` rules and {:.3f} under the Wells rules".format(
            *(wet["1915-10"][side]["end_probability"] for side in ("pdi", "wells"))
        ),
        f"{wet['1917-09']['wells']['end_probability']:.3f} under the Wells rules",
        f"{wet['1915-10']['pdi']['pdsi']:.3f} under one set of rules and "
        f"−{-wet['1915-10']['wells']['pdsi']:.3f} under the other",
        f"January 1919, at −{-example['1919-01']['wells']['x3']:.3f}",
        "May 1919, at {:.3f} and {:.3f}".format(*(example["1919-05"][side]["x3"] for side in ("pdi", "wells"))),
        "{:.3f} against {:.3f}".format(*(example["1920-09"][side]["x3"] for side in ("pdi", "wells"))),
    ):
        assert text in section
    assert [n for n in rules if only[n]["months_new"] or but[n]["months_new"]] == ["A", "C", "E", "T"]
    assert only["C"]["months_new"] == only["T"]["months_new"] == 0


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small repository that stands for the checkout, with its one commit as the tag."""
    (tmp_path / "input").mkdir()
    (tmp_path / "input/z.txt").write_text("1\n", encoding="utf-8")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
    study.git(tmp_path, "init", "-q", "--object-format=sha1")  # the real repository's
    study.git(tmp_path, "add", "input")
    study.git(tmp_path, *identity, "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "tag")
    monkeypatch.setattr(study, "TAG_COMMIT", study.git(tmp_path, "rev-parse", "HEAD").strip())
    monkeypatch.setattr(study, "PINNED", ("input",))
    return tmp_path


def test_a_checkout_of_the_tag_is_accepted(checkout: Path) -> None:
    study.verify_checkout(checkout)


def test_a_checkout_with_converted_line_ends_is_accepted(checkout: Path) -> None:
    study.git(checkout, "config", "core.autocrlf", "true")
    (checkout / "input/z.txt").write_bytes(b"1\r\n")
    study.verify_checkout(checkout)


def test_a_replacement_ref_does_not_hide_a_change(checkout: Path) -> None:
    tag_blob = study.git(checkout, "rev-parse", "HEAD:input/z.txt").strip()
    tag_tree = study.git(checkout, "rev-parse", "HEAD^{tree}").strip()
    (checkout / "input/z.txt").write_text("2\n", encoding="utf-8")
    study.git(checkout, "add", "input")
    study.git(checkout, "replace", tag_tree, study.git(checkout, "write-tree").strip())
    assert study.git(checkout, "rev-parse", "HEAD:input/z.txt").strip() == tag_blob
    with pytest.raises(SystemExit, match="differs from v3.4.1"):
        study.verify_checkout(checkout)


def test_a_changed_input_is_refused_even_when_git_assumes_it_unchanged(checkout: Path) -> None:
    study.git(checkout, "update-index", "--assume-unchanged", "input/z.txt")
    (checkout / "input/z.txt").write_text("2\n", encoding="utf-8")
    assert study.git(checkout, "status", "--porcelain") == ""
    with pytest.raises(SystemExit, match=r"input/z.txt in .* differs from v3.4.1"):
        study.verify_checkout(checkout)
    (checkout / "input/z.txt").unlink()
    with pytest.raises(SystemExit, match="input/z.txt is missing"):
        study.verify_checkout(checkout)


def test_a_clean_filter_does_not_hide_a_change(checkout: Path) -> None:
    (checkout / ".git/info").mkdir(exist_ok=True)
    (checkout / ".git/info/attributes").write_text("*.txt filter=x\n", encoding="utf-8")
    study.git(checkout, "config", "filter.x.clean", "echo 1")  # git would hash every text file as the tag's "1"
    (checkout / "input/z.txt").write_text("2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="differs from v3.4.1"):
        study.verify_checkout(checkout)


def test_git_reads_the_named_repository_and_not_one_from_the_environment(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DIR", str(checkout / "no-such-repository"))
    assert study.git(checkout, "rev-parse", "HEAD").strip() == study.TAG_COMMIT


def test_another_revision_is_refused(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "TAG_COMMIT", "0" * 40)
    with pytest.raises(SystemExit, match="not at v3.4.1"):
        study.verify_checkout(checkout)


@pytest.mark.parametrize("failing", ["rev-parse", "status"])
def test_a_failed_git_query_is_not_a_clean_harness(failing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        failed = failing in command
        return subprocess.CompletedProcess(command, 128 if failed else 0, "", "not a git repository" if failed else "")

    monkeypatch.setattr(study.subprocess, "run", run)
    with pytest.raises(SystemExit, match=f"git {failing} failed .* not a git repository"):
        study.harness_commit(allow_dirty=False)


def test_an_uncommitted_harness_is_refused_or_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def git(_: Path, *arguments: str) -> str:
        asked.extend(arguments)
        return " M file\n" if arguments[0] == "status" else "c0ffee\n"

    monkeypatch.setattr(study, "git", git)
    with pytest.raises(SystemExit, match="commit this script and contract.py first"):
        study.harness_commit(allow_dirty=False)
    assert study.harness_commit(allow_dirty=True) == {"git_commit": "c0ffee", "git_dirty": True}
    assert {str(STUDY / "categories.py"), str(ROOT / "intercomparison/contract.py"), str(STORED)} <= set(asked)


def test_an_edited_baseline_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any]) -> None:
    assert study.read_stored() == stored
    edited = tmp_path / STORED.name
    edited.write_bytes(STORED.read_bytes().replace(b'"0.5": 7048', b'"0.6": 7048'))
    monkeypatch.setattr(study, "STORED", edited)
    with pytest.raises(SystemExit, match="not the file recorded as R50"):
        study.read_stored()


def test_a_trial_run_cannot_replace_the_committed_record(capsys: pytest.CaptureFixture[str]) -> None:
    for out in ([], ["--out", str(study.RECORD)]):
        arguments = ["--checkout", str(ROOT), "--allow-dirty", *out]
        with pytest.raises(SystemExit):
            study.main(arguments)
        assert "must not replace the committed record" in capsys.readouterr().err


def test_no_run_can_replace_the_stored_baseline(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        study.main(["--checkout", str(ROOT), "--allow-dirty", "--out", str(STORED)])
    assert "must not replace the stored baseline" in capsys.readouterr().err


def test_a_checkout_changed_during_the_run_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def changed(_: Path) -> None:
        raise SystemExit("differs from v3.4.1")

    monkeypatch.setattr(study, "harness_commit", lambda _: {})
    monkeypatch.setattr(study, "load_study", lambda _: None)
    monkeypatch.setattr(study, "compute", lambda *_: {})
    monkeypatch.setattr(study, "verify_checkout", changed)
    out = tmp_path / "categories.json"
    with pytest.raises(SystemExit, match="differs"):
        study.main(["--checkout", str(ROOT), "--out", str(out)])
    assert not out.exists()


def test_a_run_that_does_not_give_a_stored_value_stops() -> None:
    with pytest.raises(SystemExit, match="episodes: this run gives 1, the stored v3.4.1 results give 2"):
        study.require_equal("episodes", 1, 2)
