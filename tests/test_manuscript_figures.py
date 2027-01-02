"""The manuscript figure and table pipeline renders committed result stores reproducibly (REFIMPL-40)."""

from __future__ import annotations

import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import math
import re
import shutil
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("matplotlib")

FIGURES = Path(__file__).resolve().parent.parent / "intercomparison" / "figures"


def _load(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, FIGURES / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load("manuscript_figures_make", "make.py")  # puts intercomparison/figures on sys.path
check_numbers = _load("manuscript_figures_check_numbers", "check_numbers.py")
pipeline = sys.modules["_pipeline"]

# Manuscript 2 reports the standard family only (maintainer decision of 2026-12-18).
STANDARD_PAIRS = (
    "library-native/pdsi vs library-python/pdsi",
    "library-python/pdsi vs pdi_f-supplied-dp",
    "library-python/pdsi vs pdi_f-supplied-sp",
    "library-python/pdsi vs pdi_f-published",
    "library-python/pdsi vs jonking93",
    "library-python/pdsi vs nclimdiv",
    "pdi_f-supplied-dp vs nclimdiv",
    "pdi_f-published vs nclimdiv",
    "jonking93 vs nclimdiv",
)
SELF_CALIBRATING = ("scpdsi", "ktripa", "wells-oracle")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("manuscript-2")
    make.build(out)
    return out


def _entries(out: Path) -> dict[str, Any]:
    return json.loads((out / "numbers.json").read_text(encoding="utf-8"))["entries"]


def test_committed_outputs_are_current(built: Path) -> None:
    """Figures, tables and ledger are compared byte for byte.

    The ledger records the checksum of each source it reads, so editing palmer-comparison.md also
    makes it stale.
    """
    stale = make.differences(make.OUT, built)
    assert stale == [], f"stale {stale}: run `uv run python intercomparison/figures/make.py`"


def test_every_output_renders_byte_identically_twice(built: Path, tmp_path: Path) -> None:
    make.build(tmp_path)
    assert {
        "figures/figure1-stage-chain.pdf",
        "figures/figure2-months-from-end.pdf",
        "figures/figure3-max-d-ecdf.pdf",
        "figures/figure4-divergence-rate.pdf",
        "figures/figure5-performance-grid.pdf",
        "figures/figure-conus-drought-month.pdf",
        "figures/figure-conus-division-difference.pdf",
        "figures/figure-division-0101-divergence.pdf",
    } <= {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.pdf")}
    assert {"tables/table6-parity.tex", "tables/table7-performance.tex"} <= {
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.tex")
    }
    assert make.differences(built, tmp_path) == []


def test_check_reports_a_stale_or_missing_output_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "manuscript-2"
    shutil.copytree(make.OUT, out)
    (out / "draft.tex").write_text("hand-written", encoding="utf-8")  # not a generated output
    assert make.main(["--check", "--out", str(out)]) == 0
    table = out / "tables" / "table3-first-stage.tex"
    stale = table.read_text(encoding="utf-8").replace("PDSI 310", "PDSI 311", 1)
    table.write_text(stale, encoding="utf-8")
    (out / "tables" / "left-over.tex").write_text("old", encoding="utf-8")
    (out / "numbers.tex").unlink()
    assert make.main(["--check", "--out", str(out)]) == 1
    assert "numbers.tex, tables/left-over.tex, tables/table3-first-stage.tex" in capsys.readouterr().err
    assert table.read_text(encoding="utf-8") == stale
    assert not (out / "numbers.tex").exists()


def test_a_run_replaces_the_outputs_only_when_every_render_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "manuscript-2"
    shutil.copytree(make.OUT, out)
    (out / "tables" / "left-over.tex").write_text("old", encoding="utf-8")
    before = tmp_path / "before"
    shutil.copytree(out, before)
    monkeypatch.setattr(make, "OUT", out)
    with monkeypatch.context() as patch:
        patch.setattr(make, "MODULES", (make.MODULES[0], "m2_missing"))
        with pytest.raises(ModuleNotFoundError):
            make.main([])
    assert make.differences(before, out) == []
    mode = out.stat().st_mode
    assert make.main([]) == 0
    assert not (out / "tables" / "left-over.tex").exists()
    assert out.stat().st_mode == mode


@pytest.mark.parametrize("link", [".", "tables", "numbers.json"])
def test_generation_refuses_linked_outputs(
    link: str, built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "manuscript-2"
    target = tmp_path / "outside"
    if link != ".":
        out.mkdir()
    if link == "numbers.json":
        target.write_text("original", encoding="utf-8")
    else:
        target.mkdir()
    (out / link).symlink_to(target, target_is_directory=target.is_dir())
    monkeypatch.setattr(make, "OUT", out)
    monkeypatch.setattr(make, "build", lambda path: shutil.copytree(built, path))
    with pytest.raises(SystemExit, match="symlink"):
        make.main([])
    assert (out / link).is_symlink()
    if target.is_dir():
        assert not list(target.iterdir())
    else:
        assert target.read_text(encoding="utf-8") == "original"


def test_generation_restores_previous_outputs_on_install_failure(
    built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "manuscript-2"
    shutil.copytree(built, out)
    (out / "tables" / "old.tex").write_text("old", encoding="utf-8")
    (out / "draft.tex").write_text("hand-written", encoding="utf-8")
    monkeypatch.setattr(make, "OUT", out)
    monkeypatch.setattr(make, "build", lambda path: shutil.copytree(built, path))
    rename = Path.rename

    def fail_last(path: Path, destination: Path) -> Path:
        if path.name == "numbers.tex" and destination == out / path.name:
            raise OSError("cannot install ledger")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_last)
    with pytest.raises(OSError, match="cannot install ledger"):
        make.main([])
    assert make.differences(built, out) == ["tables/old.tex"]
    assert (out / "draft.tex").read_text(encoding="utf-8") == "hand-written"


def test_out_without_check_is_refused(tmp_path: Path) -> None:
    (tmp_path / "tables").mkdir()
    with pytest.raises(SystemExit):
        make.main(["--out", str(tmp_path)])
    assert (tmp_path / "tables").is_dir()


def test_ledger_max_d_agrees_with_the_per_division_metrics(built: Path) -> None:
    """Table 4's maximum (exploratory.json) equals the largest row 5 ``d`` in metrics.json.gz, a separate store."""
    metrics = json.loads(gzip.decompress((pipeline.RESULTS31 / "metrics.json.gz").read_bytes()))
    largest: dict[str, float] = defaultdict(float)
    for record in metrics["records"]:
        if record["row"] == 5 and record["options"]["stage"] == "pdsi":
            pair = record["options"]["pair"]
            largest[pair] = max(largest[pair], record["values"]["d"])
    summary = json.loads((pipeline.RESULTS31 / "exploratory.json").read_bytes())
    assert set(largest) == set(pipeline.PAIRS31)
    assert {pair: result["pdsi"]["max_d"] for pair, result in summary.items()} == largest
    entries = _entries(built)
    for pair in STANDARD_PAIRS:
        assert entries[f"agree-{pipeline.slug(pair)}-pdsi-max-d"]["value"] == largest[pair]


def test_table4_says_category_and_not_the_registered_same_class_criterion(built: Path) -> None:
    """Table 2 uses "same class" for the registered d <= 1e-6 criterion, so Table 4 says "category"."""
    table = (built / "tables" / "table4-agreement.tex").read_text(encoding="utf-8")
    assert r"\shortstack[r]{Category\\change (\%)} & \shortstack[r]{Same category,\\nClimDiv (\%)}" in table
    assert "class" not in table.lower()


def test_the_manuscript_pairs_are_the_standard_family() -> None:
    assert pipeline.PAIRS_M2 == STANDARD_PAIRS


def test_tables_and_ledger_leave_out_the_self_calibrating_index(built: Path) -> None:
    """Manuscript 2 reports the standard family only; Table 2 names the registered hypotheses it does not show."""
    for name in ("table1-implementations", "table3-first-stage", "table4-agreement"):
        text = (built / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        assert not [word for word in SELF_CALIBRATING if word in text], name
    table1 = (built / "tables" / "table1-implementations.tex").read_text(encoding="utf-8")
    assert "\\texttt{library-python/pdsi} & " in table1
    entries = _entries(built)
    assert "runs" not in entries
    assert not any(key.startswith(("h1c-", "h1d-", "h2d-", "h4a-", "h4b-")) for key in entries)
    assert {"h1b-z-pdsi-max-d", "h2c-pdsi-pdsi-max-d"} <= entries.keys()
    assert not [
        key
        for key, entry in entries.items()
        if any(word in key + entry.get("metric", entry.get("derived", "")) for word in SELF_CALIBRATING)
    ]
    lines = (built / "tables" / "table2-hypotheses.tex").read_text(encoding="utf-8").splitlines()
    *rows, note = lines[lines.index("\\midrule") + 1 : lines.index("\\bottomrule")]
    assert [row.split(" & ")[0] for row in rows] == ["H1a", "H1b", "H2a", "", "", "H2b", "", "H2c", "", "", "H3"]
    assert not [row for row in rows if any(word in row for word in SELF_CALIBRATING)]
    assert "(H1c, H1d, H2d, H4a, H4b)" in note
    assert "rows of H1b and H2c," in note


def _drawn(module: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The figure ``module`` renders, caught before it is written."""
    figure = importlib.import_module(module)
    drawn: list[Any] = []
    monkeypatch.setattr(figure, "save", lambda fig, out, name: drawn.append(fig))
    figure.render(tmp_path, pipeline.Ledger())
    return drawn[0]


def test_fig1_draws_the_standard_pairs_and_the_stages_they_expose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ax = _drawn(module="m2_fig1_stage_chain", tmp_path=tmp_path, monkeypatch=monkeypatch).axes[0]
    assert [label.get_text() for label in ax.get_yticklabels()] == list(STANDARD_PAIRS)
    stages = "PR PRO PL R TL ET RO $\\alpha$ $\\beta$ $\\gamma$ $\\delta$ $T$ $d$ $K'$ $K$ $Z$ dur PDSI PHDI PMDI"
    assert [label.get_text() for label in ax.get_xticklabels()] == stages.split()  # no "$Z$ (final)" column


def test_fig2_draws_both_runs_by_year_from_the_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ax = _drawn(module="m2_fig2_months_from_end", tmp_path=tmp_path, monkeypatch=monkeypatch).axes[0]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "Registered run (one process): 11,667 months",
        "One process per division: 177 months",
    ]
    assert [text.get_text() for text in ax.texts] == [" ← last 24 months"]  # beside the dotted line at 2 years
    stored = _store("intercomparison/studies/refimpl-31-palmer/results/exploratory-pdi-per-process.json")["pdsi"]
    runs = ("registered_single_process_vs_library", "one_process_per_division_vs_library")
    for patch, name in zip(ax.patches, runs, strict=True):
        values = patch.get_data().values
        histogram = stored[name]["months_by_month_from_end"]
        assert patch.get_data().baseline is None  # a year with no difference is blank, not a line down to zero
        years = [sum(histogram[i : i + 12]) for i in range(0, len(histogram), 12)]  # years[0]: the last year
        np.testing.assert_array_equal(values, [n if n else np.nan for n in years])  # a year with none is masked
        assert np.nansum(values) == stored[name]["months"]  # none is lost


HISTOGRAM = "months_by_month_from_end"
REGISTERED, PER_PROCESS = "registered_single_process_vs_library", "one_process_per_division_vs_library"


@pytest.mark.parametrize(("first", "second"), [(0.5, 1.5), (True, 1), (None, 1), (2, 0)])
def test_fig2_rejects_impossible_monthly_counts(first: Any, second: Any) -> None:
    fig2 = importlib.import_module("m2_fig2_months_from_end")
    histogram = [0] * fig2.RECORD_MONTHS
    histogram[0], histogram[12] = first, second  # one division can contribute at most once per month
    series = {HISTOGRAM: histogram, "months": 2, "months_in_last_24": 2, "divisions": 1}
    with pytest.raises(SystemExit, match=REGISTERED):
        fig2._per_year(REGISTERED, series)


def _total_off(series: dict[str, Any]) -> None:
    series[HISTOGRAM][100] += 1  # outside the last 24 months, so only the total is wrong


def _last_24_off(series: dict[str, Any]) -> None:
    histogram = series[HISTOGRAM]
    i = next(i for i, count in enumerate(histogram[:24]) if count)  # keep the decremented count nonnegative
    histogram[i] -= 1
    histogram[24] += 1  # the total is unchanged


def _partial_year(series: dict[str, Any]) -> None:
    series[HISTOGRAM].append(0)


def _truncated_with_both_totals_kept(series: dict[str, Any]) -> None:
    del series[HISTOGRAM][24:]  # the per-process run's 177 months are all in its first 24 elements


def _negative_with_both_totals_kept(series: dict[str, Any]) -> None:
    histogram = series[HISTOGRAM]
    i = histogram.index(0, 24)  # a month with no difference, outside the last 24 months
    histogram[i] -= 1
    histogram[i + 1] += 1


def _empty_run_without_a_histogram(series: dict[str, Any]) -> None:
    series.update(months=0, months_in_last_24=0, **{HISTOGRAM: []})


def _missing_histogram(series: dict[str, Any]) -> None:
    del series[HISTOGRAM]


def _null_histogram(series: dict[str, Any]) -> None:
    series[HISTOGRAM] = None


def _missing_months(series: dict[str, Any]) -> None:
    del series["months"]


@pytest.mark.parametrize(
    ("run", "damage"),
    [
        (REGISTERED, _total_off),
        (REGISTERED, _last_24_off),
        (REGISTERED, _partial_year),
        (PER_PROCESS, _truncated_with_both_totals_kept),
        (REGISTERED, _negative_with_both_totals_kept),
        (REGISTERED, _empty_run_without_a_histogram),
        (REGISTERED, _missing_histogram),
        (REGISTERED, _null_histogram),
        (REGISTERED, _missing_months),
    ],
    ids=["total", "last-24", "partial-year", "truncated", "negative", "empty", "no-histogram", "null", "no-months"],
)
def test_fig2_refuses_a_histogram_that_does_not_add_up(run: str, damage: Any, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    source = pipeline.RESULTS31 / "exploratory-pdi-per-process.json"
    damage(ledger.json(source, pipeline.STUDY31)["pdsi"][run])
    fig2 = importlib.import_module("m2_fig2_months_from_end")
    with pytest.raises(SystemExit, match=run):
        fig2.render(tmp_path, ledger)


def test_fig3_draws_the_standard_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = _drawn(module="m2_fig3_max_d_ecdf", tmp_path=tmp_path, monkeypatch=monkeypatch)
    between, against = ([text.get_text() for text in ax.get_legend().get_texts()] for ax in fig.axes)
    assert between[:-1] == list(STANDARD_PAIRS[1:5])
    assert between[-1].endswith(":\n" + STANDARD_PAIRS[0])
    assert against == list(STANDARD_PAIRS[5:])


def _store(name: str) -> Any:
    data = (pipeline.ROOT / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def _pointed_at(entry: dict[str, Any]) -> Any:
    """The source value a ledger entry's dotted ``metric`` names, or the length of a container."""
    node, parts = _store(entry["source"]), entry["metric"].split(".")
    while parts:
        if isinstance(node, list):
            node, parts = node[int(parts[0])], parts[1:]
            continue
        # a name can hold a dot itself, such as the limit "0.5"
        size = next(n for n in range(1, len(parts) + 1) if ".".join(parts[:n]) in node)
        node, parts = node[".".join(parts[:size])], parts[size:]
    return len(node) if isinstance(node, (dict, list)) else node


def test_ledger_entries_cite_hashed_sources_and_the_study_manifest(built: Path) -> None:
    doc = json.loads((built / "numbers.json").read_text(encoding="utf-8"))
    assert doc["entries"]["h3-share-percent"]["text"] == "6.286"
    for key, entry in doc["entries"].items():
        if "metric" in entry:  # a stored value: the dotted path names it in the source
            assert entry["source"] in doc["sources"], key
            assert "derived" not in entry, key
            assert _pointed_at(entry) == entry["value"], key
        else:  # a derived value names what it was computed from; test_derived_entries_are_recomputed checks the value
            assert entry["derived"], key
            assert set(entry["sources"]) <= set(doc["sources"]), key
            assert "source" not in entry, key
    study = doc["studies"][pipeline.STUDY31]
    assert study["manifest_sha256"] == doc["sources"][study["manifest"]]["sha256"]
    assert study["preregistration"]["tag"] == "prereg/1633-1"
    # Each store's recorded harness commit is that store's own, not the study's.
    for name, source in doc["sources"].items():
        if "harness_commit" in source:
            stored = _store(name)
            assert source["harness_commit"] == (stored.get("harness_commit") or stored["harness"]["git_commit"]), name


@pytest.mark.parametrize(
    "pair", [STANDARD_PAIRS[0], "library-native/scpdsi vs library-python/scpdsi"], ids=["drawn", "not-drawn"]
)
def test_fig1_refuses_a_class_name_outside_the_registered_vocabulary(pair: str, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    source = pipeline.RESULTS31 / "attribution.json"
    attribution = copy.deepcopy(ledger.json(source, pipeline.STUDY31))
    stage = attribution[pair]["compared_stages"][0]
    counts = attribution[pair]["class_counts"][stage]
    counts["renamed"] = counts.pop(next(iter(counts)))
    ledger._parsed[pipeline.rel(source)] = attribution
    fig1 = importlib.import_module("m2_fig1_stage_chain")
    with pytest.raises(SystemExit, match="not the registered difference classes"):
        fig1.render(tmp_path, ledger)


def test_fig1_refuses_incomplete_counts_for_an_omitted_pair(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    attribution = ledger.json(pipeline.RESULTS31 / "attribution.json", pipeline.STUDY31)
    attribution["library-python/scpdsi vs ktripa"]["class_counts"]["z"].clear()
    fig1 = importlib.import_module("m2_fig1_stage_chain")
    with pytest.raises(SystemExit, match="class counts"):
        fig1.render(tmp_path, ledger)


def test_fig3_refuses_a_zero_outside_the_two_backend_pairs(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    source = pipeline.RESULTS31 / "metrics.json.gz"
    metrics = copy.deepcopy(ledger.json(source, pipeline.STUDY31))
    record = next(
        record
        for record in metrics["records"]
        if record["row"] == 5
        and record["options"].get("stage") == "pdsi"
        and record["options"]["pair"] == pipeline.PAIRS31[2]
    )
    record["values"]["d"] = 0.0
    ledger._parsed[pipeline.rel(source)] = metrics
    fig3 = importlib.import_module("m2_fig3_max_d_ecdf")
    with pytest.raises(SystemExit, match="d = 0 are no longer exactly"):
        fig3.render(tmp_path, ledger)


def test_study31_refuses_metrics_that_cite_another_manifest() -> None:
    ledger = pipeline.Ledger()
    ledger.json(pipeline.RESULTS31 / "metrics.json.gz", pipeline.STUDY31)["manifest_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="does not cite"):
        pipeline.study31(ledger)


def test_table2_refuses_a_report_verdict_that_differs_from_verdicts_json(tmp_path: Path) -> None:
    table2 = importlib.import_module("m2_table2_hypotheses")
    ledger = pipeline.Ledger()
    h3 = ledger.json(pipeline.RESULTS31 / "verdicts.json", pipeline.STUDY31)["hypotheses"]["H3"]
    h3["passed"] = not h3["passed"]
    with pytest.raises(SystemExit, match="differs from verdicts.json"):
        table2.render(tmp_path, ledger)


@pytest.mark.parametrize(("hid", "field"), [("H1a", "pair"), ("H1c", "stage"), ("H1c", "criterion")])
def test_table2_validates_rows_before_filtering(tmp_path: Path, hid: str, field: str) -> None:
    ledger = pipeline.Ledger()
    hypotheses = ledger.json(pipeline.RESULTS31 / "verdicts.json", pipeline.STUDY31)["hypotheses"]
    hypotheses[hid]["rows"][0][field] = "unknown"
    table2 = importlib.import_module("m2_table2_hypotheses")
    with pytest.raises(SystemExit, match=hid):
        table2.render(tmp_path, ledger)


def test_table3_refuses_unknown_stages_for_an_omitted_pair(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    attribution = ledger.json(pipeline.RESULTS31 / "verdicts.json", pipeline.STUDY31)["attribution"]
    attribution["library-python/scpdsi vs ktripa"]["by_first_differing_stage"] = {"unknown": 344}
    table3 = importlib.import_module("m2_table3_first_stage")
    with pytest.raises(SystemExit, match="unknown"):
        table3.render(tmp_path, ledger)


def test_table2_escapes_the_h3_criterion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = pipeline.Ledger()
    report = ledger.text(pipeline.REPORT31, pipeline.STUDY31).replace("rate and maximum", "rate & maximum")
    monkeypatch.setattr(ledger, "text", lambda path, study: report)
    importlib.import_module("m2_table2_hypotheses").render(tmp_path, ledger)
    table = tmp_path / "tables" / "table2-hypotheses.tex"
    assert r"rate \& maximum" in table.read_text(encoding="utf-8")


def test_ledger_refuses_bad_duplicate_and_unread_keys(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    source = pipeline.RESULTS31 / "verdicts.json"
    with pytest.raises(SystemExit, match="was not read"):
        ledger.add("h3-months", 1, "1", source, "hypotheses.H3.months")
    ledger.json(source, pipeline.STUDY31)
    ledger.add("h3-months", 1, "1", source, "hypotheses.H3.months")
    with pytest.raises(SystemExit, match="duplicate"):
        ledger.add("h3-months", 1, "1", source, "hypotheses.H3.months")
    with pytest.raises(SystemExit, match="lower-case"):
        ledger.add("H3_months", 1, "1", source, "hypotheses.H3.months")


@pytest.mark.parametrize(
    "commit",
    ["0" * 40, "9a636117577f476a93f206897fb91dc94d4eddc2"],
    ids=["unknown", "listed-for-jonking93"],
)
def test_table1_refuses_a_recorded_pin_the_preregistration_does_not_list(tmp_path: Path, commit: str) -> None:
    table1 = importlib.import_module("m2_table1_implementations")
    ledger = pipeline.Ledger()
    inputs = pipeline.RESULTS31 / "inputs.json"
    changed = copy.deepcopy(ledger.json(inputs, pipeline.STUDY31))
    changed["runs"]["ktripa"]["upstream_commit"] = commit
    ledger._parsed[pipeline.rel(inputs)] = changed
    with pytest.raises(SystemExit, match="does not list"):
        table1.render(tmp_path, ledger)


def test_table1_keeps_only_pdsi_when_the_run_separator_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = pipeline.Ledger()
    prereg = ledger.text(pipeline.PREREG31, pipeline.STUDY31).replace(", `/scpdsi`", ",  `/scpdsi`")
    monkeypatch.setattr(ledger, "text", lambda path, study: prereg)
    importlib.import_module("m2_table1_implementations").render(tmp_path, ledger)
    table = Path("tables/table1-implementations.tex")
    assert (tmp_path / table).read_bytes() == (make.OUT / table).read_bytes()


def test_table1_rejects_non_hexadecimal_commit_text(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    for run in ledger.json(pipeline.RESULTS31 / "inputs.json", pipeline.STUDY31)["runs"].values():
        run["git_commit"] = "bad%hash"
    table1 = importlib.import_module("m2_table1_implementations")
    with pytest.raises(SystemExit, match="invalid run"):
        table1.render(tmp_path, ledger)


@pytest.mark.parametrize(
    ("value", "digits", "text"),
    [
        (0.0, 3, "0"),
        (0.0028041, 2, "0.0028"),
        (9.996, 3, "10.0"),
        (38.3389, 3, "38.3"),
        (12345.0, 3, "12300"),
        (4.2162e-12, 3, r"\ensuremath{4.22\times10^{-12}}"),
    ],
)
def test_sig(value: float, digits: int, text: str) -> None:
    assert pipeline.sig(value, digits) == text


@pytest.mark.parametrize(("share", "text"), [(0.0, "0"), (0.0032552, "0.33"), (0.972, "97.2"), (0.0683, "6.8")])
def test_pct(share: float, text: str) -> None:
    assert pipeline.pct(share) == text


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, True), (-1.5, True), (1e300, True), (True, False), (None, False), ("1", False)]
    + [(math.nan, False), (math.inf, False), (-math.inf, False)],
)
def test_is_number_takes_finite_numbers_only(value: Any, expected: bool) -> None:
    assert pipeline.is_number(value) is expected


LEDGER = {
    "h3-share-percent": {"text": "6.286"},
    "months": {"text": "11,667"},
    "tiny": {"text": r"\ensuremath{4.22\times10^{-12}}"},
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"The rate is \ledger{h3-share-percent}\% over \ledger{months} months~\citep{palmer1965}.", []),
        # a typed number fails even when the ledger prints the same digits
        (r"The rate is 6.286\%.", ["line 1: 6.286 is typed, not a ledger key"]),
        ("% ledger-allow: 6.286\nThe rate is 6.286\\%.", []),
        (r"Section~\ref{sec:2} and Fig.~\ref{fig:3}, H1a, H2b and rung P0.", []),
        ("% ledger-allow: 1931 1990\nCalibration Period 1931--1990.", []),
        ("A comment % with 42 in it", []),
        (r"\includegraphics[width=0.5\textwidth]{figures/figure3.pdf}", []),
        (r"\ledger{nope}", ["line 1: unknown ledger key 'nope'"]),
        (r"\ledger {nope}", ["line 1: unknown ledger key 'nope'"]),
        ("ok\n\\pending{months}", [r"line 2: ledger key 'months' exists: write \ledger{months}"]),
        (r"\pending {months}", [r"line 1: ledger key 'months' exists: write \ledger{months}"]),
        (r"\pending{later}", []),
        ("% \\pending{months}", []),
        (
            "\\ledger% wrapped\n {nope} and 42",
            ["line 1: unknown ledger key 'nope'", "line 2: 42 is typed, not a ledger key"],
        ),
        ("\\ledger\n{months} and \\ref {fig:42}, \\citep[see]\n{year:1985}", []),
        (r"\ledger{months}\% \\% 42 and \ledger{nope}", []),
        (r"\ledger{months}\% and 42", ["line 1: 42 is typed, not a ledger key"]),
        ("ok\nthe largest difference is 3.87", ["line 2: 3.87 is typed, not a ledger key"]),
        (
            "% ledger-allow: 4.22e-12\n$4.22\\times10^{-12}$ and $4.2\\times10^{-12}$",
            ["line 2: 4.2e-12 is typed, not a ledger key"],
        ),
        ("12 months", ["line 1: 12 is typed, not a ledger key"]),
        ("11,676 months", ["line 1: 11,676 is typed, not a ledger key"]),
        (r"differences reach $\approx3.87$", ["line 1: 3.87 is typed, not a ledger key"]),
        (
            "the 2.5th percentile, p < .05",
            ["line 1: 2.5 is typed, not a ledger key", "line 1: .05 is typed, not a ledger key"],
        ),
        ("$-6.286$ and -6.286", ["line 1: -6.286 is typed, not a ledger key"] * 2),
        ("$-$6.286, \\textminus 6.286, \u22126.286", ["line 1: -6.286 is typed, not a ledger key"] * 3),
        (r"$- 6.286$, $-\,6.286$", ["line 1: -6.286 is typed, not a ledger key"] * 2),
        (
            r"6.286e+3, 6.286E3, \num{1e+7}",
            [f"line 1: {number} is typed, not a ledger key" for number in ("6.286e+3", "6.286E3", "1e+7")],
        ),
        ("% ledger-allow: 6.286\n$x\\, - 6.286$, $x~-~6.286$", []),
        ("% ledger-allow: 1931 1990\n1931 - 1990", []),
        (r"\hyperref[tab:2]{a gap of 3.87}", ["line 1: 3.87 is typed, not a ledger key"]),
        (r"$x_1\times10^{3}$", ["line 1: 10 is typed, not a ledger key", "line 1: 3 is typed, not a ledger key"]),
        (r"$\le1\times10^{-6}$", ["line 1: 1e-6 is typed, not a ledger key"]),
        ("% ledger-allow: 10 3\n$6.286\\times10^{+3}$", ["line 2: 6.286e3 is typed, not a ledger key"]),
        # two backslashes are a row break, so the word after them is no command; a third starts one
        (r"\\pending{months}", []),
        (r"\\\pending{months}", [r"line 1: ledger key 'months' exists: write \ledger{months}"]),
        (r"\\ledger{nope}", []),
        (r"\\\ledger{nope}", ["line 1: unknown ledger key 'nope'"]),
        (r"\\ref{999}", ["line 1: 999 is typed, not a ledger key"]),
        (r"\\\ref{999}", []),
    ],
)
def test_check_numbers(text: str, expected: list[str]) -> None:
    assert check_numbers.problems(text, LEDGER) == expected


def test_check_numbers_reports_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger, draft = tmp_path / "numbers.json", tmp_path / "draft.tex"
    args = [str(draft), "--ledger", str(ledger)]
    ledger.write_text('{"entries": {"months": {}}}', encoding="utf-8")
    assert check_numbers.main(args) == 1
    assert f"{ledger}: invalid ledger" in capsys.readouterr().err
    ledger.write_text(json.dumps({"entries": LEDGER}), encoding="utf-8")
    draft.write_bytes(b"\xff")
    assert check_numbers.main(args) == 1
    assert f"{draft}:" in capsys.readouterr().err


def test_check_numbers_exit_status(tmp_path: Path) -> None:
    ledger = tmp_path / "numbers.json"
    ledger.write_text(json.dumps({"entries": LEDGER}), encoding="utf-8")
    good, bad = tmp_path / "good.tex", tmp_path / "bad.tex"
    good.write_text(r"\ledger{months} months", encoding="utf-8")
    bad.write_text("12 months", encoding="utf-8")
    assert check_numbers.main([str(good), "--ledger", str(ledger)]) == 0
    assert check_numbers.main([str(good), str(bad), "--ledger", str(ledger)]) == 1


# ---- the gridded CONUS Palmer figures (REFIMPL-37) ----

MAPS = pipeline.MAPS37
STUDY37 = pipeline.STUDY37


def _images(figure: Any) -> list[Any]:
    return [image for ax in figure.axes for image in ax.images]


def _extract() -> Any:
    return np.load(MAPS, allow_pickle=False)


def test_conus_drought_month_maps_the_grid_and_the_divisions_on_one_clipped_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figure = _drawn(module="m2_fig_conus_drought_month", tmp_path=tmp_path, monkeypatch=monkeypatch)
    grid, divisions = _images(figure)
    maps = _extract()
    reference = np.load(pipeline.NCLIMDIV / "pdsi.npy")
    july_2012 = 12 * (2012 - 1895) + 6
    for image in (grid, divisions):
        assert image.get_cmap().name == "BrBG"
        assert (image.norm.vmin, image.norm.vmax) == (-6.0, 6.0)  # centred on 0, clipped
        assert image.axes.get_aspect() == pytest.approx(1 / np.cos(np.radians(38.0)))
    np.testing.assert_array_equal(np.ma.filled(grid.get_array(), np.nan), maps["pdsi"])
    painted = np.ma.filled(divisions.get_array(), np.nan)
    land = maps["division"] >= 0
    rows, cols = np.nonzero(land)
    for row, col in list(zip(rows, cols, strict=True))[:: len(rows) // 50]:  # a spread of cells
        assert painted[row, col] == reference[maps["division"][row, col], july_2012]
    assert np.isnan(painted[~land]).all()  # the sea, and the 10 cells in no division, stay blank
    assert figure.axes[-1].get_xlabel() == "PDSI, July 2012"
    # the maintainer's decision of 2026-12-18: the self-calibrating index is not drawn
    words = " ".join(text.get_text() for text in figure.findobj(lambda artist: hasattr(artist, "get_text")))
    assert "scpdsi" not in words.lower()
    assert "July 2012" in words


def test_conus_division_difference_paints_each_division_with_its_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figure = _drawn(module="m2_fig_conus_division_difference", tmp_path=tmp_path, monkeypatch=monkeypatch)
    (image,) = _images(figure)
    maps = _extract()
    recorded = _store("docs/research/reference-papers/gridded-palmer-conus-divisions.json")
    medians = recorded["per_division"]["pdsi"]
    drawn = np.ma.filled(image.get_array(), np.nan)
    assert image.get_cmap().name == pipeline.SEQUENTIAL
    for index, code in enumerate(str(code) for code in maps["codes"]):
        cells = drawn[maps["division"] == index]
        assert cells.size, code
        assert np.all(cells == np.float32(medians[code]["median_abs_difference"])), code
    assert np.isnan(drawn[maps["division"] < 0]).all()
    assert np.nanmin(drawn) == pytest.approx(
        recorded["summary_across_divisions"]["pdsi"]["median_abs_difference"]["min"]
    )
    assert np.nanmax(drawn) == pytest.approx(
        recorded["summary_across_divisions"]["pdsi"]["median_abs_difference"]["max"]
    )


def test_conus_ledger_entries_hold_the_registered_counts_and_distribution(built: Path) -> None:
    entries = _entries(built)
    assert {
        key: entries[key]["text"] for key in entries if key.startswith("conus-") and not key.endswith("-short")
    } == {
        "conus-land-cells": "469,758",
        "conus-divisions": "344",
        "conus-pdsi-failures": "0",
        "conus-h1-outputs-compared": "10",
        "conus-h2-cells": "4,698",
        "conus-h2-pdsi-max-abs-difference": "0",
        "conus-h2-phdi-max-abs-difference": "0",
        "conus-h2-pmdi-max-abs-difference": "0",
        "conus-h2-zindex-max-abs-difference": "0",
        "conus-pdsi-mad-min": "0.239",
        "conus-pdsi-mad-p10": "0.329",
        "conus-pdsi-mad-median": "0.553",
        "conus-pdsi-mad-p90": "1.119",
        "conus-pdsi-mad-max": "2.355",
        "conus-pdsi-r-median": "0.950",
    }
    doc = json.loads((built / "numbers.json").read_text(encoding="utf-8"))
    study = doc["studies"][STUDY37]
    assert study["manifest_sha256"] == doc["sources"][study["manifest"]]["sha256"]
    assert study["preregistration"] == "prereg/1639-1"
    assert doc["sources"][pipeline.rel(MAPS)]["study"] == STUDY37


def test_the_map_extract_cites_the_committed_manifest_and_division_polygons() -> None:
    maps = _extract()
    manifest = pipeline.MANIFEST37.read_bytes()
    assert str(maps["run_manifest_sha256"]) == hashlib.sha256(manifest).hexdigest()
    assert str(maps["shapefile_sha256"]) == "edcfadfd390f41eafb8cd4e112d3ead7444a25e505f43fa29107f0c64516aeb3"
    assert maps["pdsi"].dtype == np.float32
    assert maps["division"].dtype == np.int16
    assert maps["pdsi"].shape == maps["division"].shape == (maps["lat"].size, maps["lon"].size)
    assert sorted(maps["codes"].tolist()) == sorted(_store("tests/fixture/nclimdiv/divisions.json"))


def test_study37_refuses_a_divisional_record_that_cites_another_manifest() -> None:
    ledger = pipeline.Ledger()
    ledger.json(pipeline.DIVISIONS37, STUDY37)["run_manifest_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="do not both cite the committed manifest"):
        pipeline.study37(ledger)


def test_study37_refuses_a_map_extract_of_another_run() -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    maps["run_manifest_sha256"] = np.array("0" * 64)
    ledger._parsed[pipeline.rel(MAPS)] = maps
    with pytest.raises(SystemExit, match="do not both cite the committed manifest"):
        pipeline.study37(ledger)


def test_study37_refuses_an_extract_made_from_other_division_polygons() -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    maps["shapefile_sha256"] = np.array("0" * 64)
    ledger._parsed[pipeline.rel(MAPS)] = maps
    with pytest.raises(SystemExit, match="not made from the same division polygons"):
        pipeline.study37(ledger)


def test_conus_drought_month_refuses_an_extract_of_another_month(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    maps["month"] = np.array("2012-06")
    ledger._parsed[pipeline.rel(MAPS)] = maps
    render = importlib.import_module("m2_fig_conus_drought_month").render
    with pytest.raises(SystemExit, match="not July 2012 on the divisions of the nClimDiv fixture"):
        render(out=tmp_path, ledger=ledger)


def test_conus_drought_month_refuses_a_fixture_in_another_division_order(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    codes = ledger.json(pipeline.NCLIMDIV / "divisions.json", STUDY37)
    codes[0], codes[1] = codes[1], codes[0]
    render = importlib.import_module("m2_fig_conus_drought_month").render
    with pytest.raises(SystemExit, match="not July 2012 on the divisions of the nClimDiv fixture"):
        render(out=tmp_path, ledger=ledger)


def test_conus_drought_month_refuses_a_division_without_a_reference_value(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    maps = ledger.array(MAPS, STUDY37)
    reference = np.load(pipeline.NCLIMDIV / "pdsi.npy").copy()
    july_2012 = 12 * (2012 - 1895) + 6
    reference[maps["division"][maps["division"] >= 0][0], july_2012] = np.nan  # a division that has cells
    ledger._parsed[pipeline.rel(pipeline.NCLIMDIV / "pdsi.npy")] = reference
    render = importlib.import_module("m2_fig_conus_drought_month").render
    with pytest.raises(SystemExit, match="a division has no nClimDiv PDSI for the month"):
        render(out=tmp_path, ledger=ledger)


def test_conus_division_difference_refuses_a_division_without_cells(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    ledger.json(pipeline.DIVISIONS37, STUDY37)["divisions_without_cells"] = ["0101"]
    render = importlib.import_module("m2_fig_conus_division_difference").render
    with pytest.raises(SystemExit, match="do not name the same divisions, all with cells"):
        render(out=tmp_path, ledger=ledger)


def test_conus_division_difference_refuses_medians_that_leave_their_recorded_range(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    ledger.json(pipeline.DIVISIONS37, STUDY37)["summary_across_divisions"]["pdsi"]["median_abs_difference"]["max"] += 1
    render = importlib.import_module("m2_fig_conus_division_difference").render
    with pytest.raises(SystemExit, match="do not match their recorded range"):
        render(out=tmp_path, ledger=ledger)


def test_conus_drought_month_stops_at_a_land_cell_without_a_value(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    pdsi = maps["pdsi"].copy()
    pdsi[np.unravel_index(np.argmax(maps["division"] >= 0), pdsi.shape)] = np.nan
    maps["pdsi"] = pdsi
    ledger._parsed[pipeline.rel(MAPS)] = maps
    render = importlib.import_module("m2_fig_conus_drought_month").render
    with pytest.raises(SystemExit, match="a land cell has no PDSI"):
        render(out=tmp_path, ledger=ledger)


def test_conus_drought_month_stops_when_the_runs_of_h1_disagree(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    second = copy.deepcopy(ledger.json(pipeline.MANIFEST37_SECOND, STUDY37))
    second["outputs"]["pdsi"]["sha256_float64"] = "0" * 64
    ledger._parsed[pipeline.rel(pipeline.MANIFEST37_SECOND)] = second
    render = importlib.import_module("m2_fig_conus_drought_month").render
    with pytest.raises(SystemExit, match="H1 no longer holds"):
        render(out=tmp_path, ledger=ledger)


def test_the_map_helper_refuses_an_extract_stored_south_to_north() -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    maps["lat"] = maps["lat"][::-1]
    with pytest.raises(SystemExit, match="north to south"):
        pipeline.draw_map(None, maps, maps["pdsi"])


def test_ledger_array_reads_the_bytes_it_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = pipeline.Ledger()
    arrays = ledger.array(MAPS, STUDY37)
    assert ledger.sources[pipeline.rel(MAPS)]["sha256"] == hashlib.sha256(MAPS.read_bytes()).hexdigest()
    assert ledger.array(MAPS, STUDY37) is arrays  # parsed once
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    pickled = tmp_path / "pickled.npy"
    np.save(pickled, np.array([object()], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle"):  # a store that needs pickle is not read
        ledger.array(pickled, STUDY37)


# --- divergence, parity and performance outputs (REFIMPL-29, REFIMPL-34, REFIMPL-35) ---

DIVERGENCE = "docs/research/reference-papers/palmer-recursion-divergence-results.json"
PARITY = "intercomparison/studies/refimpl-34-parity/results/parity-{}.json.gz"
TARGETS = {  # report name: ledger key of its row; the first is the reference
    "aarch64-apple-darwin": "macos-arm64",
    "aarch64-unknown-linux-gnu": "linux-aarch64",
    "x86_64-unknown-linux-gnu": "linux-x86-64",
    "x86_64-apple-darwin": "macos-x86-64",
    "x86_64-pc-windows-msvc": "windows-x86-64",
}
INDEX_ARRAYS = ("pdsi", "phdi", "pmdi", "zindex")
OUTPUTS = (*INDEX_ARRAYS, "params")
SIDES = ("rust", "python")
LIBRARY = {"implementation": "climate_indices", "index": "pdsi"}


def _performance(command: str) -> dict[str, Any]:
    path = pipeline.RESULTS35 / pipeline.STORES35[command]
    return json.loads(path.read_bytes())


def _perf_row(doc: dict[str, Any], **match: Any) -> dict[str, Any]:
    (row,) = [row for row in doc["rows"] if all(row.get(key) == value for key, value in match.items())]
    return row


def _expected_divergence() -> dict[str, Any]:
    stored = _store(DIVERGENCE)
    rates = stored["per_division_rate_P"]
    ranked = sorted(rates, key=lambda division: (rates[division], division))
    peak = max(stored["largest_by_label"].values(), key=lambda record: record["abs_diff"])
    sizes, h5 = stored["headline"]["P"]["disagree_counts"], stored["post_hoc"]["h5"]
    episodes, months = (stored["attribution"][f"{unit}_by_label"] for unit in ("episodes", "months"))
    with_c = ("C", "E+C", "A+C", "E+A+C", "E+T+C")
    return {
        "diverge-over-half-share": sizes["0.5"] / 528384,
        "diverge-over-one-share": sizes["1.0"] / 528384,
        "diverge-h5-carried-share": h5["x3_already_differed"] / 9942,
        "diverge-h5-threshold-alone-share": h5["threshold_alone"] / 9942,
        "diverge-h5-over-quarter-share": h5["over"]["0.25"] / 248033,
        "diverge-h5-over-half-share": h5["over"]["0.5"] / 248033,
        "diverge-with-t-episodes": episodes["E+T"] + episodes["E+T+A"] + episodes["E+T+C"],
        "diverge-with-t-months": months["E+T"] + months["E+T+A"] + months["E+T+C"],
        "diverge-with-c-episodes": sum(episodes[label] for label in with_c),
        "diverge-with-c-months": sum(months[label] for label in with_c),
        "diverge-drought-2-others": 528384 - stored["post_hoc"]["drought_classes"]["-2"]["months"],
        "recursion-half-life": pytest.approx(math.log(2) / -math.log(0.897)),
        "recursion-rounding-step": pytest.approx(0.005 / 3),
        # the sum month by month: 300 months are enough for a factor of 0.897
        "recursion-rounding-limit": pytest.approx(sum(0.005 / 3 * 0.897**month for month in range(300))),
        "recursion-rounding-total": pytest.approx(0.005 + 0.005 / 3 / 0.103),
        "diverge-max-abs-diff-month": f"{peak['year']}-{peak['month']:02d}",
        "diverge-category-share-of-all": stored["category_changes"]["months"] / stored["headline"]["P"]["months"],
        "diverge-rate-median": float(np.median(list(rates.values()))),
        "diverge-rate-min-division": ranked[0],
        "diverge-rate-max-division": ranked[-1],
    }


def _differing(report: dict[str, Any], reference: dict[str, Any], block: str, side: str) -> list[tuple[str, str]]:
    return [
        (division, output)
        for division, record in report["divisions"].items()
        for output in OUTPUTS
        if record[block][output][f"{side}_sha256"] != reference["divisions"][division][block][output][f"{side}_sha256"]
    ]


def _expected_parity() -> dict[str, Any]:
    reports = {target: _store(PARITY.format(target)) for target in TARGETS}
    reference = reports["aarch64-apple-darwin"]
    expected: dict[str, Any] = {"parity-outputs": 344 * len(OUTPUTS)}
    for target, slug in TARGETS.items():
        blocks = [record["pdsi"] for record in reports[target]["divisions"].values()]
        arrays = [block[name] for block in blocks for name in INDEX_ARRAYS]
        expected |= {
            f"parity-{slug}-max-abs": max(a["max_abs"] for a in arrays),
            f"parity-{slug}-max-rel": max(a["max_rel"] for a in arrays),
            f"parity-{slug}-params-max-abs": max(block["params"]["max_abs"] for block in blocks),
            f"parity-{slug}-sign": sum(a["sign_mismatches"] for a in arrays),
            f"parity-{slug}-nan": sum(a["nan_mismatches"] for a in arrays),
            f"parity-{slug}-inf": sum(a["infinite_mismatches"] for a in arrays),
        }
        if target == "aarch64-apple-darwin":
            continue
        for side in SIDES:
            differing = _differing(reports[target], reference, "pdsi", side)
            ids = sorted({division for division, _ in differing})
            expected[f"parity-{slug}-{side}-outputs"] = len(differing)
            expected[f"parity-{slug}-{side}-divisions"] = len(ids)
            if 0 < len(ids) <= 3:
                expected[f"parity-{slug}-{side}-division-ids"] = ids
    return expected


def _expected_performance() -> dict[str, Any]:
    docs = {command: _performance(command) for command in ("comparators", "library", "grid")}
    file = {"series": "library", "divisions": "library", "subset": "grid", "grid": "grid"}

    def median(workload: str, mode: str, backend: str) -> float:
        return _perf_row(docs[file[workload]], **LIBRARY, workload=workload, mode=mode, backend=backend)["summary"][
            "median_s"
        ]

    expected: dict[str, Any] = {}
    for workload in ("divisions", "subset"):
        for backend in ("python", "rust"):
            loop, block = (median(workload, mode, backend) for mode in ("loop", "block"))
            expected[f"perf-{workload}-vectorization-{backend}"] = loop / block
    for workload, mode in (
        ("series", "loop"),
        ("divisions", "loop"),
        ("divisions", "block"),
        ("subset", "loop"),
        ("subset", "block"),
        ("grid", "block"),
    ):
        expected[f"perf-{workload}-{mode}-compiled"] = median(workload, mode, "python") / median(workload, mode, "rust")
    staged = (
        ("divisions-loop-python", "library", {**LIBRARY, "workload": "divisions", "mode": "loop", "backend": "python"}),
        ("divisions-loop-rust", "library", {**LIBRARY, "workload": "divisions", "mode": "loop", "backend": "rust"}),
        ("jonking93", "comparators", {"implementation": "jonking93", "index": "pdsi", "mode": "loop"}),
    )
    for base, command, match in staged:
        samples = _perf_row(docs[command], **match)["samples"]
        for field in ("water_balance", "recursion"):
            expected[f"perf-{base}-{field.replace('_', '-')}"] = statistics.median(x[f"{field}_s"] for x in samples)
    expected["perf-memory-gib"] = docs["comparators"]["hardware"]["memory_bytes"] / 2**30
    return expected


def test_reproducibility_names_the_digest_of_each_output_it_cites() -> None:
    """The Figures and tables rows of reproducibility.md carry the SHA-256 of the committed file, so a stale one fails."""
    text = (make.OUT.parent / "reproducibility.md").read_text(encoding="utf-8")
    cited = re.findall(r"`((?:figures|tables)/[^`]+)`, SHA-256 `([0-9a-f]{64})`", text)
    assert sorted(name for name, _ in cited) == [
        "figures/figure-conus-division-difference.pdf",
        "figures/figure-conus-drought-month.pdf",
        "figures/figure-division-0101-divergence.pdf",
        "figures/figure4-divergence-rate.pdf",
        "figures/figure5-performance-grid.pdf",
        "tables/table6-parity.tex",
        "tables/table7-performance.tex",
    ]
    for name, digest in cited:
        assert hashlib.sha256((make.OUT / name).read_bytes()).hexdigest() == digest, name


def _expected_categories() -> dict[str, Any]:
    """The derived entries of the post hoc category study, from ``categories.json``."""
    record = _store("intercomparison/studies/palmer-recursion-categories/results/categories.json")
    ranked = sorted((row["share"], d) for d, row in record["category_changes"]["by_division"].items())
    matrix = record["category_matrix"]["months"]
    return {
        "categories-over-one-class": sum(
            n for i, row in enumerate(matrix) for j, n in enumerate(row) if abs(i - j) > 1
        ),
        "categories-share-median": statistics.median(share for share, _ in ranked),
        "categories-share-min-division": ranked[0][1],
        "categories-share-max-division": ranked[-1][1],
    } | _expected_case(record["traces"]["0501"])


def _expected_case(series: dict[str, Any]) -> dict[str, Any]:
    """Division 0501: the sums that settle the wet spell's possible end, month by month as the recursion adds them."""
    rows = {row["month"]: row for row in series["months"]}
    sums = {"pdi": 0.0, "wells": 0.0}
    for month in [name for name in rows if "1915-10" <= name <= "1917-09"]:
        sums = {side: sums[side] + rows[month]["z"] - {"pdi": 0.15, "wells": 0.309 * 0.5}[side] for side in sums}
    return {
        "categories-0501-last-same-state": "1915-09",
        "categories-0501-last-same-candidates": "1917-08",
        "categories-0501-decision": "1917-09",
        "categories-0501-months": 24,
        "categories-0501-pdi-sum": pytest.approx(sums["pdi"]),
        "categories-0501-wells-sum": pytest.approx(sums["wells"]),
    }


def _expected_posthoc() -> dict[str, Any]:
    """The derived entries of the post hoc checks on the constants, the latest months, the order and the package."""
    record = _store(POSTHOC)
    by_row = np.load(pipeline.ROOT / Path(POSTHOC).with_name("constants-calendar-months-v3.4.1.npz"))
    first = by_row["1998_29"]
    latest = sorted(record["latest_months"]["pdsi"]["months"], key=lambda month: month["month"])
    classes = [month["class"]["as_computed"] * month["class"]["published"] for month in latest]
    back = _store(ORDER)["all_divisions"]["unassigned_reads"]["by_divisions_back"]
    return {
        "matched-constants-only-resolved": int((by_row["1998_29_formula"] & ~by_row["2024_28"]).sum()),
        "matched-constants-only-resolved-share": 71_807 / 72_661,
        "matched-constants-resolved-share": int((first & ~by_row["2024_28"]).sum()) / int(first.sum()),
        "matched-calendar-moved": int((first ^ by_row["1998_28"]).sum()),
        "matched-formula-moved": int((first ^ by_row["1998_29_formula"]).sum()),
        "matched-late-opposite": sum(product < 0 for product in classes),
        "matched-late-first": latest[0]["month"],
        "matched-late-last": latest[-1]["month"],
        "matched-late-window": 24 * 344,
        "matched-late-share": len(latest) / (24 * 344),
        "order-gfortran": "16.2.0",
        "order-reads-earlier": sum(back.values()) - back["1"],
        "order-reads-back": max(map(int, back)),
        "jk-largest-month": "1896-12",
        "jk-driver-divisions": ["0101", "0807", "3904"],
    }


def test_derived_entries_are_recomputed_independently_from_the_stores(built: Path) -> None:
    """Every derived ledger entry has an expected value computed here from the stores, by other code than the modules'."""
    derived = {
        key: entry["value"]
        for key, entry in _entries(built).items()
        if "derived" in entry and not key.endswith("-short")  # test_prose_entries_round_the_stored_values
    }
    expected = _expected_divergence() | _expected_parity() | _expected_performance() | _expected_categories()
    expected |= _expected_posthoc()
    fidelity = _store("intercomparison/studies/refimpl-46-pdi-fidelity/results/fidelity.json")
    isolation = _store("intercomparison/studies/refimpl-46-pdi-fidelity/results/isolation.json")
    published = isolation["as_published"]["pdsi_within_0.05_of_nclimdiv_where_they_differ"]
    cells = _store("docs/research/reference-papers/gridded-palmer-conus-compare-cells.json")
    differences = [abs(row["a"] - row["b"]) for row in cells if row["variable"] in {"pdsi", "phdi", "pmdi", "zindex"}]
    indices = ("pdsi", "phdi", "pmdi")
    stages = fidelity["library_main_vs_pdi_f_double_per_process"]
    product_z = _store(MATCHED)["published_z"]["pdi"]
    outside = {part: row["months"] - row["within_0.025"] for part, row in product_z.items()}
    shares = _store("intercomparison/studies/refimpl-31-palmer/results/category-rule-v3.4.1.json")["pairs"]
    moved = [
        abs(float(rows["farther_from_zero"][share]) - float(rows["drier"][share]))
        for pair in STANDARD_PAIRS
        for rows in shares[pair].values()
        for share in {"printed", "printed_same"} & set(rows["drier"])
    ]
    # named here rather than "every stage but the indices", so a stage past Z in the store is caught
    through_z = ("pr", "pro", "pl", "r", "tl", "et", "ro", "alpha", "beta", "gamma", "delta", "trat")
    through_z += ("d", "kprime", "k", "z")
    expected.update(
        {
            "literature-water-balance-months-within": 33,
            "literature-water-balance-months": 36,
            "literature-water-balance-drift": 0.0286,
            "literature-coefficient-cases-within": 91,
            "literature-coefficient-cases": 92,
            "literature-x-months-within": 32,
            "literature-x-months": 40,
            "literature-kansas-months-within": 789,
            "literature-kansas-months": 912,
            "literature-iowa-months-within": 245,
            "literature-iowa-months": 396,
            "literature-iowa-printed-months-within": 235,
            "literature-iowa-printed-months": 396,
            "literature-threshold-months-within": 56,
            "literature-threshold-months": 56,
            "literature-iowa-threshold-months-within": 22,
            "literature-iowa-threshold-months": 32,
            "literature-iowa-printed-threshold-months-within": 9,
            "literature-iowa-printed-threshold-months": 19,
            "literature-wells-months-differing": 7,
            "literature-phat-months-over-first-bound": 8,
            "literature-phat-months": 36,
            "literature-coefficient-cases-within-first-bound": 90,
            "literature-iowa-months-outside": 396 - 245,
            "literature-iowa-runs": 12,
            "literature-iowa-long-run-length": 13,
            "literature-iowa-long-run-months": 126,
            "fidelity-single-first": "1915-05",
            "fidelity-single-last": "1916-06",
            "agree-library-python-pdsi--nclimdiv-pdsi-same-min": 1236 / 1536,
            "matched-last-month": "2026-11",
            "matched-constants-share": 1 - 904 / 72674,
            "matched-z-pdi-outside": outside["all_months"],
            "matched-z-pdi-outside-before": outside["before_last_24_months"],
            "matched-z-pdi-outside-late": outside["all_months"] - outside["before_last_24_months"],
            "agree-category-rule-max-change": pytest.approx(max(moved)),
            "provenance-standard-step-count": 23,
            "smallest-awc": min(_store("tests/fixture/palmer_awc.json").values()),
            "fidelity-stage-max-diff": max(stages[name]["max_abs"] for name in through_z),
            "fidelity-before-flush-max-diff": max(fidelity["by_revision"][i]["R0"]["max_abs"] for i in indices),
            "isolation-published-pdsi-months": published["months"],
            # isolate.py passes the one-process run first, so a is that run and b the per-division one
            "isolation-published-near-one-process": published["a_within_0.05"],
            "isolation-published-near-per-division": published["b_within_0.05"],
            "machine-total": len(differences),
            "machine-max": max(differences),
        }
    )
    assert derived.keys() == expected.keys()
    assert {key: (derived[key], value) for key, value in expected.items() if derived[key] != value} == {}


def test_prose_render_refuses_missing_or_duplicate_keys(tmp_path: Path) -> None:
    module = importlib.import_module("m2_prose")
    ledger = pipeline.Ledger()
    with pytest.raises(SystemExit, match="missing ledger key"):
        module.render(tmp_path, ledger)
    for key in (*module.PLACES, *module.SHARES, *module.SCIENTIFIC):
        ledger.entries[key] = {"value": 1.0, "text": "1.0"}
    for group in (module.PLACES, module.SHARES, module.SCIENTIFIC):
        short = f"{next(iter(group))}-short"
        ledger.entries[short] = {"value": 1.0, "text": "1.0"}
        with pytest.raises(SystemExit, match="duplicate ledger key"):
            module.render(tmp_path, ledger)
        del ledger.entries[short]


def test_prose_entries_round_the_stored_values(built: Path) -> None:
    """Each ``-short`` entry keeps the value and source of its full entry and prints fewer digits."""
    entries = _entries(built)
    short = {key.removesuffix("-short"): entry for key, entry in entries.items() if key.endswith("-short")}
    assert short
    for key, entry in short.items():
        assert entry | {"text": ""} == entries[key] | {"text": ""}, key
        assert len(entry["text"]) < len(entries[key]["text"]), key
        # Correct to half a unit in the last printed place, and never a nonzero quantity printed as 0.
        mantissa, _, exponent = entry["text"].removeprefix(r"\ensuremath{").rstrip("}").partition(r"\times10^{")
        unit = 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2]))
        stored = entry["value"] * (100 if key in ("diverge-h5-rate", "diverge-rate", "diverge-rate-min") else 1)
        assert abs(float(mantissa) * 10.0 ** int(exponent or 0) - stored) <= 0.5 * unit * (1 + 1e-9), key
        assert float(mantissa) != 0 or stored == 0, key
    text = {key: entry["text"] for key, entry in short.items()}
    assert (text["diverge-rate"], text["h3-share-percent"], text["diverge-h5-rate"]) == ("6.3", "6.3", "4.0")
    assert text["conus-pdsi-r-median"] == "0.95"
    assert text["h1a-z-max-d"] == r"\ensuremath{4.2\times10^{-12}}"
    near = [entries[f"isolation-published-near-{run}"]["text"] for run in ("one-process", "per-division")]
    assert near == ["26.5", "88.1"]


def test_new_outputs_print_the_numbers_of_the_source_documents(built: Path) -> None:
    """The values palmer-recursion-divergence.md and benchmarks/README.md quote, as the ledger prints them."""
    entries = _entries(built)
    text = {key: entry["text"] for key, entry in entries.items()}
    assert [text[f"diverge-rate-{k}"] for k in ("min", "median", "max")] == ["0.52", "6.0", "15.6"]
    assert [text[f"diverge-rate-{k}-division"] for k in ("min", "max")] == ["3207", "0101"]
    assert (text["diverge-category-share"], text["diverge-category-share-of-all"]) == ("29.7", "1.9")
    assert (text["diverge-disagreeing"], text["diverge-months"], text["diverge-rate"]) == ("33,213", "528,384", "6.286")
    assert [text[f"diverge-max-abs-diff-{k}"] for k in ("division", "month")] == ["0501", "October 1915"]
    assert (text["diverge-max-abs-diff"], text["diverge-episodes"], text["diverge-h5-passed"]) == (
        "8.135",
        "3,789",
        "fail",
    )
    assert (text["diverge-class-e-episodes"], text["diverge-class-e-months"]) == ("3,420", "30,287")
    assert [text[f"diverge-{k}-share"] for k in ("over-half", "over-one")] == ["1.3", "0.19"]
    assert [text[f"diverge-drought-2-{k}"] for k in ("months", "leave", "enter")] == ["100,342", "619", "1"]
    assert [text[f"diverge-h5-{k}-share"] for k in ("carried", "threshold-alone")] == ["96.7", "91.3"]
    assert text["diverge-with-t-episodes"] == "90"
    assert text["perf-pdi-f"] == "1.45"
    assert text["perf-divisions-loop-compiled"] == "932"
    assert (text["perf-super-cores"], text["perf-repetitions"], text["perf-memory-gib"]) == ("4", "5", "32")
    assert entries["diverge-rate-median"]["derived"]
    assert entries["perf-pdi-f"]["metric"].endswith("summary.median_s")
    studies = json.loads((built / "numbers.json").read_text(encoding="utf-8"))["studies"]
    assert studies[pipeline.STUDY29]["pinned_commit"] == "273c71120452025ac0f57eda579a513ab1efdbf0"
    assert studies[pipeline.STUDY35]["revision"].startswith("379c6962")


def test_parity_division_counts_read_in_the_singular_for_one(built: Path) -> None:
    entries = {k: e for k, e in _entries(built).items() if k.endswith(("-rust-divisions", "-python-divisions"))}
    assert len(entries) == 8
    for key, entry in entries.items():
        n = entry["value"]
        assert entry["text"] == f"{n:,} division" + ("" if n == 1 else "s"), key
    assert entries["parity-macos-x86-64-rust-divisions"]["text"] == "1 division"
    assert entries["parity-linux-aarch64-rust-divisions"]["text"] == "208 divisions"


def test_parity_table_and_scpdsi_counts_give_the_study_totals(built: Path) -> None:
    """The table counts pdsi() only; adding the scpdsi() counts, read here, gives palmer-rust-parity.md's totals."""
    entries = _entries(built)
    reference = _store(PARITY.format("aarch64-apple-darwin"))
    totals = {
        "rust": {"linux-aarch64": 1980, "linux-x86-64": 1980, "macos-x86-64": 9, "windows-x86-64": 14},
        "python": {"linux-aarch64": 1980, "linux-x86-64": 23, "macos-x86-64": 9, "windows-x86-64": 14},
    }
    divisions = {
        ("rust", "linux-aarch64"): 233,
        ("rust", "linux-x86-64"): 233,
        ("python", "linux-aarch64"): 233,
        ("python", "linux-x86-64"): {"0805", "1109", "4505"},
        ("rust", "macos-x86-64"): {"0505"},
        ("python", "macos-x86-64"): {"0505"},
        ("rust", "windows-x86-64"): {"1409", "4505"},
        ("python", "windows-x86-64"): {"1409", "4505"},
    }
    for target, slug in list(TARGETS.items())[1:]:
        report = _store(PARITY.format(target))
        for side in SIDES:
            pdsi = _differing(report, reference, "pdsi", side)
            scpdsi = _differing(report, reference, "scpdsi", side)
            assert entries[f"parity-{slug}-{side}-outputs"]["value"] == len(pdsi)
            assert len(pdsi) + len(scpdsi) == totals[side][slug], (target, side)
            where = {division for division, _ in pdsi + scpdsi}
            assert (len(where) if isinstance(divisions[side, slug], int) else where) == divisions[side, slug]


@pytest.mark.parametrize("name", ["table6-parity", "table7-performance"])
def test_new_tables_are_the_standard_family_only(built: Path, name: str) -> None:
    text = (built / "tables" / f"{name}.tex").read_text(encoding="utf-8")
    assert "ktripa" not in text.lower()
    assert "wells-oracle" not in text
    assert "scpdsi" not in text.replace("Sibada/scPDSI", "").lower()  # the package's name is not the index


def test_new_ledger_entries_are_the_standard_family_only(built: Path) -> None:
    entries = {k: e for k, e in _entries(built).items() if k.startswith(("diverge-", "parity-", "perf-"))}
    assert {prefix: any(k.startswith(prefix) for k in entries) for prefix in ("diverge-", "parity-", "perf-")} == {
        "diverge-": True,
        "parity-": True,
        "perf-": True,
    }
    for key, entry in entries.items():
        described = key + entry.get("metric", "") + entry.get("derived", "")
        assert not [word for word in SELF_CALIBRATING if word in described], key
        if key.startswith("perf-") and entry.get("metric", "").startswith("rows."):
            row = _store(entry["source"])["rows"][int(entry["metric"].split(".")[1])]
            assert row["index"] in ("pdsi", "none"), key
            assert "ktripa" not in row["implementation"], key


def test_table7_notes_and_figure5_labels_are_ledger_entries(built: Path) -> None:
    entries = _entries(built)
    text = (built / "tables" / "table7-performance.tex").read_text(encoding="utf-8")
    for key in ("processor", "platform", "python", "numpy", "commit", "equivalence"):
        assert entries[f"perf-{key}"]["text"] in text, key
    pooled = {
        row["blocks"]
        for row in _performance("grid")["rows"]
        if row.get("mode") == "pool" and row.get("index") == "pdsi"
    }
    kept = {key.removeprefix("perf-grid-blocks-"): e["text"] for key, e in entries.items() if "grid-blocks" in key}
    assert kept == {
        str(n): str(n) for n in pooled
    }  # a block count the store gained would be drawn without a ledger entry


def test_table6_rows_are_the_study_record_for_pdsi(built: Path) -> None:
    text = (built / "tables" / "table6-parity.tex").read_text(encoding="utf-8")
    assert "macOS arm64 & 0 (0) & 0 & 0 / 0 / 0 & reference & reference \\\\" in text
    assert "Linux aarch64 & 0 (0) & 0 & 0 / 0 / 0 & 832 in 208 divisions & 832 in 208 divisions \\\\" in text
    assert "& 0 & 0 / 0 / 0 & 832 in 208 divisions & 8 in 0805, 4505 \\\\" in text  # Linux x86-64: pdsi() part of 23
    assert "macOS x86-64 & 0 (0) & 0 & 0 / 0 / 0 & 4 in 0505 & 4 in 0505 \\\\" in text
    assert "Windows x86-64 & 0 (0) & 0 & 0 / 0 / 0 & 4 in 4505 & 4 in 4505 \\\\" in text
    assert "out of 1,720 outputs (344 divisions" in text


def test_table7_never_leaves_a_cell_blank_and_keeps_the_not_separable_ones(built: Path) -> None:
    lines = (built / "tables" / "table7-performance.tex").read_text(encoding="utf-8").splitlines()
    rows = {
        line.split(" & ")[0]: [cell.removesuffix(" \\\\").strip() for cell in line.split(" & ")]
        for line in lines
        if line.count(" & ") == 6
    }
    assert [row.count("not separable") for key, row in rows.items() if "pdi.f" in key or "Sibada" in key] == [3, 2]
    assert all("" not in row[1:] for row in rows.values())  # the corner of a header row is the one blank cell
    notes = "\n".join(line for line in lines if "p{13.5cm}" in line)
    assert "5 repetitions" in notes
    assert "median shown, and the minimum and maximum for the other implementations" in notes
    assert sum("& Min &" in line for line in lines) == 1  # only the other-implementations block has the columns
    assert "-O0" in notes
    assert "amd64 emulation" in notes
    assert "``not separable''" in notes


def test_fig4_ranks_the_344_rates_and_labels_the_extremes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ax = _drawn(module="m2_fig4_divergence_rate", tmp_path=tmp_path, monkeypatch=monkeypatch).axes[0]
    rates = _store(DIVERGENCE)["per_division_rate_P"]
    np.testing.assert_allclose([patch.get_width() for patch in ax.patches], 100 * np.array(sorted(rates.values())))
    assert [text.get_text() for text in ax.texts] == ["median 6.0%", "3207: 0.52%", "0101: 15.6%"]
    assert ax.lines[0].get_xdata()[0] == pytest.approx(100 * np.median(list(rates.values())))


def test_fig5_draws_four_pdsi_lines_their_efficiency_and_the_eager_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig = _drawn(module="m2_fig5_performance_grid", tmp_path=tmp_path, monkeypatch=monkeypatch)
    wall, efficiency = fig.axes
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "Python, 8 blocks",
        "Python, 64 blocks",
        "Rust, 8 blocks",
        "Rust, 64 blocks",
        "Python, one eager block",
        "Rust, one eager block",
    ]
    grid = _performance("grid")
    threads = np.array([1, 2, 4, 8])
    assert len(wall.containers) == 4
    assert wall.get_xscale() == "log"
    assert wall.get_yscale() == "log"
    for container, line in zip(wall.containers, efficiency.lines[:4], strict=True):
        label = container.get_label()
        backend, blocks = label.split(",")[0].lower(), int(label.split()[1])
        rows = [
            _perf_row(grid, **LIBRARY, workload="grid", mode="pool", backend=backend, blocks=blocks, threads=n)
            for n in threads
        ]
        median = np.array([row["summary"]["median_s"] for row in rows])
        np.testing.assert_array_equal(container.lines[0].get_ydata(), median)
        low, high = np.array([[row["summary"]["min_s"], row["summary"]["max_s"]] for row in rows]).T
        segments = np.array(container.lines[2][0].get_segments())  # the bars of the first panel, minimum to maximum
        np.testing.assert_allclose(segments[:, :, 1], np.array([low, high]).T, rtol=1e-12)
        np.testing.assert_allclose(line.get_ydata(), median[0] / (threads * median), rtol=1e-12)
    eager = {
        backend: _perf_row(grid, **LIBRARY, workload="grid", mode="block", backend=backend)["summary"]["median_s"]
        for backend in ("python", "rust")
    }
    levels = sorted(
        line.get_ydata()[0] for line in wall.lines if line.get_linestyle() == ":" and line.get_xdata()[0] != 4
    )
    assert levels == sorted(eager.values())
    assert [text.get_text() for text in wall.texts] == ["4 \u201cSuper\u201d cores"]  # no cause is drawn for 8 threads
    assert [text.get_text() for text in efficiency.texts] == ["ideal"]


def test_ledger_derive_refuses_unread_mixed_empty_and_duplicate_sources() -> None:
    ledger = pipeline.Ledger()
    verdicts = pipeline.RESULTS31 / "verdicts.json"
    with pytest.raises(SystemExit, match="was not read"):
        ledger.derive("twice", 2, "2", [verdicts], "twice a stored value")
    ledger.json(verdicts, pipeline.STUDY31)
    ledger.json(pipeline.RESULTS29, pipeline.STUDY29)
    assert ledger.derive("twice", 2, "2", [verdicts], "twice a stored value") == "2"
    assert ledger.entries["twice"] == {
        "value": 2,
        "text": "2",
        "study": pipeline.STUDY31,
        "sources": [pipeline.rel(verdicts)],
        "derived": "twice a stored value",
    }
    with pytest.raises(SystemExit, match="duplicate"):
        ledger.derive("twice", 2, "2", [verdicts], "twice a stored value")
    with pytest.raises(SystemExit, match="lower-case"):
        ledger.derive("Twice_2", 2, "2", [verdicts], "twice a stored value")
    with pytest.raises(SystemExit, match="2 studies"):
        ledger.derive("mixed", 1, "1", [verdicts, pipeline.RESULTS29], "one value from each of two studies")
    with pytest.raises(SystemExit, match="0 studies"):
        ledger.derive("none", 1, "1", [], "a value from no store")


def _fig4_refuses(damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    damage(ledger.json(pipeline.RESULTS29, pipeline.STUDY29))
    fig4 = importlib.import_module("m2_fig4_divergence_rate")
    with pytest.raises(SystemExit, match=match):
        fig4.render(tmp_path, ledger)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (lambda doc: doc["per_division_rate_P"].pop("0101"), "per_division_rate_P must hold 344"),
        (lambda doc: doc["per_division_rate_P"].update({"0101": True}), "per_division_rate_P must hold 344"),
        (lambda doc: doc["per_division_rate_P"].update({"0101": 1.5}), "per_division_rate_P must hold 344"),
        (lambda doc: doc["per_division_rate_P"].update({"0101": 0.17}), "do not add up to the headline"),
        (lambda doc: doc["headline"]["P"]["disagree_counts"].update({"1e-09": 33214}), "do not add up to the headline"),
        (lambda doc: doc["headline"]["P"].update({"months": 528385}), "headline.P must count"),
        (lambda doc: doc["headline"]["P"]["disagree_counts"].update({"1e-09": 33213.0}), "headline.P must count"),
        (lambda doc: doc["attribution"]["episodes_by_label"].update({"E": 3421}), "episodes and months by class"),
        (lambda doc: doc["attribution"]["months_by_label"].pop("E"), "episodes and months by class"),
        (lambda doc: doc["category_changes"].update({"months": 1.5}), "category_changes must hold"),
        (lambda doc: doc["hypotheses"].pop("H3"), "hypotheses must hold H1 to H5"),
        (lambda doc: doc["hypotheses"]["H1"].update({"pass": "yes"}), "hypotheses must hold H1 to H5"),
        (lambda doc: doc["hypotheses"]["H5"].pop("rate"), "hypotheses must hold H1 to H5"),
        (lambda doc: doc.update({"pinned_commit": "46481c48"}), "no pinned commit"),
        (lambda doc: doc.update({"headline": []}), "headline.P must count"),
        (lambda doc: doc["headline"]["P"].pop("max_abs_diff"), "do not add up to the headline"),
        (
            lambda doc: doc["category_changes"].update({"share_of_disagreeing_months": 0.5}),
            "do not follow from the headline counts",
        ),
        (lambda doc: doc["hypotheses"]["H5"].update({"rate": 0.5}), "do not follow from the headline counts"),
        (lambda doc: doc["hypotheses"]["H1"].update({"rate": 0.5}), "do not follow from the headline counts"),
        (lambda doc: doc["hypotheses"]["H1"].update({"max_abs_diff": 9.0}), "do not follow from the headline counts"),
        (lambda doc: doc["largest_by_label"]["A"].update({"abs_diff": 8.0}), "largest disagreement is not in class A"),
        (lambda doc: doc["largest_by_label"].pop("A"), "largest disagreement is not in class A"),
        (lambda doc: doc["largest_by_label"]["A"].pop("division"), "must hold a division, a year and a month"),
        (lambda doc: doc["largest_by_label"]["A"].update({"month": 0}), "must hold a division, a year and a month"),
        (lambda doc: doc["headline"]["P"]["disagree_counts"].update({"0.5": 900}), "do not grow with the limit"),
        (lambda doc: doc["post_hoc"]["drought_classes"].pop("-3"), "post_hoc.drought_classes must count"),
        (lambda doc: doc["post_hoc"]["h5"].update({"disagreeing": 1}), "post_hoc.h5 must split"),
    ],
    ids=[
        "division-missing",
        "rate-boolean",
        "rate-over-one",
        "rate-off",
        "disagreeing-off",
        "months-off",
        "disagreeing-float",
        "episodes-off",
        "class-missing",
        "category-float",
        "no-h3",
        "verdict-text",
        "no-observed-value",
        "short-commit",
        "headline-not-an-object",
        "no-max-abs-diff",
        "share-off",
        "h5-rate-off",
        "h1-rate-off",
        "h1-max-off",
        "peak-in-another-class",
        "no-class-a-peak",
        "peak-without-division",
        "peak-month-zero",
        "sizes-not-ordered",
        "no-drought-class",
        "h5-split-off",
    ],
)
def test_fig4_refuses_a_malformed_store(damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    _fig4_refuses(damage, match, tmp_path)


def _table6_refuses(damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    damage(ledger.json(pipeline.RESULTS34 / "parity-x86_64-unknown-linux-gnu.json.gz", pipeline.STUDY34))
    table6 = importlib.import_module("m2_table6_parity")
    with pytest.raises(SystemExit, match=match):
        table6.render(tmp_path, ledger)
    assert not list(tmp_path.iterdir())


def _pdsi_of(report: dict[str, Any], output: str = "pdsi") -> dict[str, Any]:
    return report["divisions"]["0101"]["pdsi"][output]


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (lambda report: report["divisions"].pop("0101"), "must hold 344 divisions"),
        (
            lambda report: report["divisions"].update({"01}01": report["divisions"].pop("0101")}),
            "each keyed by four digits",
        ),
        (lambda report: report["divisions"]["0101"].pop("pdsi"), "division 0101 has no pdsi block"),
        (lambda report: report["divisions"]["0101"]["pdsi"].pop("zindex"), "division 0101 has no pdsi block"),
        (lambda report: _pdsi_of(report).update({"rust_sha256": "abc"}), "division 0101 pdsi lacks digests"),
        (lambda report: _pdsi_of(report).update({"max_abs": False}), "division 0101 pdsi lacks digests"),
        (lambda report: _pdsi_of(report, "params").pop("max_abs"), "division 0101 params lacks digests"),
        (lambda report: report["summary"]["pdsi.pdsi"].update({"max_abs": 1.0}), "summary pdsi.pdsi does not follow"),
        (lambda report: report["summary"].pop("pdsi.zindex"), "summary has no pdsi.zindex"),
        (lambda report: _pdsi_of(report, "pmdi").update({"sign_mismatches": 1}), "summary pdsi.pmdi does not follow"),
        (lambda report: report["divisions"].update({"9999": report["divisions"].pop("0101")}), "same divisions"),
        (lambda report: report["summary"]["pdsi.pdsi"].pop("max_abs"), "summary pdsi.pdsi does not follow"),
        (lambda report: report["summary"]["pdsi.phdi"].pop("sign_mismatches"), "summary pdsi.phdi does not follow"),
        (lambda report: report["divisions"]["0101"]["pdsi"].update({"phdi": []}), "division 0101 phdi lacks digests"),
        (lambda report: _pdsi_of(report).update({"max_abs": -1.0}), "division 0101 pdsi lacks digests"),
        (lambda report: _pdsi_of(report).update({"max_abs": math.inf}), "division 0101 pdsi lacks digests"),
        (lambda report: report["toolchain"].update({"machine": "arm64"}), "toolchain record does not name a Linux"),
        (
            lambda report: report["toolchain"].update({"platform": "macOS-15.7.9-x86_64-i386-64bit-Mach-O"}),
            "toolchain record does not name a Linux",
        ),
        (lambda report: report.pop("toolchain"), "toolchain record does not name a Linux"),
    ],
    ids=[
        "division-missing",
        "division-key-not-four-digits",
        "no-pdsi-block",
        "no-zindex-output",
        "short-digest",
        "boolean-maximum",
        "no-parameter-maximum",
        "summary-off",
        "summary-missing",
        "mismatch-unsummarized",
        "other-division",
        "summary-without-maximum",
        "summary-without-mismatches",
        "output-not-an-object",
        "negative-maximum",
        "infinite-maximum",
        "another-machine",
        "another-system",
        "no-toolchain",
    ],
)
def test_table6_refuses_a_malformed_report(damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    _table6_refuses(damage, match, tmp_path)


def _table7_refuses(command: str, damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    path = pipeline.RESULTS35 / pipeline.STORES35[command]
    damage(ledger.json(path, pipeline.STUDY35))
    table7 = importlib.import_module("m2_table7_performance")
    with pytest.raises(SystemExit, match=match):
        table7.render(tmp_path, ledger)
    assert not list(tmp_path.iterdir())


def _library_row(doc: dict[str, Any], **match: Any) -> dict[str, Any]:
    return _perf_row(doc, **LIBRARY, **match)


def _drop(doc: dict[str, Any], **match: Any) -> None:
    doc["rows"].remove(_library_row(doc, **match))


def _timed(row: dict[str, Any], wall: float) -> None:
    """Every sample of ``row`` takes ``wall`` seconds and its summary agrees, so only the value is wrong."""
    for sample in row["samples"]:
        sample["wall_s"] = wall
    row["summary"].update(median_s=wall, min_s=wall, max_s=wall)


def _staged(row: dict[str, Any], value: Any) -> None:
    for sample in row["samples"]:
        sample["water_balance_s"] = value


RUST_BLOCK = {"workload": "divisions", "mode": "block", "backend": "rust"}


@pytest.mark.parametrize(
    ("command", "damage", "match"),
    [
        ("library", lambda doc: _library_row(doc, **RUST_BLOCK).update({"summary": None}), "no summary that follows"),
        (
            "library",
            lambda doc: _library_row(doc, **RUST_BLOCK)["summary"].update({"median_s": 1.0}),
            "no summary that",
        ),
        ("library", lambda doc: _library_row(doc, **RUST_BLOCK)["samples"].pop(), "no summary that follows"),
        ("library", lambda doc: _drop(doc, **RUST_BLOCK), "found 0"),
        ("library", lambda doc: doc["rows"].append(dict(_library_row(doc, **RUST_BLOCK))), "found 2"),
        ("library", lambda doc: _library_row(doc, **RUST_BLOCK).update({"equivalence_passed": False}), "equivalence"),
        ("grid", lambda doc: doc["hardware"].update({"python": "3.0"}), "hardware differ"),
        ("comparators", lambda doc: doc["revision"].update({"dirty": True}), "differ"),
        ("comparators", lambda doc: doc.update({"repetitions": 3}), "differ"),
        (
            "comparators",
            lambda doc: _perf_row(doc, implementation="jonking93", index="pdsi", mode="loop")["samples"][0].pop(
                "water_balance_s"
            ),
            "no water_balance_s",
        ),
        (
            "comparators",
            lambda doc: _perf_row(doc, implementation="ncei-pdi.f", index="pdsi", mode="program")["samples"][0].update(
                {"stages": "not separable"}
            ),
            "include process start",
        ),
        (
            "comparators",
            lambda doc: _perf_row(doc, implementation="jonking93", index="pdsi", mode="loop")["samples"][0].update(
                {"emulation": "native"}
            ),
            "amd64 emulation",
        ),
        (
            "comparators",
            lambda doc: next(iter(doc["recipes"].values())).update({"gfortran_flags": "-O2"}),
            "-O0",
        ),
        (
            "comparators",
            lambda doc: doc["hardware"].update({"core_levels": [{"name": "Performance", "physical_cores": 4}]}),
            "differ",
        ),
        ("comparators", lambda doc: doc.pop("equivalence"), "differ or are missing"),
        ("library", lambda doc: doc["hardware"].pop("numpy"), "differ or are missing"),
        ("comparators", lambda doc: doc.update({"hardware": []}), "differ or are missing"),
        ("comparators", lambda doc: doc["hardware"].update({"core_levels": [4]}), "differ or are missing"),
        ("library", lambda doc: doc.update({"repetitions": 0}), "is not a complete library result"),
        ("grid", lambda doc: doc.update({"command": "library"}), "is not a complete grid result"),
        ("comparators", lambda doc: doc.pop("command"), "is not a complete comparators result"),
        ("comparators", lambda doc: doc.update({"repetitions": "5"}), "is not a complete comparators result"),
        ("library", lambda doc: doc.update({"repetitions": True}), "is not a complete library result"),
        ("comparators", lambda doc: doc.pop("recipes"), "-O0"),
        ("comparators", lambda doc: doc.update({"recipes": []}), "-O0"),
        ("comparators", lambda doc: doc["rows"].append("junk"), "is not a complete comparators result"),
        (
            "comparators",
            lambda doc: _perf_row(doc, implementation="jonking93", index="pdsi", mode="loop")["samples"].__setitem__(
                0, 7
            ),
            "no summary that follows",
        ),
        (
            "comparators",
            lambda doc: _perf_row(doc, implementation="jonking93", index="pdsi", mode="loop").update({"n_series": 172}),
            "does not cover the other divisions rows' size",
        ),
        (
            "library",
            lambda doc: _library_row(doc, **RUST_BLOCK).update({"n_months": 12}),
            "does not cover the other divisions rows' size",
        ),
        ("library", lambda doc: _timed(_library_row(doc, **RUST_BLOCK), 0.0), "no summary that follows"),
        ("library", lambda doc: _timed(_library_row(doc, **RUST_BLOCK), -1.0), "no summary that follows"),
        ("library", lambda doc: _timed(_library_row(doc, **RUST_BLOCK), math.inf), "no summary that follows"),
        (
            "comparators",
            lambda doc: _staged(_perf_row(doc, implementation="jonking93", index="pdsi", mode="loop"), "fast"),
            "no water_balance_s",
        ),
        (
            "comparators",
            lambda doc: _staged(_perf_row(doc, implementation="jonking93", index="pdsi", mode="loop"), -1.0),
            "no water_balance_s",
        ),
        (
            "comparators",
            lambda doc: _staged(_perf_row(doc, implementation="ncei-pdi.f", index="pdsi", mode="program"), -1.0),
            "no water_balance_s",
        ),
        (
            "comparators",
            lambda doc: _staged(_perf_row(doc, implementation="ncei-pdi.f", index="pdsi", mode="program"), None),
            "no water_balance_s",
        ),
    ],
    ids=[
        "summary-none",
        "summary-off",
        "samples-short",
        "pair-missing",
        "row-twice",
        "not-equivalent",
        "hardware",
        "dirty",
        "repetitions",
        "stage-missing",
        "pdi-f-start",
        "no-emulation",
        "not-O0",
        "core-levels-differ",
        "equivalence-missing",
        "hardware-field-missing",
        "hardware-not-an-object",
        "core-levels-not-objects",
        "no-repetitions",
        "wrong-command",
        "no-command",
        "repetitions-text",
        "repetitions-boolean",
        "recipes-missing",
        "recipes-not-an-object",
        "row-not-an-object",
        "sample-not-an-object",
        "row-covers-fewer-series",
        "row-covers-fewer-months",
        "wall-zero",
        "wall-negative",
        "wall-infinite",
        "stage-text",
        "stage-negative",
        "stage-negative-not-separable",
        "stage-null-not-separable",
    ],
)
def test_table7_refuses_a_malformed_result(
    command: str, damage: Callable[[Any], None], match: str, tmp_path: Path
) -> None:
    _table7_refuses(command, damage, match, tmp_path)


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (lambda doc: doc["revision"].update({"dirty": True}), "clean commit"),
        (lambda doc: doc.pop("revision"), "differ or are missing"),
        (lambda doc: doc["revision"].pop("commit"), "differ or are missing"),
        (lambda doc: doc["hardware"].pop("platform"), "differ or are missing"),
        (lambda doc: doc["revision"].update({"commit": "ab}cdefg" + "0" * 32}), "differ or are missing"),
        (lambda doc: doc["revision"].update({"commit": "379c6962"}), "differ or are missing"),
        (lambda doc: [row.update({"n_months": "1536"}) for row in doc["rows"]], "does not cover the other"),
        (lambda doc: doc["hardware"].update({"logical_cpus": "ten"}), "or mistyped"),
        (lambda doc: doc["hardware"].update({"memory_bytes": "32 GiB"}), "or mistyped"),
        (lambda doc: doc["hardware"].update({"processor": ["Apple M5"]}), "or mistyped"),
        (lambda doc: doc["hardware"]["core_levels"][0].update({"name": ["Super"]}), "or mistyped"),
        (lambda doc: doc["hardware"]["core_levels"][0].update({"physical_cores": "4"}), "or mistyped"),
        (lambda doc: doc.update({"equivalence": None}), "or mistyped"),
    ],
    ids=[
        "dirty",
        "no-revision",
        "no-commit",
        "no-platform",
        "commit-not-hexadecimal",
        "commit-abbreviated",
        "size-text",
        "logical-cpus-text",
        "memory-text",
        "processor-list",
        "core-level-name-list",
        "core-level-cores-text",
        "equivalence-null",
    ],
)
def test_table7_refuses_results_that_agree_but_are_unfit(
    damage: Callable[[Any], None], match: str, tmp_path: Path
) -> None:
    """The three files are damaged alike, so a comparison between them cannot show it."""
    ledger = pipeline.Ledger()
    for command in ("comparators", "library", "grid"):
        path = pipeline.RESULTS35 / pipeline.STORES35[command]
        damage(ledger.json(path, pipeline.STUDY35))
    table7 = importlib.import_module("m2_table7_performance")
    with pytest.raises(SystemExit, match=match):
        table7.render(tmp_path, ledger)
    assert not list(tmp_path.iterdir())


def test_performance_outputs_refuse_a_missing_result_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "RESULTS35", tmp_path)
    for name in ("m2_table7_performance", "m2_fig5_performance_grid"):
        module = importlib.import_module(name)
        ledger = pipeline.Ledger()
        with pytest.raises(SystemExit, match="missing the committed palmer_performance_"):
            module.render(tmp_path, ledger)


def test_performance_ignores_a_retained_rerun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rerun without --out leaves a second timestamped store beside the committed one; it is not read."""
    results = tmp_path / "benchmarks/results"
    results.mkdir(parents=True)
    pinned = results / pipeline.STORES35["grid"]
    pinned.write_bytes((pipeline.RESULTS35 / pipeline.STORES35["grid"]).read_bytes())
    (results / "palmer_performance_grid_20270101T000000Z.json").write_text("{}")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "RESULTS35", results)
    path, doc = pipeline.performance(pipeline.Ledger(), "grid")
    assert path == pinned
    assert doc["command"] == "grid"


POOL = {"workload": "grid", "mode": "pool", "backend": "rust", "blocks": 64, "threads": 8}


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        (
            lambda doc: _drop(doc, **POOL),
            "found 0",
        ),
        (lambda doc: _library_row(doc, **POOL).update({"summary": None}), "no summary that follows"),
        (lambda doc: _library_row(doc, **POOL).update({"equivalence_passed": False}), "equivalence"),
        (
            lambda doc: _library_row(doc, workload="grid", mode="block", backend="python").update({"summary": None}),
            "no summary",
        ),
        (lambda doc: doc["hardware"].update({"core_levels": []}), "Super cores"),
        (lambda doc: _library_row(doc, **POOL).update({"n_series": 5}), "same series and months"),
        (lambda doc: doc["hardware"].update({"core_levels": [4]}), "Super cores"),
        (lambda doc: _timed(_library_row(doc, **POOL), 0.0), "no summary that follows"),
        (lambda doc: _library_row(doc, **POOL).update({"n_series": [344]}), "same series and months"),
        (lambda doc: [row.update({"n_months": "1536"}) for row in doc["rows"]], "same series and months"),
    ],
    ids=[
        "pair-missing",
        "summary-none",
        "not-equivalent",
        "eager-summary-none",
        "no-super-cores",
        "size-differs",
        "core-level-not-an-object",
        "wall-zero",
        "size-not-a-number",
        "size-text",
    ],
)
def test_fig5_refuses_a_malformed_result(damage: Callable[[Any], None], match: str, tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    path = pipeline.RESULTS35 / pipeline.STORES35["grid"]
    damage(ledger.json(path, pipeline.STUDY35))
    fig5 = importlib.import_module("m2_fig5_performance_grid")
    with pytest.raises(SystemExit, match=match):
        fig5.render(tmp_path, ledger)


@pytest.mark.parametrize("run", ["a", "b"])
def test_second_machine_checks_both_manifests(run: str, tmp_path: Path) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    ledger.json(module.COMPARISON, STUDY37)["runs"][run]["manifest_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="different manifest"):
        module.render(tmp_path, ledger)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("differing", 1),
        ("compared", -1),
        ("nan_position_mismatches", 1),
        ("infinity_mismatches", 1),
        ("max_abs_difference", 1.0),
    ],
)
def test_second_machine_rejects_an_inconsistent_row(field: str, change: float, tmp_path: Path) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    ledger.json(module.COMPARISON, STUDY37)["stored_outputs"]["phdi"][field] += change
    with pytest.raises(SystemExit, match="inconsistent land comparison"):
        module.render(tmp_path, ledger)


@pytest.mark.parametrize(
    "damage",
    [
        lambda record, manifest: record["runs"]["b"]["tier"].update(months=527),
        lambda record, manifest: manifest["tier"].update(months=527),
        lambda record, manifest: manifest["inputs"]["prcp"].update(sha256="0" * 64),
        lambda record, manifest: manifest.update(calibration_years=[1931, 1990]),
        lambda record, manifest: record["runs"]["a"]["tier"].update(months=527),
        lambda record, manifest: manifest["inputs"]["tavg"].update(crc32="other"),
        lambda record, manifest: manifest["inputs"]["usgs_awc"].update(crc32="other"),
        lambda record, manifest: record.update(same_tier=False),
        lambda record, manifest: record.update(same_source_files=False),
        lambda record, manifest: record.update(cells=record["cells"] - 1),
    ],
    ids=[
        "record-tier",
        "manifest-tier",
        "manifest-source",
        "manifest-calibration",
        "record-tier-a",
        "manifest-tavg",
        "manifest-awc",
        "same-tier",
        "same-source-files",
        "land-cells",
    ],
)
def test_second_machine_checks_the_record_against_its_manifests(
    damage: Callable[[Any, Any], None], tmp_path: Path
) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    damage(ledger.json(module.COMPARISON, STUDY37), ledger.json(module.MACHINE2, STUDY37))
    with pytest.raises(SystemExit, match="calibration or land coverage differ"):
        module.render(tmp_path, ledger)


def test_second_machine_accepts_exact_agreement(tmp_path: Path) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    row = ledger.json(module.COMPARISON, STUDY37)["stored_outputs"]["phdi"]
    row.update(differing=0, one_ulp=0, more_than_one_ulp=0, largest=[], max_abs_difference=0.0)
    module.render(tmp_path, ledger)
    assert ledger.entries["machine-phdi"]["value"] == 0


def _edited_prose(ledger: Any, name: str, old: str, new: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``ledger`` read the text source called ``name`` with ``old`` replaced by ``new``."""
    read = ledger.text

    def edited(path: Path, study: str) -> str:
        text = read(path, study)
        if path.name != name:
            return text
        assert old in text
        return text.replace(old, new)

    monkeypatch.setattr(ledger, "text", edited)


@pytest.mark.parametrize(
    ("name", "old", "new", "match"),
    [
        ("README.md", "within 0.01 in in", "within 0.02 in in", "water-balance-months"),
        ("README.md", "| H2 coefficients |", "| H2 coefficient |", "coefficient-cases"),
        ("README.md", "Within 0.02 of the printed X", "Within 0.03 of the printed X", "x-months"),
        ("README.md", "| H6 X, Wells lineage |", "| H6 X, Wells port |", "wells-months-differing"),
        ("README.md", "first-run bound is exceeded", "first bound is exceeded", "phat-months-over-first-bound"),
        ("README.md", "the 151 months outside", "the 150 months outside", "do not add up"),
        ("palmer-provenance.md", "| 25 |", "| 27 |", "incomplete standard Palmer trace"),
    ],
)
def test_prose_source_without_the_quoted_result_is_fatal(
    name: str, old: str, new: str, match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    _edited_prose(ledger, name, old, new, monkeypatch)
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


def test_worked_example_results_come_from_the_outcome_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("m2_evidence")
    ledger = pipeline.Ledger()
    quoted = "> H5 X, pdi.f lineage | Within 0.02 of the printed X in 31 of 40 months.\n\n"
    _edited_prose(ledger, "README.md", "| H1 water balance |", quoted + "| H1 water balance |", monkeypatch)
    module.render(tmp_path, ledger)
    assert ledger.entries["literature-x-months-within"]["value"] == 32


MATCHED = "intercomparison/studies/palmer-matched-inputs/results/matched.json"
PROGRAMS = "intercomparison/studies/palmer-matched-inputs/results/ncei-programs.json"
POSTHOC = "intercomparison/studies/palmer-matched-inputs/results/posthoc-v3.4.1.json"
FIDELITY = "intercomparison/studies/refimpl-46-pdi-fidelity/results/fidelity.json"
ORDER = "intercomparison/studies/refimpl-46-pdi-fidelity/results/order-pair-v3.4.1.json"


def _spoil(store: Any, path: tuple[Any, ...], value: Any) -> None:
    for key in path[:-1]:
        store = store[key]
    store[path[-1]] = value


@pytest.mark.parametrize(
    ("name", "path", "value", "match"),
    [
        (MATCHED, ("matched", "1895-2022", "phdi", "months"), 528_383, "does not cover every"),
        (MATCHED, ("matched", "whole_record", "z", "months"), 544_551, "does not cover every"),
        (MATCHED, ("matched", "1895-2022", "pmdi", "over_0.0051"), 1, "no longer matches nClimDiv"),
        (MATCHED, ("matched", "without_last_24_months", "z", "over_0.0051"), 1, "last 24 months"),
        (MATCHED, ("matched", "whole_record", "pmdi", "over_0.0051"), 1, "PMDI or Z-Index"),
        (MATCHED, ("matched", "whole_record", "z", "over_0.0051"), 1, "PMDI or Z-Index"),
        (MATCHED, ("attribution", "paper", "max_abs"), 7.0, "registered comparison"),
        (MATCHED, ("attribution", "constants_and_revisions_to_2024", "over_0.05"), 1, "December 2024"),
        (MATCHED, ("nearer_recursion", "pdi_matches"), 33_634, "no longer within 0.0051"),
        (MATCHED, ("environment", "git_dirty"), True, "uncommitted"),
        (PROGRAMS, ("pdi_v2", "against_product_over_0.01", "z", "over"), 1, "pdi_v2.f90 no longer gives"),
        (PROGRAMS, ("pdi_v2", "against_product_over_0.01"), {}, "pdi_v2.f90 does not cover every index"),
        (
            PROGRAMS,
            ("pdi_v2", "against_product_over_0.01", "z", "months"),
            544_551,
            "pdi_v2.f90 does not cover every index",
        ),
        (
            PROGRAMS,
            ("pdi_v2", "record_cut_in_2022_then_extended", "pdsi", "returned_to_the_library"),
            184,
            "the longer record no longer gives",
        ),
        (PROGRAMS, ("inputs", "tmpcdv", "sha256"), "0" * 64, "other inputs"),
        (POSTHOC, ("environment", "git_dirty"), True, "uncommitted"),
        (POSTHOC, ("inputs", "tmpcdv", "sha256"), "0" * 64, "other inputs"),
        (POSTHOC, ("constants_and_calendar", "rows", "1998_29", "over_0.05"), 1, "not the registered comparison"),
        (POSTHOC, ("library", "tag"), "v3.5.0", "not about release v3.4.1"),
        (POSTHOC, ("constants_and_calendar", "rows", "2024_28", "new"), 51, "does not count the months"),
        (POSTHOC, ("constants_and_calendar", "rows", "1998_28", "resolved"), 15, "does not count the months"),
        (POSTHOC, ("constants_and_calendar", "months_over_0.05", "sha256"), "0" * 64, "is not the file"),
        (POSTHOC, ("constants_and_calendar", "months_over_0.05", "first_month"), "1896-01", "1900 and 1901"),
        (POSTHOC, ("latest_months", "phdi", "months"), [], "other late months"),
        (POSTHOC, ("latest_months", "pdsi", "months", 0, "library"), 0.92, "other late months"),
        (POSTHOC, ("latest_months", "phdi", "months", 0, "division"), "3003", "other late divisions"),
        (POSTHOC, ("latest_months", "phdi", "months", 0, "month"), "1900-01", "outside the last two years"),
        (POSTHOC, ("latest_months", "phdi", "months", 0, "month"), "2024-11", "outside the last two years"),
        (POSTHOC, ("latest_months", "phdi", "months", 0, "class", "as_computed"), 1, "another category than its value"),
        (POSTHOC, ("latest_months", "pdsi", "class_changes", "as_computed", "library_drier"), 0, "category changes"),
        (MATCHED, ("matched", "without_last_24_months", "pdsi", "months"), 1, "24 months of every division"),
    ],
)
def test_matched_inputs_refuses_a_record_that_does_not_support_the_text(
    name: str, path: tuple[Any, ...], value: Any, match: str, tmp_path: Path
) -> None:
    """The paper says "every division and month", so a record with one exception must stop the build."""
    ledger = pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / name, pipeline.STUDY_MATCHED), path=path, value=value)
    module = importlib.import_module("m2_matched_inputs")
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


def test_matched_inputs_refuses_a_late_phdi_month_that_changes_its_category(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    record = ledger.json(pipeline.ROOT / POSTHOC, pipeline.STUDY_MATCHED)
    month = record["latest_months"]["phdi"]["months"][0]
    month["library"], month["class"]["as_computed"] = -0.5, -1  # a boundary value belongs to the drier category
    module = importlib.import_module("m2_matched_inputs")
    with pytest.raises(SystemExit, match="a late PHDI month changes its category"):
        module.render(tmp_path, ledger)


def test_matched_inputs_refuses_constants_that_resolve_other_months_with_equal_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With either calendar the same months are resolved, which equal counts alone do not show."""
    ledger = pipeline.Ledger()
    read = ledger.array

    def swapped(path: Path, study: str) -> dict[str, Any]:
        stored = read(path, study)
        months = {name: stored[name].copy() for name in stored.files}
        first, row = months["1998_29"], months["2024_28"]
        row[tuple(np.argwhere(first & row)[0])] = False
        row[tuple(np.argwhere(first & ~stored["2024_28"])[0])] = True
        return months

    monkeypatch.setattr(ledger, "array", swapped)
    module = importlib.import_module("m2_matched_inputs")
    with pytest.raises(SystemExit, match="with either calendar"):
        module.render(tmp_path, ledger)


def test_matched_inputs_print_the_numbers_of_the_report(built: Path) -> None:
    text = {key: entry["text"] for key, entry in _entries(built).items() if key.startswith(("matched-", "nclimdiv-"))}
    assert (text["nclimdiv-pooled-median"], text["nclimdiv-within-share"]) == ("0.0127", "86.2")
    assert (text["matched-months"], text["matched-record-months"], text["matched-last-month"]) == (
        "528,384",
        "544,552",
        "November 2026",
    )
    assert [text[f"matched-late-{k}"] for k in ("pdsi", "phdi", "pdsi-divisions", "pdsi-max")] == [
        "137",
        "3",
        "50",
        "5.4",
    ]
    assert [text[f"matched-constants-{k}"] for k in ("over", "share")] == ["904", "98.8"]
    assert [text[f"matched-z-{k}-share"] for k in ("pdi", "wells")] == ["99.7", "94.6"]
    assert [text[f"matched-x2-{k}"] for k in ("months", "zero", "updated")] == ["181", "181", "10"]
    assert [text[f"matched-{k}"] for k in ("recursions-differ", "pdi-nearer", "pdi-nearer-share")] == [
        "33,635",
        "32,499",
        "96.6",
    ]
    assert [text[f"matched-z-pdi-{k}"] for k in ("within", "outside", "outside-late", "outside-before")] == [
        "526,995",
        "1,389",
        "611",
        "778",
    ]
    assert [text[f"matched-isolation-{k}"] for k in ("months", "per-division", "one-process")] == [
        "10,488",
        "100.0",
        "0",
    ]
    assert [text[f"matched-constants-{k}"] for k in ("resolved", "new", "resolved-share")] == ["71,820", "50", "98.8"]
    assert [text[f"matched-calendar-{k}"] for k in ("moved", "resolved", "new")] == ["20", "16", "4"]
    assert [text[f"matched-formula-{k}"] for k in ("moved", "over")] == ["15", "72,661"]
    assert [text[f"matched-constants-only-resolved{k}"] for k in ("", "-share")] == ["71,807", "98.8"]
    assert [text[f"matched-late-{k}"] for k in ("drier", "wetter", "same", "opposite")] == ["92", "42", "3", "84"]
    assert [text[f"matched-late-{k}"] for k in ("window", "share")] == ["8,256", "1.7"]
    assert [text[f"matched-late-{k}"] for k in ("first", "last")] == ["June 2025", "October 2026"]
    indices = ("pdsi", "phdi", "pmdi", "z")
    assert [text[f"matched-rounding-{index}"] for index in indices] == ["36", "43", "51", "28"]
    largest = [text[f"matched-to-2022-{index}-max-d-long"] for index in indices]
    assert largest == ["0.005002", "0.005002", "0.005005", "0.005002"]


def test_pdi_f_details_print_the_numbers_of_the_report(built: Path) -> None:
    """Sections 4.4 and 4.5 of pdi-f-fidelity.md."""
    text = {key: entry["text"] for key, entry in _entries(built).items()}
    single = ("division", "max", "months", "first", "last", "probability-double", "probability-single")
    assert [text[f"fidelity-single-{k}"] for k in single] == [
        "0907",
        "1.09",
        "14",
        "May 1915",
        "June 1916",
        "99.99997",
        "100.00006",
    ]
    assert [text[f"order-division-{k}"] for k in (1, 2)] == ["4508", "4509"]
    # the key names the division that runs first; the other one changes
    assert [text[f"order-4508-first-{k}"] for k in ("months", "max")] == ["53", "3.86"]
    assert [text[f"order-4509-first-{k}"] for k in ("months", "max")] == ["21", "0.44"]
    reads = ("reads", "reads-previous", "reads-earlier", "reads-back", "reads-unwritten")
    assert [text[f"order-{k}"] for k in reads] == ["20,859", "14,489", "6,247", "12", "123"]


SINGLE = ("pdi_f_builds", "worst_pdsi_division_single_vs_double")
PROBABILITY = {
    build: (*SINGLE, "first_spell_state_difference", build, "end_probability_percent") for build in ("double", "single")
}


@pytest.mark.parametrize(
    ("name", "path", "value", "match"),
    [
        (FIDELITY, (*SINGLE, "consecutive"), False, "not one run"),
        (FIDELITY, (*SINGLE, "months_over_reporting_precision"), 13, "not one run"),
        (FIDELITY, (*SINGLE, "first_spell_state_difference", "month"), 6, "where the spell states part"),
        (FIDELITY, PROBABILITY["double"], 100.0, "no longer goes on"),
        (FIDELITY, PROBABILITY["single"], 99.9, "no longer goes on"),
        (ORDER, ("post_hoc",), False, "not a post hoc record"),
        (ORDER, ("environment", "git_dirty"), True, "clean checkout"),
        (ORDER, ("arrays", "stored_digest_reproduced"), True, "another digest"),
        (ORDER, ("arrays", "platform"), "macOS-26-arm64", "rebuilt on Linux"),
        (ORDER, ("arrays", "library", "tag"), "v3.5.0", "not about release v3.4.1"),
        (ORDER, ("runs", 1, "order"), ["4508", "4509"], "both orders"),
        (ORDER, ("runs", 0, "divisions", "4508", "pmdi", "months_over_1e-6"), 1, "which runs first"),
        (ORDER, ("all_divisions", "unassigned_reads", "never_written"), 122, "do not add up"),
    ],
)
def test_pdi_f_details_refuse_a_record_that_does_not_support_the_text(
    name: str, path: tuple[Any, ...], value: Any, match: str, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / name, "refimpl-46-pdi-fidelity"), path=path, value=value)
    module = importlib.import_module("m2_evidence")
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


JONKING93 = "intercomparison/studies/palmer-jonking93-variants/results/variants.json"
LARGEST = "intercomparison/studies/palmer-jonking93-variants/results/largest-difference-v3.4.1.json"
DRIVER = "intercomparison/studies/palmer-jonking93-variants/results/entry-point-v3.4.1.json"


@pytest.mark.parametrize(
    ("name", "path", "value", "match"),
    [
        (JONKING93, ("registered_inputs", "as_published", "own_recursion", "max_abs"), 7.0, "not the registered run"),
        (JONKING93, ("registered_inputs", "all_three", "library_recursion", "divisions_over_5"), 1, "account for"),
        (JONKING93, ("environment", "git_dirty"), True, "uncommitted"),
        (LARGEST, ("largest", "difference"), 38.0, "not that of variants.json"),
        (LARGEST, ("inputs", "pet", "missing_or_negative"), 1, "missing or negative"),
        (LARGEST, ("inputs", "precips", "same_in_both"), False, "inputs of the two calculations differ"),
        (LARGEST, ("month", "delta", "library"), 0.1, "is not zero"),
        (LARGEST, ("arrays", "platform"), "Linux, another build", "made from other arrays"),
        (DRIVER, ("the_copy_repeats_pdsi_bit_for_bit",), False, "no longer repeats"),
        (DRIVER, ("within_limits",), False, "no longer repeats"),
        (DRIVER, ("largest", "k"), 1.0, "more than Z"),
    ],
)
def test_jonking93_records_refuse_what_does_not_support_the_text(
    name: str, path: tuple[str, ...], value: Any, match: str, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / name, pipeline.STUDY_JONKING93), path=path, value=value)
    module = importlib.import_module("m2_jonking93")
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


def test_jonking93_variants_print_the_numbers_of_the_report(built: Path) -> None:
    entries = _entries(built)
    # on NCEI's inputs, by the Section 4 category rule
    same = [entries[f"jk-{variant}-ncei-same"]["text"] for variant in ("as-published", "all-three")]
    assert same == ["93.5", "97.4"]
    cells = {
        (variant, recursion): [
            entries[f"jk-{variant}-{recursion}-{name}"]["text"] for name in ("mae", "max-d", "over-5")
        ]
        for variant in ("as-published", "loss-floored", "monthly-t", "one-run", "all-three")
        for recursion in ("own", "library")
    }
    assert cells["as-published", "own"] == ["0.083", "38.3", "33"]
    assert cells["loss-floored", "own"][0] == "0.055"
    assert [cells[v, "library"] for v in ("as-published", "loss-floored", "monthly-t", "one-run", "all-three")] == [
        ["0.055", "38.3", "33"],
        ["0.025", "8.2", "21"],
        ["0.037", "38.1", "27"],
        ["0.048", "38.3", "27"],
        ["0.000", "3.7", "0"],
    ]
    text = {key: entry["text"] for key, entry in entries.items()}
    largest = ("division", "month", "library", "package", "delta", "floored")
    assert [text[f"jk-largest-{k}"] for k in largest] == [
        "3904",
        "December 1896",
        "3.05",
        r"\ensuremath{-35.29}",
        r"\ensuremath{-361.85}",
        "0.07",
    ]
    assert text["jk-driver-divisions"] == "0101, 0807 and 3904"
    assert text["jk-driver-max"] == r"\ensuremath{2.8\times10^{-14}}"
    assert text["rebuilt-labels-moved"] == "7"
    assert text["rebuilt-max-d"] == r"\ensuremath{6.5\times10^{-6}}"


def test_calibration_and_category_shares_print_the_numbers_of_the_reports(built: Path) -> None:
    text = {key: entry["text"] for key, entry in _entries(built).items()}
    assert [text[f"calibration-only-{key}"] for key in ("r", "slope", "grid-mean", "left", "median-abs")] == [
        "0.996",
        "1.00",
        "0.48",
        "0.04",
        "0.4",
    ]
    assert [text[f"perproc-pdsi-{run}-same"] for run in ("registered", "per-process")] == ["96.7", "97.1"]
    assert text["agree-library-python-pdsi--nclimdiv-pdsi-same-min"] == "80.5"
    assert [text[f"matched-extension-{index}"] for index in ("pdsi", "phdi")] == ["185", "20"]
    assert text["matched-rounding-pdsi"] == "36"


CATEGORIES = "intercomparison/studies/palmer-recursion-categories/results/categories.json"


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("harness", "git_dirty"), True, "uncommitted"),
        (("traces", "0101", "months"), [], "months 288 to 309"),
        (("traces", "0101", "month_before", "index"), 286, "the month before division 0101's series"),
        (("traces", "0101", "wells_alone_establishes"), ["1919-03"], "not those of the report"),
        (("traces", "0101", "same_pdsi_again"), "1920-08", "between the stored marks"),
        (("traces", "0501", "first_different_state"), r"\input{x}-10", "where a month is expected"),
        (("traces", "0501", "first_different_state"), "\u0661\u0669\u0661\u0665-10", "where a month is expected"),
    ],
)
def test_division_0101_figure_refuses_a_record_whose_marks_do_not_follow(
    path: tuple[str, ...], value: Any, match: str, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / CATEGORIES, pipeline.STUDY_CATEGORIES), path=path, value=value)
    module = importlib.import_module("m2_fig_division_0101_divergence")
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


@pytest.mark.parametrize(
    ("row", "side", "x3"),
    [
        (2, "pdi", 1.0),  # both recursions hold a spell in March 1919
        (1, "wells", 0.6),  # the wet spell of March 1919 began the month before
        (None, "wells", -0.6),  # the dry spell of January 1919 began before the series
    ],
)
def test_division_0101_figure_refuses_a_mark_that_is_not_a_new_wells_spell(
    row: int | None, side: str, x3: float, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    series = ledger.json(pipeline.ROOT / CATEGORIES, pipeline.STUDY_CATEGORIES)["traces"]["0101"]
    (series["month_before"] if row is None else series["months"][row])[side]["x3"] = x3
    module = importlib.import_module("m2_fig_division_0101_divergence")
    with pytest.raises(SystemExit, match="alone establish a new spell"):
        module.render(tmp_path, ledger)


def test_division_0101_figure_draws_the_stored_series_and_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    top, bottom = _drawn("m2_fig_division_0101_divergence", tmp_path=tmp_path, monkeypatch=monkeypatch).axes
    rows = _store(CATEGORIES)["traces"]["0101"]["months"]
    assert [patch.get_height() for patch in top.patches] == [row["z"] for row in rows]
    for line, side in zip(bottom.lines, ("pdi", "wells"), strict=False):
        assert list(line.get_ydata()) == [row[side]["pdsi"] for row in rows]
    assert [text.get_text() for text in bottom.texts] == ["E", "E", "PDSI equal again"]
    assert [text.xy[0] for text in bottom.texts[:2]] == [0, 2]  # January and March 1919


def test_recursion_categories_print_the_numbers_of_the_report(built: Path) -> None:
    text = {key: entry["text"] for key, entry in _entries(built).items() if key.startswith("categories-")}
    assert [text[f"categories-{k}"] for k in ("over-0.005", "over-0.05", "over-one-class")] == [
        "30,824",
        "25,228",
        "867",
    ]
    assert [text[f"categories-established-{k}"] for k in ("changed", "share")] == ["933", "0.38"]
    assert [text[f"categories-share-{k}"] for k in ("min", "median", "max")] == ["0.065", "1.8", "5.6"]
    assert [text[f"categories-{rule}-episodes-removed"] for rule in ("e", "a", "c", "t", "tol")] == [
        "3,422",
        "164",
        "21",
        "0",
        "0",
    ]
    assert text["categories-0101-x3-1919-03"] == "0.704"
    assert text["categories-0101-same-pdsi-again"] == "September 1920"


def test_recursion_tables_print_the_numbers_of_the_report(built: Path) -> None:
    """The tables of palmer-recursion-divergence.md, "Post hoc: categories, single changes and traces"."""
    rows = {
        name: [
            line.removesuffix(r" \\").split(" & ")
            for line in (built / "tables" / f"table-recursion-{name}.tex").read_text(encoding="utf-8").splitlines()
            if " & " in line
        ]
        for name in ("categories", "episodes", "rules")
    }
    matrix = _store(CATEGORIES)["category_matrix"]["months"]
    printed = [[int(cell.replace(",", "")) for cell in row[1:]] for row in rows["categories"][-11:]]
    assert printed == matrix
    episodes = {row[0]: (row[1], row[2]) for row in rows["episodes"][1:]}
    counts = [[int(cell.replace(",", "")) for cell in cells] for cells in episodes.values()]
    assert [sum(column) for column in zip(*counts[:-1], strict=True)] == counts[-1] == [3_789, 33_213]
    attribution = _store(DIVERGENCE)["attribution"]
    found = [attribution[f"{unit}_by_label"] for unit in ("episodes", "months")]
    names = {label.replace("+", " + "): label for label in found[0] if label != "overdetermined:E+A"}
    names |= {"None (changing E or A is enough)": "overdetermined:E+A"}
    assert dict(zip(list(episodes)[:-1], counts[:-1], strict=True)) == {
        name: [unit[label] for unit in found] for name, label in names.items()
    }
    assert rows["rules"][-5:] == [
        ["Establishment (E)", "3,422", "2,846", "611", "3,603", "32,119", "8"],
        ["Abatement offset (A)", "164", "32,316", "8", "220", "1,255", "98"],
        ["Candidate carried (C)", "21", "33,004", "0", "68", "936", "501"],
        ["Termination (T)", "0", "33,213", "0", "90", "766", "20"],
        ["Tolerances", "0", "33,213", "0", "0", "0", "0"],
    ]


def test_recursion_case_and_bounds_print_the_numbers_of_the_report(built: Path) -> None:
    text = {key: entry["text"] for key, entry in _entries(built).items()}
    sides = ("pdi-probability", "wells-probability", "pdi-pdsi", "wells-pdsi", "pdi-sum", "wells-sum")
    assert [text[f"categories-0501-{k}"] for k in sides] == [
        "3.009",
        "3.029",
        "7.955",
        r"\ensuremath{-}0.180",
        "0.06",
        r"\ensuremath{-}0.04",
    ]
    before = ("start-x3", "before-x1", "before-x2", "before-x3", "before-pdi-probability", "before-wells-probability")
    assert [text[f"categories-0501-{k}"] for k in before] == [
        "9.069",
        "1.081",
        r"\ensuremath{-}0.148",
        "1.523",
        "34.3",
        "35.8",
    ]
    months = ("last-same-state", "last-same-candidates", "decision")
    assert [text[f"categories-0501-{k}"] for k in months] == ["September 1915", "August 1917", "September 1917"]
    assert [text[f"recursion-{k}"] for k in ("half-life", "rounding-step", "rounding-limit", "rounding-total")] == [
        "6.4",
        "0.0017",
        "0.016",
        "0.021",
    ]
    assert [text[f"diverge-{k}"] for k in ("with-c-episodes", "with-c-months", "with-t-months")] == [
        "68",
        "677",
        "1,127",
    ]


@pytest.mark.parametrize(
    ("name", "path", "value", "match"),
    [
        (CATEGORIES, ("category_matrix", "values_on_a_boundary"), 1, "lies on a category boundary"),
        (CATEGORIES, ("category_matrix", "classes", 0), "drought", "eleven categories"),
        (CATEGORIES, ("category_matrix", "months", 0, 0), 17_826, "does not add up"),
        (CATEGORIES, ("single_rules", "rules", "Tol", "only_this_changed", "months_new"), 1, "tolerances alone"),
        (CATEGORIES, ("single_rules", "rules", "T", "only_this_changed", "months_new"), 1, "termination rule alone"),
        (
            CATEGORIES,
            ("single_rules", "rules", "Tol", "all_but_this_changed", "months_left"),
            1,
            "needs the tolerances",
        ),
        (CATEGORIES, ("traces", "0501", "largest_difference"), "1915-11", "first month in which the states differ"),
        (CATEGORIES, ("traces", "0501", "last_same_state"), "1917-12", "does not start in the last month"),
        (CATEGORIES, ("traces", "0501", "months", 0, "wells", "x1"), 0.5, "not the same in 1915-09"),
        (CATEGORIES, ("traces", "0501", "months", 27, "wells", "x2"), 0.5, "not the same in 1917-12"),
        (CATEGORIES, ("traces", "0501", "first_different_fields"), ["x1"], "more than the end probability"),
        (CATEGORIES, ("traces", "0501", "months", 1, "wells", "category"), 1, "extremely wet and near normal"),
        (CATEGORIES, ("traces", "0501", "months", 5, "wells", "x1"), 9.0, "does not differ in every month"),
        (CATEGORIES, ("traces", "0501", "months", 24, "wells", "end_probability"), 0.0, "does not cancel the end"),
        (CATEGORIES, ("traces", "0501", "months", 27, "pdi", "end_probability"), 99.0, "not the same in 1917-12"),
        (
            CATEGORIES,
            ("traces", "0501", "months", 27),
            {"month": "1917-12"}
            | {
                side: {"x1": 0.0, "x2": 0.0, "x3": 0.0, "pdsi": 0.0, "end_probability": 99.0}
                for side in ("pdi", "wells")
            },
            "does not end in the month",
        ),
        (CATEGORIES, ("traces", "0501", "months", 24, "z"), 1.0, "do not explain the decision"),
        (CATEGORIES, ("category_matrix", "months"), [[1]], "eleven categories"),
        (DIVERGENCE, ("attribution", "episodes_by_label", "T"), 1, "needs T without E"),
        (DIVERGENCE, ("attribution", "episodes_by_label", "Tol"), 1, "other than the four rules"),
        (DIVERGENCE, ("attribution", "months_by_label", "E+T"), 1_009, "do not add up"),
        (DIVERGENCE, ("post_hoc", "drought_classes", "-2", "enter"), 2, "at or below -2"),
        (DIVERGENCE, ("largest_by_label", "A", "month"), 11, "not of the largest difference"),
    ],
)
def test_recursion_tables_refuse_a_record_that_does_not_support_the_text(
    name: str, path: tuple[Any, ...], value: Any, match: str, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    for module in ("m2_fig4_divergence_rate", "m2_fig_division_0101_divergence"):  # the tables reuse their entries
        importlib.import_module(module).render(tmp_path, ledger)
    study = pipeline.STUDY_CATEGORIES if name == CATEGORIES else pipeline.STUDY29
    _spoil(store=ledger.json(pipeline.ROOT / name, study), path=path, value=value)
    tables = importlib.import_module("m2_recursion_tables")
    with pytest.raises(SystemExit, match=match):
        tables.render(tmp_path, ledger)


def test_recursion_bounds_refuse_a_report_without_the_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(target=pipeline.Ledger, name="text", value=lambda *_: "no factor here")
    tables, ledger = importlib.import_module("m2_recursion_tables"), pipeline.Ledger()
    with pytest.raises(SystemExit, match="does not give the factor"):
        tables._bounds(ledger)


def test_table4_refuses_another_rule_record_with_other_registered_shares(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    record = ledger.json(pipeline.RESULTS31 / "category-rule-v3.4.1.json", pipeline.STUDY31)
    record["pairs"]["library-python/pdsi vs nclimdiv"]["pdsi"]["drier"]["median_share"] = 0.5
    table = importlib.import_module("m2_table4_agreement")
    with pytest.raises(SystemExit, match="does not give the registered median_share"):
        table.render(tmp_path, ledger)


def test_table4_refuses_another_rule_record_without_every_index(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    record = ledger.json(pipeline.RESULTS31 / "category-rule-v3.4.1.json", pipeline.STUDY31)
    del record["pairs"]["library-python/pdsi vs nclimdiv"]["pmdi"]
    table = importlib.import_module("m2_table4_agreement")
    with pytest.raises(SystemExit, match="does not cover the indices"):
        table.render(tmp_path, ledger)


CALIBRATION = "intercomparison/studies/palmer-matched-inputs/results/calibration.json"


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("mean_difference_against_grid", "pearson_r"), 0.9, "no longer gives"),
        (("mean_difference_against_grid", "slope_of_grid_on_calibration"), 0.9, "no longer gives"),
        (("inputs", "tmpcdv", "sha256"), "0" * 64, "other inputs"),
    ],
)
def test_calibration_refuses_a_record_that_does_not_support_the_text(
    path: tuple[str, ...], value: Any, match: str, tmp_path: Path
) -> None:
    ledger = pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / CALIBRATION, pipeline.STUDY_MATCHED), path=path, value=value)
    module = importlib.import_module("m2_matched_inputs")
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


def test_nclimdiv_inputs_table_starts_from_the_registered_inputs_and_ends_at_the_published_precision(
    built: Path,
) -> None:
    lines = (built / "tables" / "table-nclimdiv-inputs.tex").read_text(encoding="utf-8").splitlines()
    rows = [
        [cell.strip() for cell in line.removesuffix(r" \\").split(" & ")] for line in lines if line.count(" & ") == 4
    ]
    assert [row[1:] for row in rows[1:6]] == [
        ["72,674", "3,536", "7.63", "0.033"],
        ["904", "524", "6.02", "0.0030"],
        ["606", "509", "6.02", "0.0026"],
        ["8", "8", "4.04", "0.0025"],
        ["0", "0", "0.00500", "0.0025"],
    ]
    assert [row[:3] for row in rows[-4:]] == [
        ["PDSI", "137", "128"],
        ["PHDI", "3", "0"],
        ["PMDI", "0", "0"],
        ["Z-Index", "0", "0"],
    ]


WORKED = "docs/research/reference-papers/palmer-worked-examples.json"


def test_worked_examples_print_the_numbers_of_the_report(built: Path) -> None:
    """palmer-worked-examples.md, sections 1 to 3, and the divisions of the extended record."""
    text = {key: entry["text"] for key, entry in _entries(built).items()}
    assert [text[f"overwrite-{key}"] for key in ("before", "settled", "rewritten", "after")] == [
        rf"\ensuremath{{{value}}}" for value in ("-1.80", "1.00", "-0.62", "1.90")
    ]
    assert (text["calibration-calendar-months"], text["smallest-awc"]) == ("4,128", "4.0")
    assert (text["matched-extension-pdsi-divisions"], text["matched-extension-phdi-divisions"]) == ("49", "11")


def test_provenance_table_parts_what_the_library_writes_from_what_the_user_supplies(built: Path) -> None:
    table = (built / "tables" / "table-provenance-record.tex").read_text(encoding="utf-8")
    written, supplied = table.split(r"\emph{Supplied by the user}")
    record = _store(WORKED)["provenance"]
    assert record["software"]["git_commit"][:12] in written
    assert record["record_id"].removeprefix("sha256:")[:12] in written
    assert "kernel not recorded" in written
    for item in record["inputs"][:2]:
        assert item["checksum"]["value"][:12] in supplied
        assert item["source"]["name"] in supplied
        assert item["checksum"]["value"][:12] not in written
        assert item["source"]["name"] not in written
    assert record["inputs"][0]["identifiers"]["version"] not in written


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("release",), "3.4.2", "another release"),
        (("end_of_record_overwrite", "months", 3, "pdsi_old_rule"), 0.0, "fifth month alone"),
        (("end_of_record_overwrite", "months", 4, "pdsi_before_final_write"), 0.0, "fifth month alone"),
        (("calibration", "zero_supply"), 1, "has a zero"),
        (("calibration", "zero_mean_departure"), 1, "has a zero"),
        (("calibration", "divisions"), 343, "not of the same divisions"),
        (("provenance", "software", "version"), "3.4.2", "no longer has the fields"),
        (("provenance", "inputs", 1, "attributes", "units"), "mm", "no longer has the fields"),
        (("provenance", "inputs", 0, "checksum", "algorithm"), "md5", "no longer has the fields"),
        (("provenance", "inputs", 1, "checksum", "object"), "variable", "no longer has the fields"),
        (("provenance", "backend", "native_extension"), "not-installed", "no longer has the fields"),
        (("provenance", "backend", "kernel_selection"), "rust", "no longer has the fields"),
        (("provenance", "record_id"), "sha512:77d5d34294ea", "no longer has the fields"),
        (("provenance", "parameters", "awc"), "7.0", "no longer has the fields"),
        (("provenance", "inputs", 0, "role"), "pet", "no longer has the fields"),
        (("provenance", "inputs", 1, "coordinates", "time", "size"), 1_535, "no longer has the fields"),
        (("provenance", "inputs", 1, "identifiers", "version"), "1.1.0", "no longer has the fields"),
    ],
)
def test_worked_examples_refuse_a_record_that_does_not_support_the_text(
    path: tuple[Any, ...], value: Any, match: str, tmp_path: Path
) -> None:
    module, ledger = importlib.import_module("m2_worked_examples"), pipeline.Ledger()
    _spoil(store=ledger.json(pipeline.ROOT / WORKED, module.STUDY), path=path, value=value)
    with pytest.raises(SystemExit, match=match):
        module.render(tmp_path, ledger)


def test_missing_prose_source_is_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("m2_evidence")
    monkeypatch.setattr(module, "FIDELITY", pipeline.ROOT / "missing")
    ledger = pipeline.Ledger()
    with pytest.raises(FileNotFoundError, match="fidelity.json"):
        module.render(tmp_path, ledger)
