"""The manuscript figure and table pipeline renders committed result stores reproducibly (REFIMPL-40)."""

from __future__ import annotations

import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import shutil
import sys
from collections import defaultdict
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
        "figures/figure-conus-drought-month.pdf",
        "figures/figure-conus-division-difference.pdf",
    } <= {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.pdf")}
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
        key for key, entry in entries.items() if any(word in key + entry["metric"] for word in SELF_CALIBRATING)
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
    node = _store(entry["source"])
    for part in entry["metric"].split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return len(node) if isinstance(node, (dict, list)) else node


def test_ledger_entries_cite_hashed_sources_and_the_study_manifest(built: Path) -> None:
    doc = json.loads((built / "numbers.json").read_text(encoding="utf-8"))
    assert doc["entries"]["h3-share-percent"]["text"] == "6.286"
    assert {entry["source"] for entry in doc["entries"].values()} <= set(doc["sources"])
    for key, entry in doc["entries"].items():
        assert _pointed_at(entry) == entry["value"], key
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


LEDGER = {
    "h3-share-percent": {"text": "6.286"},
    "months": {"text": "11,667"},
    "tiny": {"text": r"\ensuremath{4.22\times10^{-12}}"},
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"The rate is \ledger{h3-share-percent}\% (6.286\%) over 11,667 months~\citep{palmer1965}.", []),
        (r"Section~\ref{sec:2} and Fig.~\ref{fig:3}, H1a, H2b and rung P0.", []),
        ("% ledger-allow: 1931 1990\nCalibration Period 1931--1990.", []),
        ("A comment % with 42 in it", []),
        (r"\includegraphics[width=0.5\textwidth]{figures/figure3.pdf}", []),
        (r"\ledger{nope}", ["line 1: unknown ledger key 'nope'"]),
        (r"\ledger {nope}", ["line 1: unknown ledger key 'nope'"]),
        ("\\ledger% wrapped\n {nope} and 42", ["line 1: unknown ledger key 'nope'", "line 2: 42 is not in the ledger"]),
        ("\\ledger\n{months} and \\ref {fig:42}, \\citep[see]\n{year:1985}", []),
        (r"6.286\% \\% 42 and \ledger{nope}", []),
        (r"6.286\% and 42", ["line 1: 42 is not in the ledger"]),
        ("ok\nthe largest difference is 3.87", ["line 2: 3.87 is not in the ledger"]),
        (r"$4.22\times10^{-12}$ here, $4.2\times10^{-12}$ there", ["line 1: 4.2e-12 is not in the ledger"]),
        ("12 months", ["line 1: 12 is not in the ledger"]),
        ("11,676 months", ["line 1: 11,676 is not in the ledger"]),
        (r"differences reach $\approx3.87$", ["line 1: 3.87 is not in the ledger"]),
        ("the 2.5th percentile, p < .05", ["line 1: 2.5 is not in the ledger", "line 1: .05 is not in the ledger"]),
        ("$-6.286$ and -6.286", ["line 1: -6.286 is not in the ledger"] * 2),
        ("$-$6.286, \\textminus 6.286, \u22126.286", ["line 1: -6.286 is not in the ledger"] * 3),
        (r"$- 6.286$, $-\,6.286$", ["line 1: -6.286 is not in the ledger"] * 2),
        (
            r"6.286e+3, 6.286E3, \num{1e+7}",
            [f"line 1: {number} is not in the ledger" for number in ("6.286e+3", "6.286E3", "1e+7")],
        ),
        (r"$x\, - 6.286$, $x~-~6.286$", []),
        ("% ledger-allow: 1931 1990\n1931 - 1990", []),
        (r"\hyperref[tab:2]{a gap of 3.87}", ["line 1: 3.87 is not in the ledger"]),
        (r"$x_1\times10^{3}$", ["line 1: 10 is not in the ledger", "line 1: 3 is not in the ledger"]),
        (r"$\le1\times10^{-6}$", ["line 1: 1e-6 is not in the ledger"]),
        ("% ledger-allow: 10 3\n$6.286\\times10^{+3}$", ["line 2: 6.286e3 is not in the ledger"]),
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
        assert cells.size and np.all(cells == np.float32(medians[code]["median_abs_difference"])), code
    assert np.isnan(drawn[maps["division"] < 0]).all()
    assert np.nanmin(drawn) == pytest.approx(
        recorded["summary_across_divisions"]["pdsi"]["median_abs_difference"]["min"]
    )
    assert np.nanmax(drawn) == pytest.approx(
        recorded["summary_across_divisions"]["pdsi"]["median_abs_difference"]["max"]
    )


def test_conus_ledger_entries_hold_the_registered_counts_and_distribution(built: Path) -> None:
    entries = _entries(built)
    assert {key: entries[key]["text"] for key in entries if key.startswith("conus-")} == {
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


def test_conus_drought_month_stops_at_a_land_cell_without_a_value(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    maps = dict(ledger.array(MAPS, STUDY37))
    pdsi = maps["pdsi"].copy()
    pdsi[np.unravel_index(np.argmax(maps["division"] >= 0), pdsi.shape)] = np.nan
    maps["pdsi"] = pdsi
    ledger._parsed[pipeline.rel(MAPS)] = maps
    with pytest.raises(SystemExit, match="a land cell has no PDSI"):
        importlib.import_module("m2_fig_conus_drought_month").render(tmp_path, ledger)


def test_conus_drought_month_stops_when_the_runs_of_h1_disagree(tmp_path: Path) -> None:
    ledger = pipeline.Ledger()
    second = copy.deepcopy(ledger.json(pipeline.MANIFEST37_SECOND, STUDY37))
    second["outputs"]["pdsi"]["sha256_float64"] = "0" * 64
    ledger._parsed[pipeline.rel(pipeline.MANIFEST37_SECOND)] = second
    with pytest.raises(SystemExit, match="H1 no longer holds"):
        importlib.import_module("m2_fig_conus_drought_month").render(tmp_path, ledger)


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
