"""The Palmer manuscript keeps to its word budgets and quotes only ledger numbers (REFIMPL-42)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper" / "palmer"


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wordcount = _load(PAPER / "wordcount.py")


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("% budget: 5\n\\section{Two words}\\label{sec:not-counted}", 2),
        ("See \\hyperref[sec:x]{Section 2} now.", 4),
        ("See \\hyperref [sec:x]{the appendix} and \\ref{sec:y}.", 4),
        # A ledger number and an inline formula are one word each.
        ("The median is \\ledger{some-key}, and $x_1 \\ge 0.5$ holds. % not counted", 7),
        ("It is 50\\% \\emph{well-known}.", 4),
        # Floats, on several lines and starred.
        ("One\n\\begin{table}[t]\n\\caption{Not counted.}\n\\input{table.tex}\n\\end{table}\ntwo", 2),
        ("One\n\\begin{figure*}\n\\caption{Not counted.}\n\\end{figure*}\ntwo", 2),
        # Display mathematics.
        ("One\n\\begin{equation}\\label{eq:x}\nX_i = p X_{i-1} + Z_i / 3\n\\end{equation}\ntwo", 2),
        ("One\n\\begin{align*}\na &= b + c \\\\\nd &= e\n\\end{align*}\ntwo", 2),
        ("One \\[ a = b + c \\] two", 2),
        ("One $$a=b+c$$ two", 2),
        ("One\n\\begin{displaymath}\na=b+c\n\\end{displaymath}\ntwo", 2),
        ("One\n\\begin{flalign*}\na&=b+c\n\\end{flalign*}\ntwo", 2),
        ("One\n\\begin{alignat}{2}\na&=b&c&=d\n\\end{alignat}\ntwo", 2),
        # A line break with a length opens no display formula: One, 1ex, two, three.
        ("One \\\\[1ex] two \\[ a = b \\] three", 4),
        # After a line break, a percent sign starts a comment; an escaped one does not.
        ("One \\\\% hidden note", 1),
        # \( \) is an inline formula, one word; \$ is a dollar sign, not a formula.
        ("One \\(a=b+c\\) two", 3),
        ("One \\(a=b+c\n+d\\) two", 3),
        ("One $x + \\$5$ two", 3),
        ("Costs \\$5 and \\$10 today.", 5),
        # \verb text is read as typed, one word: its %, $ and \( are not markup.
        ("\\verb|\\(|\nOne two three\n\\verb|\\)|", 5),
        ("One \\verb|%| two", 3),
        ("One \\verb|$$| two \\verb*|$| three", 5),
        # A citation is three words per key; its notes are not counted.
        ("As \\citet{wells2004} show", 2 + 3),
        ("Known \\citep[e.g.,][]{palmer1965,alley1984}.", 1 + 6),
    ],
)
def test_count_takes_prose_and_leaves_markup(text: str, words: int) -> None:
    assert wordcount.count(text=text) == words


def test_a_section_over_budget_or_without_a_budget_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.tex").write_text("% budget: 2\none two three\n", encoding="utf-8")
    (tmp_path / "b.tex").write_text("no budget line\n", encoding="utf-8")
    rows, problems = wordcount.report(tmp_path)
    assert rows == [("a.tex", 3, 2)]
    assert problems == ["a.tex: 3 words, budget 2", "b.tex: no '% budget: N' line"]


def test_the_guide_leaves_out_the_availability_statement() -> None:
    rows = [("a.tex", 8, 10), ("availability.tex", 5, 5)]
    assert wordcount.over_guide(rows, limit=10) == []
    assert wordcount.over_guide(rows, limit=9) == ["budgets total 10, guide 9"]
    assert wordcount.over_guide(rows, limit=7) == ["body total 8, guide 7", "budgets total 10, guide 7"]


def test_a_directory_with_no_budgeted_sections_is_a_failure(tmp_path: Path) -> None:
    assert wordcount.report(tmp_path) == ([], [f"no sections with a '% budget: N' line in {tmp_path}"])


def test_main_exits_nonzero_on_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wordcount, "report", lambda: ([("a.tex", 3, 2)], ["a.tex: 3 words, budget 2"]))
    assert wordcount.main() == 1


def test_the_manuscript_is_within_its_budgets() -> None:
    rows, problems = wordcount.report()
    assert problems == []
    assert len(rows) == 13


def test_committed_manuscript_passes_word_count_gates() -> None:
    assert wordcount.main() == 0


def test_main_tex_inputs_every_section() -> None:
    inputs = set(re.findall(r"\\input\{sections/([^}]+)\}", (PAPER / "main.tex").read_text(encoding="utf-8")))
    assert inputs == {path.stem for path in (PAPER / "sections").glob("*.tex")}


def test_the_cover_sheet_has_the_title_of_the_paper() -> None:
    titles = [
        re.findall(r"^\\title\{(.+)\}$", (PAPER / name).read_text(encoding="utf-8"), re.MULTILINE)
        for name in ("main.tex", "cover.tex")
    ]
    assert len(titles[0]) == 1
    assert titles[0] == titles[1]


def test_the_build_script_runs_the_three_checks() -> None:
    build = (PAPER / "build.sh").read_text(encoding="utf-8")
    for check in ("figures/make.py --check", "figures/check_numbers.py main.tex sections/*.tex", "wordcount.py"):
        assert check in build


def test_the_build_refuses_a_symlinked_output_directory(tmp_path: Path) -> None:
    shutil.copy2(PAPER / "build.sh", tmp_path / "build.sh")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "main.pdf").write_text("keep me", encoding="utf-8")
    (tmp_path / "build").symlink_to(elsewhere, target_is_directory=True)
    completed = subprocess.run(["sh", "build.sh"], cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 1
    assert "symlink" in completed.stderr  # the guard ran before anything else
    assert (elsewhere / "main.pdf").read_text(encoding="utf-8") == "keep me"


def test_the_manuscript_quotes_only_ledger_numbers() -> None:
    check_numbers = _load(ROOT / "intercomparison" / "figures" / "check_numbers.py")
    assert check_numbers.main([str(PAPER / "main.tex"), *map(str, sorted((PAPER / "sections").glob("*.tex")))]) == 0


submission = _load(PAPER / "submission.py")


def test_abstract_limit_with_nested_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wordcount, "SECTIONS", tmp_path / "sections")
    monkeypatch.setattr(wordcount, "report", lambda: ([], []))
    for n, status in ((249, 0), (250, 1)):
        (tmp_path / "main.tex").write_text(
            r"\statement Short statement." + "\n" + r"\abstract{\ledger{divisions} " + "word " * n + "}"
        )
        assert wordcount.main() == status


def test_significance_statement_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wordcount, "SECTIONS", tmp_path / "sections")
    monkeypatch.setattr(wordcount, "report", lambda: ([], []))
    for n, status in ((120, 0), (121, 1)):
        (tmp_path / "main.tex").write_text("\\statement " + "word " * n + "\n\\abstract{Short abstract.}")
        assert wordcount.main() == status


@pytest.mark.parametrize(
    ("main", "problem"),
    [
        ("\\statement S.\n\\abstract{As \\citet{x} show.}", "one paragraph"),
        ("\\statement S.\n\\abstract{See \\url{x.org}.}", "one paragraph"),
        ("\\statement S.\n\\abstract{One.\n\nTwo.}", "one paragraph"),
        ("\\statement S.\n\\abstract{One.\\par Two.}", "one paragraph"),
        ("\\statement S.", "abstract empty"),
        ("\\abstract{Short abstract.}", "significance statement empty"),
    ],
)
def test_abstract_and_statement_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], main: str, problem: str
) -> None:
    monkeypatch.setattr(wordcount, "SECTIONS", tmp_path / "sections")
    monkeypatch.setattr(wordcount, "report", lambda: ([], []))
    (tmp_path / "main.tex").write_text(main)
    assert wordcount.main() == 1
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize(("words", "warning"), [(7500, ""), (7501, "warning: body total 7501, guide 7500\n")])
def test_a_body_over_the_guide_warns_and_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    words: int,
    warning: str,
) -> None:
    monkeypatch.setattr(wordcount, "SECTIONS", tmp_path / "sections")
    monkeypatch.setattr(wordcount, "report", lambda: ([("a.tex", words, 7500), ("availability.tex", 100, 250)], []))
    (tmp_path / "main.tex").write_text("\\statement S.\n\\abstract{Short abstract.}")
    assert wordcount.main() == 0
    assert capsys.readouterr().err == warning


def test_a_warning_does_not_hide_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problem = "a.tex: 7501 words, budget 7500"
    monkeypatch.setattr(wordcount, "SECTIONS", tmp_path / "sections")
    monkeypatch.setattr(wordcount, "report", lambda: ([("a.tex", 7501, 7500)], [problem]))
    (tmp_path / "main.tex").write_text("\\statement S.\n\\abstract{Short abstract.}")
    assert wordcount.main() == 1
    assert capsys.readouterr().err == f"warning: body total 7501, guide 7500\n{problem}\n"


def test_abstract_ignores_comment_only_lines() -> None:
    assert wordcount.abstract("\\abstract{First sentence.\n% editorial note\nSecond sentence.}") == (
        "First sentence.\nSecond sentence."
    )
    assert wordcount.abstract("\\abstract{a% note\n\nb}") == "a\n\nb"


def test_missing_ams_template_fails(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="ametsocV6.2.cls"):
        submission.stage(tmp_path, tmp_path / "flat")


@pytest.fixture
def draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    paper = tmp_path / "paper/palmer"
    shutil.copytree(PAPER, paper, ignore=shutil.ignore_patterns("build", "ametsoc*"))
    (paper / "build").mkdir()
    records = Path("docs/research/reference-papers")
    shutil.copytree(ROOT / records / "manuscript-2", tmp_path / records / "manuscript-2")
    shutil.copy2(ROOT / records / "references.bib", tmp_path / records)
    monkeypatch.setattr(submission, "AMS", dict.fromkeys(submission.AMS, hashlib.sha256(b"test input").hexdigest()))
    for name in submission.AMS:
        (paper / name).write_text("test input")
    for path in (paper / "main.tex", *paper.glob("sections/*.tex")):
        text = re.sub(r"\\textbf\{\[.*?\]\}", "", path.read_text()).replace("to be supplied", "confirmed")
        path.write_text(text)
    return paper


@pytest.mark.parametrize(
    "body",
    [
        "To be drafted.",
        r"\pending{missing}",
        "",
        r"\section{Heading}\label{sec:test}",
        r"\section*{Summary}",
        # TeX allows a space before an argument, and a heading may hold other commands.
        r"\section {Summary}",
        r"\section *{Summary}",
        r"\section{\emph{Summary} and conclusions}",
        r"\section{Summary}\label {sec:summary}",
        # An escaped brace prints a brace, it does not open or close a group.
        r"\section{The \{ token}",
        r"\section{The \} token}",
        r"\section{\emph{A \{ b} and c}",
        # A marker after finished prose, on one line and wrapped by an editor.
        r"Finished prose. \textbf{[Author review required: a statement.]}",
        "Finished prose. \\textbf{[Author\nreview required: a statement.]}",
        r"\section{Summary}\begin {figure}\caption{A caption.}\end {figure}",
        # TeX's non-breaking space is still a space.
        "Finished prose. The DOI is to~be~supplied.",
        # A starred float's caption is not section prose.
        r"\section{Summary}\begin{figure*}\caption{A caption.}\end{figure*}",
        r"\section{Summary}\begin{table*}\caption{A caption.}\end{table*}",
    ],
)
def test_unfinished_sections_block_submission(draft: Path, body: str) -> None:
    (draft / "sections/10-summary.tex").write_text("% budget: 250\n" + body)
    with pytest.raises(SystemExit, match="incomplete|empty"):
        submission.stage(draft, draft / "build")


@pytest.mark.parametrize(
    "body",
    [
        r"\section{Summary}\emph{A complete concluding paragraph.}",
        r"\section{The \{ token} Real prose.",
    ],
)
def test_formatted_prose_section_is_not_empty(draft: Path, body: str) -> None:
    (draft / "sections/10-summary.tex").write_text("% budget: 250\n" + body, encoding="utf-8")
    submission.stage(draft, draft / "build")


def test_a_percent_sign_typed_as_text_is_not_a_comment(draft: Path) -> None:
    kept = (
        r"See \url{https://example.org/a%20b}, \href{https://example.org/c%20d}{here} and \verb|%| in 97\% of months."
    )
    (draft / "sections/10-summary.tex").write_text(
        f"% budget: 250\n{kept} % private note\nMore\\\\% private note\ninter% note\ncomparison\n"
    )
    submission.stage(draft, draft / "build")
    assert (draft / "build/10-summary.tex").read_text() == f"{kept} %\nMore\\\\%\ninter%\ncomparison\n"


def test_a_commented_out_section_is_a_missing_section(draft: Path) -> None:
    main = draft / "main.tex"
    main.write_text(main.read_text().replace(r"\input{sections/10-summary}", r"% \input{sections/10-summary}"))
    with pytest.raises(SystemExit, match="incomplete section list"):
        submission.stage(draft, draft / "build")


def test_the_staged_files_are_searched_before_the_shell_tex_path(draft: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}
    compiled: list[str] = []

    def run(command: list[str], *, cwd: Path, env: dict[str, str], **_: object) -> None:
        seen.update(env)
        compiled.append((cwd / "main.tex").read_text(encoding="utf-8"))
        raise SystemExit("stop at the first TeX pass")

    for name in ("TEXINPUTS", "BSTINPUTS", "BIBINPUTS"):
        monkeypatch.setenv(name, "/elsewhere:")
    monkeypatch.setenv("TEXINPUTS_pdflatex", "/elsewhere")
    monkeypatch.setenv("BSTINPUTS.bibtex", "/elsewhere")
    monkeypatch.setattr(submission.subprocess, "run", run)
    with pytest.raises(SystemExit, match="first TeX pass"):
        submission.build(draft)
    assert [seen.get(name) for name in ("TEXINPUTS", "BSTINPUTS", "BIBINPUTS")] == [".:/elsewhere:"] * 3
    assert not {"TEXINPUTS_pdflatex", "BSTINPUTS.bibtex"} & seen.keys()
    # "." is the staged folder: TeX reads the file that goes into the archive, not the draft.
    assert len(compiled) == 1
    assert r"\input{10-summary}" in compiled[0]
    assert r"\input{sections/" not in compiled[0]


def test_a_manuscript_without_an_abstract_is_refused(draft: Path) -> None:
    main = draft / "main.tex"
    main.write_text(main.read_text().replace(r"\abstract{", r"\abstrakt{"))
    with pytest.raises(SystemExit, match="missing AMS class or abstract"):
        submission.stage(draft, draft / "build")


def test_unfinished_referenced_table_blocks_submission(draft: Path) -> None:
    table = draft.parents[1] / "docs/research/reference-papers/manuscript-2/tables/table1-implementations.tex"
    table.write_text(table.read_text(encoding="utf-8").replace("Run &", "TODO Run &"), encoding="utf-8")
    with pytest.raises(SystemExit, match="incomplete"):
        submission.stage(draft, draft / "build")


def test_submission_is_flat_and_has_no_fallback(draft: Path) -> None:
    dest = draft / "build"
    submission.stage(draft, dest)
    assert (len(list(dest.glob("*.pdf"))), len(list(dest.glob("table*.tex")))) == (7, 12)
    assert (dest / "references.bib").is_file()
    for path in dest.glob("*.tex"):
        text = path.read_text()
        assert "fallback" not in text
        assert all("/" not in match[2] for match in submission.FILE.finditer(text))


def test_displays_are_cited_in_order_and_numbers_checked() -> None:
    text = "\n".join(path.read_text() for path in sorted(PAPER.glob("sections/*.tex")))
    for kind, count in (("tab", 14), ("fig", 7)):
        labels = re.findall(r"\\label\{(" + kind + r":[^}]+)\}", text)
        assert len(labels) == count
        assert labels == list(dict.fromkeys(re.findall(r"\\ref\{(" + kind + r":[^}]+)\}", text)))
    checker = _load(ROOT / "intercomparison/figures/check_numbers.py")
    entries = json.loads(checker.LEDGER.read_text())["entries"]
    assert not checker.problems(text, entries)
    assert (
        "23789 is typed, not a ledger key"
        in checker.problems(text.replace(r"\ledger{machine-total}", "23789"), entries)[0]
    )


@pytest.mark.parametrize(
    ("options", "outputs"),
    [
        # The preprint is main.pdf behind a cover sheet, so it is out of date as soon as main.pdf is.
        ([], ["main.pdf", "preprint.pdf"]),
        (["--submission"], ["submission.pdf", "submission.zip"]),
    ],
)
def test_failure_before_compilation_removes_old_outputs(draft: Path, options: list[str], outputs: list[str]) -> None:
    for name in outputs:
        (draft / "build" / name).write_bytes(b"stale")
    result = subprocess.run(
        ["/bin/sh", "build.sh", *options],
        cwd=draft,
        env={**os.environ, "PATH": "/bin:/usr/bin"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert not list((draft / "build").iterdir())


def test_wrong_class_rejected(draft: Path) -> None:
    (draft / "ametsocV6.2.cls").write_text("article stand-in")
    with pytest.raises(SystemExit, match="unexpected AMS"):
        submission.stage(draft, draft / "build")
