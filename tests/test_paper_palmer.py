"""The Palmer manuscript keeps to its word budgets and quotes only ledger numbers (REFIMPL-42)."""

from __future__ import annotations

import importlib.util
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


def test_a_section_over_budget_and_budgets_over_the_limit_are_reported(tmp_path: Path) -> None:
    (tmp_path / "a.tex").write_text("% budget: 2\none two three\n", encoding="utf-8")
    (tmp_path / "b.tex").write_text("no budget line\n", encoding="utf-8")
    rows, problems = wordcount.report(tmp_path, limit=1)
    assert rows == [("a.tex", 3, 2)]
    assert problems == ["a.tex: 3 words, budget 2", "b.tex: no '% budget: N' line", "budgets total 2, limit 1"]


def test_a_directory_with_no_budgeted_sections_is_a_failure(tmp_path: Path) -> None:
    assert wordcount.report(tmp_path) == ([], [f"no sections with a '% budget: N' line in {tmp_path}"])


def test_main_exits_nonzero_on_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wordcount, "report", lambda: ([("a.tex", 3, 2)], ["a.tex: 3 words, budget 2"]))
    assert wordcount.main() == 1


def test_the_manuscript_is_within_its_budgets() -> None:
    rows, problems = wordcount.report()
    assert problems == []
    assert len(rows) == 13
    # README.md: "The budgets sum to 7,050 words".
    assert sum(budget for _, _, budget in rows) == 7050


def test_main_tex_inputs_every_section() -> None:
    inputs = set(re.findall(r"\\input\{sections/([^}]+)\}", (PAPER / "main.tex").read_text(encoding="utf-8")))
    assert inputs == {path.stem for path in (PAPER / "sections").glob("*.tex")}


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
