"""The Palmer manuscript keeps to its word budgets and quotes only ledger numbers (REFIMPL-42)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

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


def test_count_takes_prose_and_leaves_markup() -> None:
    text = (
        "% budget: 5\n"
        "\\section{Two words}\\label{sec:not-counted}\n"
        "The median is \\ledger{some-key} \\citep{palmer1965}, and $x_1 \\ge 0.5$ holds. % not counted\n"
        "\\begin{table}\\caption{Not counted.}\\input{table.tex}\\end{table}\n"
        "It is 50\\% \\emph{well-known}.\n"
    )
    # Two words | The median is <ledger> and <math> holds | It is 50 well-known
    assert wordcount.count(text) == 2 + 7 + 4


def test_a_section_over_budget_and_budgets_over_the_limit_are_reported(tmp_path: Path) -> None:
    (tmp_path / "a.tex").write_text("% budget: 2\none two three\n", encoding="utf-8")
    (tmp_path / "b.tex").write_text("no budget line\n", encoding="utf-8")
    rows, problems = wordcount.report(tmp_path, limit=1)
    assert rows == [("a.tex", 3, 2)]
    assert problems == ["a.tex: 3 words, budget 2", "b.tex: no '% budget: N' line", "budgets total 2, limit 1"]


def test_the_manuscript_is_within_its_budgets() -> None:
    assert wordcount.report()[1] == []


def test_the_manuscript_quotes_only_ledger_numbers() -> None:
    check_numbers = _load(ROOT / "intercomparison" / "figures" / "check_numbers.py")
    assert check_numbers.main([str(PAPER / "main.tex"), *map(str, sorted((PAPER / "sections").glob("*.tex")))]) == 0
