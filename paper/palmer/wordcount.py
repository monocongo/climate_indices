"""Word count of each section of the Palmer manuscript against its budget (REFIMPL-42, issue 1644).

    uv run python paper/palmer/wordcount.py     # prints the table; exit 1 if anything is over

Each ``sections/*.tex`` file gives its budget on a ``% budget: N`` line. The budgets must fit
``LIMIT``, the journal's length limit for body text, acknowledgments and appendixes. The abstract,
captions, tables, figures and references are outside it and are not counted. Display equations are
not counted either, and a citation counts as three words for each key.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SECTIONS = Path(__file__).resolve().parent / "sections"
LIMIT = 7500  # JHM Article, from a search summary of the AMS page: confirm before submission (portfolio.md)

BUDGET = re.compile(r"^%\s*budget:\s*(\d+)\s*$", re.MULTILINE)
COMMENT = re.compile(r"(?<!\\)%.*")
# Floats and display mathematics.
UNCOUNTED = re.compile(
    r"\\begin\{(figure|table|equation|displaymath|align|flalign|alignat|gather|multline)\*?\}.*?\\end\{\1\*?\}"
    r"|\\\[.*?\\\]|(?<!\\)\$\$.*?\$\$",
    re.DOTALL,
)
CITATION = re.compile(r"\\([a-zA-Z]+)\*?(?:\[[^\]]*\])*\{([^}]*)\}")
# Commands whose argument is not prose. A ledger number, an inline formula and \verb text each count as one word.
SILENT = re.compile(
    r"\\hyperref\s*\[[^\]]*\]"  # Only the label is silent. The link text is prose.
    r"|\\(?:begin|end|label|[a-zA-Z]*ref|input|url)\*?(?:\[[^\]]*\])*\{[^}]*\}"
)
# \verb prints its argument as typed, so its %, $ and \( are not markup: one word, read before them.
VERB = re.compile(r"\\verb\*?([^a-zA-Z*\s]).*?\1")
ONE_WORD = re.compile(r"\\ledger\{[^}]*\}|(?<!\\)\$(?:\\.|[^$\\])*\$|\\\(.*?\\\)", re.DOTALL)
COMMAND = re.compile(r"\\[a-zA-Z]+\*?")
WORD = re.compile(r"[^\W_][\w'\u2019.,-]*")


def _cite(match: re.Match[str]) -> str:
    """Three words per key for a citation; any other command keeps its text."""
    return " x x x" * (match[2].count(",") + 1) if "cite" in match[1] else match[0]


def count(text: str) -> int:
    """Words of prose in LaTeX ``text``.

    ponytail: regular expressions, not a TeX parser, so a macro that expands to prose is missed,
    and three words per citation key is a guess (``\\citet{wells2004}`` prints four, ``\\citep{palmer1965}`` two).
    Use texcount if the journal's own count ever disagrees by more than a few words.
    """
    text = text.replace("\\\\", " ")  # TeX reads \\ as a line break: \\% starts a comment, \\[1ex] and \\$ open nothing
    text = VERB.sub(repl=" x ", string=text)
    text = UNCOUNTED.sub(" ", "\n".join(COMMENT.sub("", line) for line in text.splitlines()))
    text = CITATION.sub(_cite, text)
    return len(WORD.findall(COMMAND.sub(" ", ONE_WORD.sub(" x ", SILENT.sub(" ", text)))))


def report(sections: Path = SECTIONS, limit: int = LIMIT) -> tuple[list[tuple[str, int, int]], list[str]]:
    """One ``(file, words, budget)`` row per section, and one message per problem."""
    rows, problems = [], []
    for path in sorted(sections.glob("*.tex")):
        text = path.read_text(encoding="utf-8")
        budget = BUDGET.search(text)
        if budget is None:
            problems.append(f"{path.name}: no '% budget: N' line")
            continue
        rows.append((path.name, count(text), int(budget.group(1))))
        if rows[-1][1] > rows[-1][2]:
            problems.append(f"{path.name}: {rows[-1][1]} words, budget {rows[-1][2]}")
    if not rows:  # a missing or budget-less section set must fail, not pass both gates
        problems.append(f"no sections with a '% budget: N' line in {sections}")
    if (total := sum(row[2] for row in rows)) > limit:
        problems.append(f"budgets total {total}, limit {limit}")
    return rows, problems


def main() -> int:
    rows, problems = report()
    for name, words, budget in rows:
        print(f"{words:6d} / {budget:<6d} {name}")
    print(f"{sum(row[1] for row in rows):6d} / {sum(row[2] for row in rows):<6d} total (limit {LIMIT})")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
