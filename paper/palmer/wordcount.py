"""Word count of each section of the Palmer manuscript against its budget (REFIMPL-42, issue 1644).

    uv run python paper/palmer/wordcount.py     # prints the table; exit 1 on a problem, 0 on a warning

Each ``sections/*.tex`` file gives its budget on a ``% budget: N`` line, and a section over it is a
problem. ``LIMIT`` is a guide for body text, acknowledgments and appendixes until the journal's rule
is confirmed: budgets or a body over it give a warning. The abstract,
availability statement, captions, tables, figures and references are outside it. The availability
statement has a budget of its own that the sum leaves out. Display equations are not counted, and a
citation counts as three words for each key.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

OUTSIDE_LIMIT = "availability.tex"
SECTIONS = Path(__file__).resolve().parent / "sections"
LIMIT = 7500  # JHM Article, from a search summary of the AMS page: confirm before submission (portfolio.md)
ABSTRACT_LIMIT = 250
STATEMENT_LIMIT = 120

BUDGET = re.compile(r"^%\s*budget:\s*(\d+)\s*$", re.MULTILINE)
COMMENT = re.compile(r"(?<!\\)%.*")
COMMENT_LINE = re.compile(r"(?m)^[ \t]*%.*(?:\n|$)")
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


def report(sections: Path = SECTIONS) -> tuple[list[tuple[str, int, int]], list[str]]:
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
    if not rows:  # a missing or budget-less section set must fail, not pass the gate
        problems.append(f"no sections with a '% budget: N' line in {sections}")
    return rows, problems


def over_guide(rows: list[tuple[str, int, int]], limit: int = LIMIT) -> list[str]:
    """Warn about a body or budgets over the guide, without the availability statement.

    Args:
        rows: One ``(file, words, budget)`` row per section, as ``report`` returns them.
        limit: The number of words that the body and the budgets may reach without a warning.

    Returns:
        One message for each total over ``limit``, the body first; empty when both fit.
    """
    inside = [row for row in rows if row[0] != OUTSIDE_LIMIT]
    totals = {"body": sum(words for _, words, _ in inside), "budgets": sum(budget for *_, budget in inside)}
    return [f"{name} total {total}, guide {limit}" for name, total in totals.items() if total > limit]


def abstract(text: str) -> str:
    """Extract the single abstract argument, including nested ledger macros."""
    text = COMMENT.sub("", COMMENT_LINE.sub("", text))
    start = re.search(r"\\abstract\s*\{", text)
    if start:
        level = 1
        for brace in re.finditer(r"(?<!\\)[{}]", text[start.end() :]):
            level += 1 if brace[0] == "{" else -1
            if level == 0:
                return text[start.end() : start.end() + brace.start()].strip()
    return ""


def statement(text: str) -> str:
    """Extract the significance statement from main.tex."""
    text = COMMENT.sub("", COMMENT_LINE.sub("", text))
    match = re.search(pattern=r"\\statement\b", string=text)
    if match is None:
        return ""
    end = r"\\(?:(?:input|section|abstract|maketitle)\b|begin\{)"
    return re.split(pattern=end, string=text[match.end() :], maxsplit=1)[0].strip()


def main() -> int:
    rows, problems = report()
    for name, words, budget in rows:
        print(f"{words:6d} / {budget:<6d} {name}")
    inside = [row for row in rows if row[0] != OUTSIDE_LIMIT]
    body = sum(words for _, words, _ in inside)
    print(f"{body:6d} / {sum(row[2] for row in inside):<6d} total without {OUTSIDE_LIMIT} (guide {LIMIT})")
    main_text = (SECTIONS.parent / "main.tex").read_text(encoding="utf-8")
    summary = abstract(main_text)
    length = count(summary)
    significance = count(statement(main_text))
    print(
        f"JHM estimates  body {body}/{LIMIT}  abstract {length}/{ABSTRACT_LIMIT}  significance {significance}/{STATEMENT_LIMIT}"
    )
    if not 0 < length <= ABSTRACT_LIMIT:
        problems.append("abstract empty or over limit")
    if not 0 < significance <= STATEMENT_LIMIT:
        problems.append("significance statement empty or over limit")
    if re.search(r"\\(?:\w*cite\w*|footnote|url|href|hyperref)|\\par\b|https?://|\n\s*\n", summary):
        problems.append("abstract must be one paragraph without citations, links or footnotes")
    for warning in over_guide(rows):
        print(f"warning: {warning}", file=sys.stderr)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
