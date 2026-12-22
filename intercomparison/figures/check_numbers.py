"""Fail when manuscript text quotes a number the numbers ledger does not hold (REFIMPL-40, issue 1642).

    uv run python intercomparison/figures/check_numbers.py draft.tex [--ledger numbers.json]

A number in a ``.tex`` file passes when it is written as ``\\ledger{key}`` with a key the ledger
holds, when it equals a value the ledger prints, or when the file lists it on a
``% ledger-allow:`` line (years, registered thresholds, counts of figures). Comments, citations,
cross-references, labels, file inputs, package and environment names are not scanned, and
``\\input`` and ``\\include`` are not followed. Pass each hand-written ``.tex`` file containing
prose. Use ``make.py --check`` for generated tables and ``numbers.tex``, not this prose checker.
A ``\\pending{key}`` fails once the ledger holds that key.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

LEDGER = Path(__file__).resolve().parents[2] / "docs/research/reference-papers/manuscript-2/numbers.json"
# LaTeX scientific notation, as _pipeline.sig writes it, becomes one token (4.22e-12), so the
# exponent of a ledger value does not make its digits a known number. The mantissa starts a word,
# so a run of digits is scanned once and $x_1\times10^{3}$ still shows its 10 and 3. An explicit
# plus in the exponent is dropped, as sig writes none.
SCIENTIFIC = re.compile(r"\b(\d+(?:\.\d+)?)\s*\\times\s*10\^\{\+?(-?\d+)\}")
# A command name is first split from a digit glued to it, so $\le1\times10^{-6}$ folds too.
GLUED = re.compile(r"(\\[A-Za-z]+)(?=\d)")
# Other spellings of a minus sign become "-"; a control word is dropped before scanning, so
# $\approx3.87$ and \pm0.05 show their numbers.
MINUS = re.compile(r"\$-\$|\\textminus(?![a-zA-Z])\s*|\u2212")
CONTROL = re.compile(r"\\[A-Za-z]+")
# TeX spacing becomes a space, so it neither supplies an operand nor hides one.
SPACING = re.compile(r"\\[,;:!> ]|~")
# A minus sign keeps its number across spaces ($- 6$), except after an operand, where it is
# binary (x - 1). \B: not after a word character.
UNARY = re.compile(r"\B(?<![.)\]}\s-])(\s*-)\s+(?=\.?\d)")
# A number starts at a digit, or .digit, that joins no word or number.
START = re.compile(r"\b(?<!\.)\d|\B(?<!\.)\.\d")
DECIMAL = re.compile(r"(?:\d+(?:,\d{3})*)?\.\d+(?:[eE][+-]?\d+)?")  # also .05; a suffix (2.5th) does not hide it
INTEGER = re.compile(r"\d+(?:,\d{3})*(?:[eE][+-]?\d+)?(?!\w)")  # one glued to letters (H1a, 4d266838) is a name
SIGN = re.compile(r"(?<![\w.-])-")  # a minus sign, unless it joins a word or a range (1931--1990)
ALLOW = re.compile(r"^\s*%\s*ledger-allow:(.*)$")
COMMENT = re.compile(r"(\\.)|%.*")  # an escape pair is kept whole, so only an unescaped % starts a comment
KEYED = re.compile(r"\\ledger\s*\{([^{}]*)\}")
PENDING = re.compile(r"\\pending\s*\{([^{}]*)\}")
SKIPPED = re.compile(
    r"\\hyperref\s*\[[^\]]*\]"  # the label only: the link text is prose
    r"|\\(?:[a-zA-Z]*cite[a-zA-Z]*|[a-zA-Z]*ref|label|input|include|includegraphics|usepackage|documentclass"
    r"|begin|end|url)(?![a-zA-Z])\*?\s*(?:\[[^\]]*\]\s*)*(?:\{[^}]*\})?"
)


def _tokens(text: str) -> str:
    text = CONTROL.sub(" ", MINUS.sub("-", SCIENTIFIC.sub(r"\1e\2", GLUED.sub(r"\1 ", text))))
    return UNARY.sub(r"\1", SPACING.sub(" ", text))


def _numbers(text: str) -> list[str]:
    """The numbers in ``text``, left to right, each with its minus sign."""
    numbers: list[str] = []
    end = 0
    for start in START.finditer(text):
        pos = start.start()
        if pos < end:  # inside the last number (the 000 of 1,000)
            continue
        if number := DECIMAL.match(text, pos) or INTEGER.match(text, pos):
            end = number.end()
            numbers.append(("-" if pos and SIGN.match(text, pos - 1) else "") + number.group())
    return numbers


def _mask(match: re.Match[str]) -> str:
    """Hide a command without changing the line numbers of the remaining prose."""
    return " " + "\n" * match.group().count("\n")


def _uncomment(match: re.Match[str]) -> str:
    """Drop a comment, and part a row break (two backslashes) from the word after it, which is no command."""
    kept = match.group(1) or ""
    return kept + " " if kept == r"\\" else kept


def problems(text: str, entries: dict[str, Any]) -> list[str]:
    """One message per unknown ledger key or unlisted number in ``text``."""
    printed = {number for entry in entries.values() for number in _numbers(_tokens(entry["text"]))}
    lines = text.splitlines()
    allowed = {number for line in lines if (match := ALLOW.match(line)) for number in match.group(1).split()}
    text = "\n".join(COMMENT.sub(_uncomment, line) for line in lines)
    found: list[tuple[int, str]] = []
    lineno, start = 1, 0
    for match in KEYED.finditer(text):
        if (key := match.group(1)) not in entries:
            lineno += text.count("\n", start, match.start())
            start = match.start()
            found.append((lineno, f"unknown ledger key {key!r}"))
    found += [
        (text.count("\n", 0, match.start()) + 1, f"ledger key {key!r} exists: write \\ledger{{{key}}}")
        for match in PENDING.finditer(text)
        if (key := match.group(1)) in entries
    ]
    prose = SKIPPED.sub(_mask, KEYED.sub(_mask, text))
    for lineno, line in enumerate(prose.splitlines(), 1):
        found += [
            (lineno, f"{number} is not in the ledger")
            for number in _numbers(_tokens(line))
            if number not in printed and number not in allowed
        ]
    return [f"line {line}: {message}" for line, message in sorted(found, key=lambda item: item[0])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args(argv)
    try:
        entries = json.loads(args.ledger.read_text(encoding="utf-8"))["entries"]
        if not isinstance(entries, dict) or not all(isinstance(entry["text"], str) for entry in entries.values()):
            raise ValueError("expected an entries object with text for each key")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{args.ledger}: invalid ledger: {exc}", file=sys.stderr)
        return 1
    status = 0
    for path in args.files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            status = 1
            continue
        for problem in problems(text, entries):
            print(f"{path}: {problem}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
