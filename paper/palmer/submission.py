"""Build a flat Editorial Manager source ZIP and its matching pdfLaTeX PDF."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess  # nosec B404 # runs fixed pdflatex and bibtex commands, no shell
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
MAIN = "main.tex"
SUBMISSION_ZIP = "submission.zip"
# Official files in AMS_LaTeX_Package_6.2.zip.
AMS = {
    "ametsocV6.2.cls": "3f319c60e2c6e43a7f64edc5e42679a80ae15151339e351f4c91022c9f6cbed6",
    "ametsocV6.bst": "727f65b3c880b8a6eb755e76ebf116aeb1fd4e15f2f79c098f3d3d959babe2a4",
}
FILE = re.compile(r"(\\(?:input|includegraphics|bibliography)(?:\[[^\]]*\])?\{)([^}]+)\}")
INCOMPLETE = re.compile(
    r"\\pending\b|to\s+be\s+(?:drafted|written|supplied)"
    r"|\[(?:author\s+review|proposed\s+declarations|archive\s+identifiers)|\b(?:TODO|TBD)\b",
    re.I,
)
COMMENT_LINE = re.compile(r"(?m)^[ \t]*%.*(?:\n|$)")
# \url, \href and \verb print a % as typed, so it starts no comment there; \\. steps over \% and \\.
URL_ARGUMENT = r"\\(?:url|href)\s*\{[^{}]*\}"
VERB_SPAN = r"\\verb\*?(?P<delimiter>[^a-zA-Z*\s]).*?(?P=delimiter)"
INLINE_COMMENT = re.compile(rf"({URL_ARGUMENT}|{VERB_SPAN}|\\.)|%.*")
TABLE_FIGURE = re.compile(r"\\begin\s*\{(table|figure)\*?\}.*?\\end\s*\{\1\*?\}", re.S)
HEADING = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph)(?:\s*\*)?(?:\s*\[[^\]]*\])?\s*\{[^{}]*\}"
)
NON_PROSE = re.compile(
    r"\\(?:label|input|includegraphics|bibliography|begin|end|cite[a-zA-Z]*|ref|eqref|url|href|ledger)"
    r"\*?(?:\s*\[[^\]]*\])*\s*\{[^{}]*\}"
)
COMMAND = re.compile(r"\\[a-zA-Z]+\*?")
GROUP = re.compile(r"\{([^{}]*)\}")
CONTROL_SYMBOL = re.compile(r"\\[^a-zA-Z]")  # \{ and \} print a brace, they do not group


def _strip_comments(text: str) -> str:
    # A comment's % also swallows the line end, so it stays when the comment text goes.
    return INLINE_COMMENT.sub(repl=lambda match: match[1] or "%", string=COMMENT_LINE.sub(repl="", string=text))


def _check_complete(text: str, name: str) -> None:
    # ~ is TeX's non-breaking space.
    if INCOMPLETE.search(text.replace("~", " ")) or "fallback" in text or r"\documentclass[12pt]{article}" in text:
        raise SystemExit(f"incomplete or fallback manuscript in {name}")


def _check_section(text: str, name: str) -> None:
    text = CONTROL_SYMBOL.sub(repl=" ", string=text)
    prose = NON_PROSE.sub(repl="", string=TABLE_FIGURE.sub(repl="", string=text))
    # Unwrap the innermost braces until every heading, however nested, is removed whole.
    while (bare := GROUP.sub(repl=r" \1", string=HEADING.sub(repl="", string=prose))) != prose:
        prose = bare
    if not re.search("[a-zA-Z]", COMMAND.sub(repl="", string=prose)):
        raise SystemExit(f"empty section {name}")


def _stage_ams(paper: Path, dest: Path) -> None:
    for name, digest in AMS.items():
        path = paper / name
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"missing official AMS file {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"unexpected AMS file {name}")
        shutil.copyfile(path, dest / name)


def _stage_input(match: re.Match[str], paper: Path, dest: Path, sections: list[Path]) -> str:
    command, name = match.groups()
    source = paper / name
    if not source.suffix:
        source = source.with_suffix(".bib" if command.startswith(r"\bibliography") else ".tex")
    target = dest / source.name
    if target.exists() or not source.stat().st_size:
        raise SystemExit(f"duplicate or empty input {source}")
    if source.suffix not in {".tex", ".bib"}:
        shutil.copyfile(source, target)
    elif source in sections:
        text = source.read_text(encoding="utf-8")
        clean = _strip_comments(text)
        _check_complete(clean, target.name)
        _check_section(clean, target.name)
        clean = FILE.sub(lambda nested: _stage_input(nested, paper, dest, sections), clean)
        target.write_text(clean, encoding="utf-8")
    else:
        text = source.read_text(encoding="utf-8")
        _check_complete(_strip_comments(text), target.name)
        shutil.copyfile(source, target)
    return command + Path(name).name + "}"


def stage(paper: Path, dest: Path) -> None:
    """Select the AMS class unconditionally and copy only referenced source files."""
    _stage_ams(paper, dest)
    main = (paper / MAIN).read_text(encoding="utf-8")
    main = main.replace(r"\input{format}", r"\documentclass{ametsocV6.2}\newcommand{\refstyle}{ametsocV6}")
    sections = sorted((paper / "sections").glob("*.tex"))
    clean = _strip_comments(main)  # a commented-out \input is a missing section
    if len(sections) != 13 or sorted(re.findall(r"\\input\{sections/([^}]+)\}", clean)) != [p.stem for p in sections]:
        raise SystemExit("incomplete section list")
    _check_complete(clean, MAIN)
    clean = FILE.sub(lambda match: _stage_input(match, paper, dest, sections), clean)
    (dest / MAIN).write_text(clean, encoding="utf-8")
    if r"\documentclass{ametsocV6.2}" not in clean or r"\abstract{" not in clean:
        raise SystemExit("missing AMS class or abstract")


def build(paper: Path = PAPER) -> None:
    """Publish the PDF only after the last pass resolves references."""
    output = paper / "build"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        stage(paper, work)
        sources = sorted(work.iterdir())
        # Search the staged files first, so a shell TEXINPUTS cannot replace the hash-checked class or style.
        search = ("TEXINPUTS", "BSTINPUTS", "BIBINPUTS")
        per_program = tuple(f"{name}{mark}" for name in search for mark in "._")  # TEXINPUTS_pdflatex wins otherwise
        env = {key: value for key, value in os.environ.items() if not key.startswith(per_program)}
        env |= {name: f".{os.pathsep}{os.environ.get(name, '')}" for name in search}
        latex = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", MAIN]
        for command in (latex, ["bibtex", "main"], latex, latex, latex):
            subprocess.run(command, cwd=work, env=env, check=True)  # nosec B603 # fixed argv, no shell
        log = (work / "main.log").read_text(encoding="utf-8", errors="replace")
        bib = (work / "main.blg").read_text(encoding="utf-8", errors="replace")
        if (
            re.search(
                r"undefined (?:citations|references)|(?:Citation|Reference) [^\n]+ undefined|multiply defined|rerun to get|fallback\.tex",
                log,
                re.I,
            )
            or "I didn't find" in bib
        ):
            raise SystemExit("unresolved citations, references or fallback class")
        with zipfile.ZipFile(work / SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, path.name)
        (work / SUBMISSION_ZIP).replace(output / SUBMISSION_ZIP)
        (work / "main.pdf").replace(output / "submission.pdf")


if __name__ == "__main__":
    build()
