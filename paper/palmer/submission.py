"""Build a flat Editorial Manager source ZIP and its matching pdfLaTeX PDF."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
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


def stage(paper: Path, dest: Path) -> None:
    """Select the AMS class unconditionally and copy only referenced source files."""
    for name, digest in AMS.items():
        path = paper / name
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"missing official AMS file {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"unexpected AMS file {name}")
        shutil.copyfile(path, dest / name)

    main = (paper / "main.tex").read_text(encoding="utf-8")
    main = main.replace(r"\input{format}", r"\documentclass{ametsocV6.2}\newcommand{\refstyle}{ametsocV6}")
    sections = sorted((paper / "sections").glob("*.tex"))
    if len(sections) != 13 or sorted(re.findall(r"\\input\{sections/([^}]+)\}", main)) != [p.stem for p in sections]:
        raise SystemExit("incomplete section list")

    def flatten(match: re.Match[str]) -> str:
        command, name = match.groups()
        source = paper / name
        if not source.suffix:
            source = source.with_suffix(".bib" if command.startswith(r"\bibliography") else ".tex")
        target = dest / source.name
        if target.exists() or not source.stat().st_size:
            raise SystemExit(f"duplicate or empty input {source}")
        if source in sections:
            write(source.read_text(encoding="utf-8"), target)
        else:
            shutil.copyfile(source, target)
        return command + Path(name).name + "}"

    def write(text: str, target: Path) -> None:
        text = re.sub(r"(?<!\\)%.*", "", text)
        if INCOMPLETE.search(text) or "fallback" in text or r"\documentclass[12pt]{article}" in text:
            raise SystemExit(f"incomplete or fallback manuscript in {target.name}")
        if target.name != "main.tex":
            prose = re.sub(r"\\begin\{(?:table|figure)\}.*?\\end\{(?:table|figure)\}", "", text, flags=re.S)
            prose = re.sub(r"\\(?:\w+)(?:\{[^}]*\})?", "", prose)
            if not re.search("[a-zA-Z]", prose):
                raise SystemExit(f"empty section {target.name}")
        target.write_text(FILE.sub(flatten, text), encoding="utf-8")

    write(main, dest / "main.tex")
    if r"\documentclass{ametsocV6.2}" not in main or r"\abstract{" not in main:
        raise SystemExit("missing AMS class or abstract")


def build(paper: Path = PAPER) -> None:
    """Publish the PDF only after the last pass resolves references."""
    output = paper / "build"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        stage(paper, work)
        sources = sorted(work.iterdir())
        latex = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
        for command in (latex, ["bibtex", "main"], latex, latex, latex):
            subprocess.run(command, cwd=work, check=True)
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
        with zipfile.ZipFile(work / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, path.name)
        (work / "submission.zip").replace(output / "submission.zip")
        (work / "main.pdf").replace(output / "submission.pdf")


if __name__ == "__main__":
    build()
