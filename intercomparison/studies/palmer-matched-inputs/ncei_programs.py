"""Run NCEI's own Palmer programs on the matched inputs of ``matched.py`` (issue 1644).

``pdi_v2.f90`` is the later program that NCEI's server listed with the 2024 constants. It is built and run without a
change. Its control files are not public, so they are rebuilt here from the statements that read them. NCEI has not
said that this is the program behind nClimDiv, and nothing here claims it.

``pdi.f`` is the public program, with its three period settings edited as its own comments say and the 2024
constants in place of the 1998 ones. It runs as published and as the instrumented double-precision build that takes
our evapotranspiration (``containers/palmer-ncei-pdi/instrument.py``), each in one process for all of the divisions
and in one process per division.

No NCEI source, input or output is stored in the repository. ``--inputs`` names the directory that has the files.

usage:
    ncei_programs.py --inputs DIR [--results DIR] [--allow-dirty]
        needs gfortran; builds and runs in a temporary directory of work/, and writes RESULTS/ncei-programs.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import shutil
import subprocess  # nosec B404 # runs gfortran and the programs it builds, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched  # noqa: E402
from matched import INDEXES, PAPER_MONTHS, PUBLISHED, START, contract, study  # noqa: E402

sys.path.insert(0, str(matched.ROOT / "docs/research/reference-papers/containers/palmer-ncei-pdi"))
import instrument  # noqa: E402

RECORD = matched.HERE / "results/ncei-programs.json"
PROGRAMS = {
    "pdi_v2.f90": ("dl-v2/pdi_v2.f90", "57c4842bd2255b0ef23bdba6c5257b306d8fb536de57388516e4576654c2bef2"),
    "pdi.f": ("dl-pdif/pdi.f", "e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e"),
}
FLAGS = ("-std=legacy", "-O0", "-w")
DOUBLE = ("-fdefault-real-8", "-fdefault-double-8")
# the postal codes of nClimDiv's state numbers 1-48, with which pdi_v2.f90 marks its input rows
STATES = (
    "AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT "
    "NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split()
# the output files of pdi_v2.f90 in the order it reads their names; its last step reads most of them back by name
V2_OUTPUTS = (
    "calibr.coef.div", "pmdi.index.div", "pdsi.index.div", "z.index.div", "phdi.index.div", "cp.index.div",
    "tdat.div", "pdat.div", "spdat.div", "pedat.div", "pldat.div", "prdat.div", "rdat.div", "tldat.div",
    "etdat.div", "rodat.div", "sssdat.div", "ssudat.div", "effdat.div", "probdat.div", "x1dat.div", "x2dat.div",
    "x3dat.div", "phat.div",
)  # fmt: skip
V2_FILES = {name: f"{name}.index.div" for name in INDEXES}
PDI_UNITS = {"pmdi": 21, "pdsi": 22, "z": 23, "phdi": 24}


# --- inputs of the programs -------------------------------------------------


def control_files(*, last_year: int, last_month: int) -> dict[str, str]:
    """The control files that ``pdi_v2.f90`` reads, by path: the period, 23 output switches, the output names."""
    years = (study.CAL_FIRST, study.CAL_LAST, START, START, last_year)
    parameters = [*(str(year) for year in years), "-99.99", "10", *["1"] * 23]
    return {
        "meta/control.status": f"{last_year} {last_month:02d}\n",
        "input/pdinew.parameter": "\n".join(parameters) + "\n",
        "meta/pdinew.outputfiles": "".join(f"../metadata/{name}\n" for name in V2_OUTPUTS),
    }


def _years(values: np.ndarray, missing: float) -> np.ndarray:
    """``(division, month)`` as ``(division, year, 12)``, with the months after the record set to ``missing``."""
    n_divisions, n_months = values.shape
    padded = np.full((n_divisions, -(-n_months // 12) * 12), missing)
    padded[:, :n_months] = np.where(np.isnan(values), missing, values)
    return padded.reshape(n_divisions, -1, 12)


def element_rows(values: np.ndarray, *, divisions: Sequence[str], element: int, missing: float) -> str:
    """One element in the layout of ``pdi_v2.f90``: twelve months and an annual value, which it does not use."""
    return "".join(
        f"{STATES[int(d[:2]) - 1]}{int(d[:2]):03d}{d[2:]}{element:02d}{START + i}"
        + "".join(f"{v:7.2f}" for v in (*year, missing))
        + "\n"
        for d, years in zip(divisions, _years(values, missing), strict=True)
        for i, year in enumerate(years)
    )


def fortran_rows(values: np.ndarray, *, divisions: Sequence[str], missing: float, supplied: bool) -> list[str]:
    """One series in the layout of ``pdi.f``, one string per division; ``supplied`` is the instrumented layout."""
    layout = "20.12f" if supplied else "7.2f"
    return [
        "".join(
            f"{int(d):4d} {START + i:4d}" + "".join(format(v, layout) for v in year) + "\n"
            for i, year in enumerate(years)
        )
        for d, years in zip(divisions, _years(values, missing), strict=True)
    ]


def set_period(source: str, *, last_year: int, last_month: int) -> str:
    """``pdi.f`` with its last year and month edited, which its comments ask the user to do."""
    for old, new in (
        ("nendyr=2000,", f"nendyr={last_year},"),
        ("nendmo= 9,", f"nendmo={last_month:2d},"),
        ("iouteyr=2000)", f"iouteyr={last_year})"),
    ):
        if (count := source.count(old)) != 1:
            raise SystemExit(f"pdi.f: {old!r} matches {count} times, expected 1")
        source = source.replace(old, new)
    return source


# --- running ----------------------------------------------------------------


def build(source: Path, executable: Path, flags: Sequence[str]) -> Path:
    command = ["gfortran", *flags, "-o", str(executable), str(source)]
    subprocess.run(command, check=True, cwd=executable.parent)  # nosec B603 B607 # gfortran from PATH, as run.sh uses it
    return executable


def run_v2(
    executable: Path, directory: Path, files: dict[str, str], elements: dict[str, str], constants: list[str]
) -> None:
    """One run of ``pdi_v2.f90`` in ``directory``. The order of ``constants`` is the order of the divisions."""
    shutil.rmtree(directory, ignore_errors=True)
    for name, text in {**files, **elements, "meta/pdinew.soilconst": "".join(constants)}.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    # relative names: the program holds each path in 100 characters. It calls grep through the shell.
    env = {"PATH": os.environ["PATH"], "SRC": ".", "metadir": "meta", "datadir": "data", "pdireg": "div"}
    subprocess.run([str(executable)], check=True, cwd=directory, env=env, capture_output=True)  # nosec B603


def read_v2(path: Path, divisions: Sequence[str], months: int) -> np.ndarray:
    rows: dict[str, list[float]] = {d: [] for d in divisions}
    for line in path.read_text().splitlines():
        rows[line[1:5]].extend(float(line[10 + 7 * m : 17 + 7 * m]) for m in range(12))
    return np.array([rows[d] for d in divisions])[:, :months]


def run_pdi_f(
    executable: Path,
    soil: Path,
    temperature: Sequence[str],
    precips: Sequence[str],
    divisions: Sequence[str],
    months: int,
) -> matched.Series:
    """One process on these divisions, in a scratch directory: the four index files ``pdi.f`` writes."""
    with tempfile.TemporaryDirectory() as scratch:
        run = Path(scratch)
        (run / "fort.10").write_text("".join(temperature))
        (run / "fort.11").write_text("".join(precips))
        (run / "fort.14").write_bytes(soil.read_bytes())
        subprocess.run([str(executable)], check=True, cwd=run, capture_output=True)  # nosec B603
        out = {}
        for name, unit in PDI_UNITS.items():
            lines = (run / f"fort.{unit}").read_text().splitlines()
            width = (len(lines[0]) - 9) // 12  # 7 columns as published, 20 in the instrumented build
            rows: dict[str, list[float]] = {d: [] for d in divisions}
            for line in lines:
                rows[line[:4]].extend(float(line[9 + width * m : 9 + width * (m + 1)]) for m in range(12))
            out[name] = np.array([rows[d] for d in divisions])[:, :months]
        return out


def per_division(
    executable: Path, soil: Path, temperature: list[str], precips: list[str], divisions: Sequence[str], months: int
) -> matched.Series:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        jobs = [
            pool.submit(run_pdi_f, executable, soil, [t], [p], [d], months)
            for t, p, d in zip(temperature, precips, divisions, strict=True)
        ]
        parts = [job.result() for job in jobs]
    return {name: np.concatenate([part[name] for part in parts]) for name in INDEXES}


# --- measures ---------------------------------------------------------------


def compare_processes(
    *, one_process: np.ndarray, per_division: np.ndarray, product: np.ndarray
) -> dict[str, float | int]:
    """Where the two ways to run ``pdi.f`` give another PDSI, which one the product has."""
    gap = np.abs(one_process - per_division)
    apart = gap > 0.005
    one, each = (np.abs(run - product)[apart] <= PUBLISHED for run in (one_process, per_division))
    return {
        "months": int(apart.sum()),
        "max_abs": matched._number(gap.max()),
        "one_process_matches": int(one.sum()),
        "per_division_matches": int(each.sum()),
        "one_process_share": matched._number(one.mean()),
        "per_division_share": matched._number(each.mean()),
    }


def within(run: matched.Series, product: matched.Series, limit: float) -> dict[str, dict[str, float | int]]:
    """How many months of each index differ by more than ``limit``, and the largest difference."""
    out = {}
    for name in INDEXES:
        gap = np.abs(run[name] - product[name])
        out[name] = {
            "months": int(gap.size),
            "over": int((gap > limit).sum()),
            "max_abs": matched._number(gap.max()),
        }
    return out


def after_extension(
    *, cut: matched.Series, library_cut: matched.Series, extended: matched.Series, limit: float
) -> dict[str, dict[str, float | int]]:
    """Where a program and the library differ on a cut record, which of the two the longer record confirms."""
    out = {}
    for name in ("pdsi", "phdi"):
        gap = np.abs(cut[name] - library_cut[name])
        apart = gap > limit
        later = extended[name][:, : gap.shape[1]]
        out[name] = {
            "months": int(apart.sum()),
            "divisions": int(apart.any(axis=1).sum()),
            "max_abs": matched._number(gap.max()),
            "returned_to_the_library": int((np.abs(later - library_cut[name])[apart] <= limit).sum()),
            "kept": int((np.abs(later - cut[name])[apart] <= limit).sum()),
        }
    return out


# --- the run ----------------------------------------------------------------


def programs_document(archive: Path, *, work: Path) -> dict[str, Any]:
    sources = matched.check_archive(archive, PROGRAMS)
    soil = matched.check_archive(archive)["soil_2024"]
    temperature, precips, product, soils = matched.load_archive(archive)
    divisions, months = study.all_divisions(), temperature.shape[1]
    pet = matched.potential_evapotranspiration(temperature, soils[2024])
    period = {"last_year": START + (months - 1) // 12, "last_month": (months - 1) % 12 + 1}
    work.mkdir(parents=True, exist_ok=True)

    # pdi_v2.f90, unchanged, with the divisions in file order and in the opposite order
    v2 = build(sources["pdi_v2.f90"], work / "pdi_v2", FLAGS)
    constants = soil.read_text().splitlines(keepends=True)
    to_2022 = {"last_year": START + PAPER_MONTHS // 12 - 1, "last_month": 12}
    runs = {"v2": (period, constants), "v2-reversed": (period, constants[::-1]), "v2-to-2022": (to_2022, constants)}
    with concurrent.futures.ThreadPoolExecutor() as pool:
        jobs = []
        for name, (end, order) in runs.items():
            length = (end["last_year"] - START) * 12 + end["last_month"]
            elements = {
                "data/tmpc02dv.": element_rows(temperature[:, :length], divisions=divisions, element=2, missing=-99.90),
                "data/pcpn01dv.": element_rows(precips[:, :length], divisions=divisions, element=1, missing=-9.99),
            }
            jobs.append(pool.submit(run_v2, v2, work / name, control_files(**end), elements, order))
        for job in jobs:
            job.result()
    outputs = {name: read_v2(work / "v2/meta" / file, divisions, months) for name, file in V2_FILES.items()}
    cut = {name: read_v2(work / "v2-to-2022/meta" / file, divisions, PAPER_MONTHS) for name, file in V2_FILES.items()}
    same_order = all(
        sorted((work / "v2/meta" / file).read_text().splitlines())
        == sorted((work / "v2-reversed/meta" / file).read_text().splitlines())
        for file in V2_OUTPUTS
    )
    v2_pe = read_v2(work / "v2/meta/pedat.div", divisions, months)
    awc = soils[2024][:, 0] + 1.0
    library = matched.run_library(precips, pet, awc)
    library_cut = matched.run_library(precips[:, :PAPER_MONTHS], pet[:, :PAPER_MONTHS], awc)

    # pdi.f, with the 2024 constants
    edited = set_period(sources["pdi.f"].read_text(), **period)
    builds = {
        "published": (edited, FLAGS, False),
        "supplied-dp": (instrument.instrument(edited), (*FLAGS, *DOUBLE), True),
    }
    pdi_f: dict[str, Any] = {}
    for name, (source, flags, supplied) in builds.items():
        (work / f"pdi_f-{name}.f").write_text(source)
        executable = build(work / f"pdi_f-{name}.f", work / f"pdi_f-{name}", flags)
        series = pet if supplied else temperature
        rows_t = fortran_rows(series, divisions=divisions, missing=-99.90, supplied=supplied)
        rows_p = fortran_rows(precips, divisions=divisions, missing=-9.99, supplied=supplied)
        together = run_pdi_f(executable, soil, rows_t, rows_p, divisions, months)
        apart = per_division(executable, soil, rows_t, rows_p, divisions, months)
        pdi_f[name] = {
            "flags": list(flags),
            "one_process": matched.by_period(together, product),
            "per_division": matched.by_period(apart, product),
            "pdsi_1895-2022_where_the_processes_differ": compare_processes(
                one_process=together["pdsi"][:, :PAPER_MONTHS],
                per_division=apart["pdsi"][:, :PAPER_MONTHS],
                product=product["pdsi"][:, :PAPER_MONTHS],
            ),
        }
    version = subprocess.run(["gfortran", "--version"], check=True, capture_output=True, text=True)  # nosec B603 B607
    return {
        "schema_version": 1,
        "programs": {name: {"path": relative, "sha256": digest} for name, (relative, digest) in PROGRAMS.items()},
        "inputs": {name: {"path": relative, "sha256": digest} for name, (relative, digest) in matched.INPUTS.items()},
        "gfortran": version.stdout.splitlines()[0],
        "pdi_v2": {
            "flags": list(FLAGS),
            # 0.0101: one unit of the last published decimal, with an allowance for its binary representation
            "against_product_over_0.01": within(outputs, product, 0.0101),
            "against_library_over_0.01": within(outputs, library, 0.0101),
            "pe_against_ours": {
                "over_0.0051": int((np.abs(v2_pe - pet) > PUBLISHED).sum()),
                "max_abs": matched._number(np.abs(v2_pe - pet).max()),
            },
            "outputs_unchanged_in_reversed_division_order": same_order,
            "record_cut_in_2022_then_extended": after_extension(
                cut=cut, library_cut=library_cut, extended=outputs, limit=0.0101
            ),
        },
        "pdi_f": pdi_f,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run NCEI's Palmer programs on the matched inputs.")
    parser.add_argument("--inputs", type=contract.path_arg, required=True, help="directory that has NCEI's files")
    parser.add_argument("--results", type=contract.path_arg, default=RECORD.parent)
    parser.add_argument("--allow-dirty", action="store_true")
    arguments = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    scratch = matched.HERE / "work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:  # two runs at once must not share files
        matched.write_record(
            arguments.results / RECORD.name,
            lambda: programs_document(arguments.inputs, work=Path(work)),
            allow_dirty=arguments.allow_dirty,
        )


if __name__ == "__main__":
    main()
