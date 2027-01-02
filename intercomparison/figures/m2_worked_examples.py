"""Manuscript 2, the worked examples of Sections 2 and 3: the overwrite, the calibration zeros and one saved record.

``table-provenance-record.tex`` shows one provenance record as release 3.4.1 wrote it, with the fields that the
library always writes above those that the user supplied. Sources: ``palmer-worked-examples.json`` (issue 2048,
post hoc) and the water capacities of the divisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _pipeline import DIR37, MIDRULE, RELEASE, ROOT, Ledger, count, tex, write_table

STUDY = "palmer-worked-examples"
RECORD = DIR37 / "palmer-worked-examples.json"
CAPACITIES = ROOT / "tests/fixture/palmer_awc.json"
REWRITTEN = 5  # the month of the short sequence that the old rule writes again
SHORT = 12  # characters of a digest in the table


def _overwrite(ledger: Ledger, months: list[dict[str, Any]]) -> None:
    """The rewritten month and its two neighbors, after checking that the old rule changes no other month."""
    changed = [row["month"] for row in months if row["pdsi_old_rule"] != row["pdsi_library"]]
    settled = [row["month"] for row in months if row["pdsi_before_final_write"] != row["pdsi_library"]]
    if changed != [REWRITTEN] or settled:
        raise SystemExit("the old end-of-record rule no longer rewrites the fifth month alone")
    for key, month, field in (
        ("before", REWRITTEN - 1, "pdsi_library"),
        ("settled", REWRITTEN, "pdsi_library"),
        ("rewritten", REWRITTEN, "pdsi_old_rule"),
        ("after", REWRITTEN + 1, "pdsi_library"),
    ):
        value, metric = months[month - 1][field], f"end_of_record_overwrite.months.{month - 1}.{field}"
        ledger.add(f"overwrite-{key}", value, rf"\ensuremath{{{value:.2f}}}", RECORD, metric)


def _provenance_rows(ledger: Ledger, record: dict[str, Any]) -> list[list[str]]:
    software, parameters, inputs = record["software"], record["parameters"], record["inputs"]
    series, capacity = inputs[:2], inputs[2]
    if (
        software["version"] != RELEASE.removeprefix("v")
        or [item["role"] for item in inputs] != ["precips", "pet", "awc"]
        or series[0]["coordinates"] != series[1]["coordinates"]
        or series[0]["identifiers"] != series[1]["identifiers"]
        or any(item["attributes"] != {"units": "inches"} for item in series)
        or float(parameters["awc"]) != capacity["value"]
        or any((item["checksum"]["algorithm"], item["checksum"]["object"]) != ("sha256", "file") for item in series)
        or not record["record_id"].startswith("sha256:")
        or record["backend"]["native_extension"] != "available"
        or "not recorded" not in record["backend"]["kernel_selection"]
    ):
        raise SystemExit("the saved provenance record no longer has the fields that the table shows")

    def cell(key: str, metric: str, value: Any, text: str) -> str:
        return ledger.add(f"saved-record-{key}", value, text, RECORD, f"provenance.{metric}")

    time = series[0]["coordinates"]["time"]
    size = cell("months", "inputs.0.coordinates.time.size", time["size"], count(time["size"]))
    first, last = (cell(key, f"inputs.0.coordinates.time.{key}", time[key], time[key][:7]) for key in ("first", "last"))
    start, end = (
        cell(key, f"parameters.calibration_year_{key}", year, str(year))
        for key in ("initial", "final")
        for year in (parameters[f"calibration_year_{key}"],)
    )
    water = cell("awc", "inputs.2.value", capacity["value"], f"{capacity['value']:.1f}")
    version = cell("version", "software.version", software["version"], software["version"])
    native = record["backend"]["native_version"]
    native = cell("native-version", "backend.native_version", native, tex(native))
    commit = software["git_commit"]
    commit = cell("commit", "software.git_commit", commit, rf"\texttt{{{commit[:SHORT]}}}")
    schema = cell("schema", "schema_version", record["schema_version"], tex(record["schema_version"]))
    created = cell("created", "created", record["created"], rf"\texttt{{{tex(record['created'])}}}")
    digest = record["record_id"].removeprefix("sha256:")
    digest = cell("id", "record_id", record["record_id"], rf"SHA-256 \texttt{{{digest[:SHORT]}}}")
    label = series[0]["identifiers"]
    dataset = rf"\texttt{{{tex(label['dataset_id'])}}}, version "
    dataset += cell("dataset-version", "inputs.0.identifiers.version", label["version"], tex(label["version"]))
    checksums = [
        cell(
            f"{item['role']}-checksum",
            f"inputs.{i}.checksum.value",
            item["checksum"]["value"],
            rf"\texttt{{{item['checksum']['value'][:SHORT]}}}",
        )
        for i, item in enumerate(series)
    ]
    operation = record["operation"]
    return [
        [r"\multicolumn{2}{l}{\emph{Always written by the library}}"],
        ["Operation", rf"{operation['index']}, \texttt{{{tex(operation['implementation'])}}}"],
        ["Software", rf"\texttt{{{tex(software['distribution'])}}} {version}, commit {commit}"],
        ["Backend", f"Rust extension {native} available; kernel not recorded"],
        ["Parameters", f"AWC {water}; calibration {start}--{end}"],
        ["Precipitation and PE", f"{size} months, {first} to {last}; units: inches"],
        ["Schema, time, record", f"{schema}; {created}; {digest}"],
        [MIDRULE],
        [r"\multicolumn{2}{l}{\emph{Supplied by the user}}"],
        ["Dataset", dataset],
        ["File of each series", " and ".join(rf"\texttt{{{tex(item['source']['name'])}}}" for item in series)],
        ["Checksum of each file", f"SHA-256 {checksums[0]} and {checksums[1]}"],
    ]


def render(out: Path, ledger: Ledger) -> None:
    doc = ledger.json(RECORD, STUDY)
    if doc["release"] != RELEASE.removeprefix("v"):
        raise SystemExit("the worked examples are of another release")
    _overwrite(ledger, doc["end_of_record_overwrite"]["months"])

    found = doc["calibration"]
    if found["zero_supply"] or found["zero_mean_departure"]:
        raise SystemExit("a calendar month of the calibration period has a zero that K' divides by")
    months = found["calendar_months"]
    ledger.add("calibration-calendar-months", months, count(months), RECORD, "calibration.calendar_months")

    capacities = ledger.json(CAPACITIES, STUDY)
    if len(capacities) != found["divisions"]:
        raise SystemExit("the water capacities are not of the same divisions")
    smallest = min(capacities.values())
    ledger.derive("smallest-awc", smallest, f"{smallest:.1f}", [CAPACITIES], "the smallest capacity, in inches")

    rows = _provenance_rows(ledger, doc["provenance"])
    write_table(out, "table-provenance-record.tex", "ll", [], rows)
