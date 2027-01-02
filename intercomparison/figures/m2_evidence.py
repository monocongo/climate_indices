"""Manuscript prose quantities absent from the tables, from the recorded comparisons."""

import re
from pathlib import Path

from _pipeline import DIR37, MANIFEST37, ROOT, STUDY37, Ledger, count, month_words, rebuilt, rel, sig

FIDELITY = ROOT / "intercomparison/studies/refimpl-46-pdi-fidelity/results"
COMPARISON = DIR37 / "gridded-palmer-conus-compare.json"
MACHINE2 = DIR37 / "gridded-palmer-conus-manifest-machine2.json"


def _printed_notes(ledger: Ledger, record: str, path: Path) -> None:
    """Counts from the notes under the outcome table, whose sentences may wrap."""
    for keys, pattern in (
        (("phat-months-over-first-bound", "phat-months"), r"first-run bound is exceeded in (\d+) of the (\d+) months"),
        (("coefficient-cases-within-first-bound",), r"Without it (\d+) of the 92 values lie inside, not 91"),
        (
            ("iowa-months-outside", "iowa-runs", "iowa-long-run-length", "iowa-long-run-months"),
            r"the (\d+) months outside 0\.02 form (\d+) runs of consecutive months\. "
            r"Five runs of (\d+) months or longer hold (\d+) of them",
        ),
    ):
        match = re.search(pattern.replace(" ", r"\s+"), record)
        if not match:
            raise SystemExit(f"missing worked example result: {keys[0]}")
        for key, value in zip(keys, match.groups(), strict=True):
            ledger.derive(f"literature-{key}", int(value), value, [path], " ".join(match[0].split()))
    counts = [ledger.entries[f"literature-iowa-months{end}"]["value"] for end in ("", "-within", "-outside")]
    if counts[0] - counts[1] != counts[2]:
        raise SystemExit("the central Iowa months within and outside 0.02 do not add up")


def _printed(ledger: Ledger) -> None:
    path = ROOT / "tests/fixture/palmer_literature/README.md"
    record = ledger.text(path, "refimpl-28-literature")
    # Each pattern is one row of the outcome table, up to the threshold the manuscript quotes.
    for key, pattern in (
        (
            "water-balance-months",
            r"H1 water balance \| One month from the printed start state: reproduced within 0\.01 in in "
            r"(\d+) of (\d+) months",
        ),
        ("water-balance-drift", r"H1 water balance \| .*? drifts from the print by up to (\d+\.\d+)"),
        ("coefficient-cases", r"H2 coefficients \| (\d+) of (\d+) testable"),
        ("x-months", r"H5 X, pdi\.f lineage \| Within 0\.02 of the printed X in (\d+) of (\d+) months"),
        (
            "kansas-months",
            r"H7 full tables, main benchmark \| Within 0\.02 of the printed X in (\d+) of (\d+) western Kansas months",
        ),
        ("iowa-months", r"H7 full tables, secondary \| .*?, and in (\d+) of (\d+) with the two misprinted"),
        (
            "iowa-printed-months",
            r"H7 full tables, secondary \| Within 0\.02 of the printed X in (\d+) of (\d+) central",
        ),
        ("threshold-months", r"H7 establishment threshold \| .*? in (\d+) of (\d+) western Kansas months"),
        ("iowa-threshold-months", r"H7 establishment threshold \| .*? in (\d+) of (\d+) central Iowa months"),
        ("iowa-printed-threshold-months", r"H7 establishment threshold \| .*?\((\d+) of (\d+) as printed\)"),
        ("wells-months-differing", r"H6 X, Wells lineage \| Differs from the printed X in (\d+) further months"),
    ):
        match = re.search(rf"^\| {pattern}", record, re.MULTILINE)
        if not match:
            raise SystemExit(f"missing worked example result: {key}")
        for suffix, value in zip(("-within", "") if match.lastindex == 2 else ("",), match.groups(), strict=True):
            number = float(value) if "." in value else int(value)
            ledger.derive(f"literature-{key}{suffix}", number, value, [path], match[0].removeprefix("| "))

    _printed_notes(ledger, record, path)

    path = ROOT / "docs/algorithm_refs/palmer-provenance.md"
    rows = re.findall(r"^\| (\d+) \|", ledger.text(path, "refimpl-26-provenance"), re.MULTILINE)
    selected = [int(row) for row in rows if int(row) <= 22 or row == "25"]
    if selected != [*range(1, 23), 25]:
        raise SystemExit("incomplete standard Palmer trace")
    ledger.derive("provenance-standard-step-count", len(selected), str(len(selected)), [path], "Rows 1–22 and 25")


def _fortran(ledger: Ledger) -> None:
    path = FIDELITY / "fidelity.json"
    results = ledger.json(path, "refimpl-46-pdi-fidelity")
    indices = ("pdsi", "phdi", "pmdi")
    stages = results["library_main_vs_pdi_f_double_per_process"]
    stage = max(v["max_abs"] for k, v in stages.items() if k not in indices)
    before = max(results["by_revision"][k]["R0"]["max_abs"] for k in indices)
    ledger.derive("fidelity-stage-max-diff", stage, sig(stage, 3), [path], "Max per-process max_abs through Z")
    ledger.derive(
        "fidelity-before-flush-max-diff", before, sig(before, 3), [path], "Max R0 max_abs of PDSI, PHDI, PMDI"
    )

    metric = "pdi_f_builds.single_vs_double_per_process.pdsi"
    single = results["pdi_f_builds"]["single_vs_double_per_process"]["pdsi"]
    ledger.add("fidelity-single-max", single["max_abs"], f"{single['max_abs']:.2f}", path, f"{metric}.max_abs")
    months = single["months_over_reporting_precision"]
    ledger.add("fidelity-single-months", months, str(months), path, f"{metric}.months_over_reporting_precision")

    metric = "pdi_f_builds.worst_pdsi_division_single_vs_double"
    episode = results["pdi_f_builds"]["worst_pdsi_division_single_vs_double"]
    if not episode["consecutive"] or episode["months_over_reporting_precision"] != months:
        raise SystemExit("the single-precision months are not one run in one division")
    worst = "pdi_f_builds.single_vs_double_per_process.pdsi.worst_division"
    ledger.add("fidelity-single-division", single["worst_division"], single["worst_division"], path, worst)
    for end in ("first", "last"):
        month = f"{episode[f'{end}_year']}-{episode[f'{end}_month']:02d}"
        how = f"{metric}.{end}_year and {end}_month, in words"
        ledger.derive(f"fidelity-single-{end}", month, month_words(month), [path], how)
    state = episode["first_spell_state_difference"]
    if (state["year"], state["month"]) != (episode["first_year"], episode["first_month"]):
        raise SystemExit("the single-precision months do not start where the spell states part")
    if not state["double"]["end_probability_percent"] < 100 <= state["single"]["end_probability_percent"]:
        raise SystemExit("the drought no longer goes on in double precision and ends in single precision")
    for build in ("double", "single"):
        value, name = state[build]["end_probability_percent"], "first_spell_state_difference"
        where = f"{metric}.{name}.{build}.end_probability_percent"
        ledger.add(f"fidelity-single-probability-{build}", value, f"{value:.5f}", path, where)

    path = FIDELITY / "isolation.json"
    data = ledger.json(path, "refimpl-48-isolation")
    for key, metric in (
        ("one-process-pdsi-months", "one_process_vs_per_division.pdsi.months_over_tolerance"),
        ("one-process-pdsi-divisions", "one_process_vs_per_division.pdsi.divisions_over_tolerance"),
        ("reversed-pdsi-months", "forward_vs_reversed_division_order.pdsi.months_over_tolerance"),
        ("update-restart-months", "x2_rule_in_the_establishing_month.zero_vs_updated.months"),
        ("class-original", "expectations.as_published/pdsi_class_changes/upper_inclusive.expected"),
        ("class-rerun", "expectations.as_published/pdsi_class_changes/upper_inclusive.observed"),
    ):
        value = data
        for part in metric.split("."):
            value = value[part]
        ledger.add(f"isolation-{key}", value, f"{value:,}", path, metric)
    # The metric's own key holds a dot (within_0.05), so these are read directly. Run a is the one-process run.
    metric = "as_published/pdsi_within_0.05_of_nclimdiv_where_they_differ"
    near = data["as_published"]["pdsi_within_0.05_of_nclimdiv_where_they_differ"]
    ledger.derive("isolation-published-pdsi-months", near["months"], f"{near['months']:,}", [path], f"{metric}/months")
    for key, run in (("one-process", "a"), ("per-division", "b")):
        share = near[f"{run}_within_0.05"]
        how = f"{metric}/{run}_within_0.05 (stored as a fraction; text is 100 x value)"
        ledger.derive(f"isolation-published-near-{key}", share, f"{100 * share:.1f}", [path], how)


def _order(ledger: Ledger) -> None:
    """Two divisions through ``pdi.f`` in both orders, and how far back an unassigned element was written."""
    path = FIDELITY / "order-pair-v3.4.1.json"
    data = ledger.json(path, "refimpl-46-pdi-fidelity")
    rebuilt(data, path.name)
    pair = data["all_divisions"]["choice"]["pair"]
    if [run["order"] for run in data["runs"]] != [pair, pair[::-1]]:
        raise SystemExit("the order-pair record does not hold both orders of its pair")
    for position, run in enumerate(data["runs"]):
        first, second = run["order"]
        if any(run["divisions"][first][index]["months_over_1e-6"] for index in ("pdsi", "phdi", "pmdi")):
            raise SystemExit(f"clearing the array changes division {first}, which runs first")
        ledger.add(f"order-division-{position + 1}", first, first, path, f"runs.{position}.order.0")
        found, metric = run["divisions"][second]["pdsi"], f"runs.{position}.divisions.{second}.pdsi"
        months, largest = found["months_over_1e-6"], found["max_abs"]
        ledger.add(f"order-{first}-first-months", months, count(months), path, f"{metric}.months_over_1e-6")
        ledger.add(f"order-{first}-first-max", largest, f"{largest:.2f}", path, f"{metric}.max_abs")
    version = data["program"]["gfortran"].split()[-1]
    ledger.derive("order-gfortran", version, version, [path], "the version in program.gfortran")

    reads, metric = data["all_divisions"]["unassigned_reads"], "all_divisions.unassigned_reads"
    back = {int(divisions): months for divisions, months in reads["by_divisions_back"].items()}
    earlier = sum(months for divisions, months in back.items() if divisions > 1)
    if back[1] + earlier + reads["never_written"] != reads["reads"]:
        raise SystemExit("the unassigned reads do not add up")
    for key, name, value in (
        ("reads", "reads", reads["reads"]),
        ("reads-previous", "by_divisions_back.1", back[1]),
        ("reads-unwritten", "never_written", reads["never_written"]),
    ):
        ledger.add(f"order-{key}", value, count(value), path, f"{metric}.{name}")
    how = f"sum of {metric}.by_divisions_back from 2 on"
    ledger.derive("order-reads-earlier", earlier, count(earlier), [path], how)
    ledger.derive("order-reads-back", max(back), str(max(back)), [path], f"largest key of {metric}.by_divisions_back")


def _machines(ledger: Ledger) -> None:
    data = ledger.json(COMPARISON, STUDY37)
    manifests = []
    for run, path in (("a", MANIFEST37), ("b", MACHINE2)):
        manifests.append(ledger.json(path, STUDY37))
        if data["runs"][run]["manifest_sha256"] != ledger.sources[rel(path)]["sha256"]:
            raise SystemExit(f"gridded comparison cites a different manifest for run {run}")
    a, b = manifests
    tier = a["tier"]
    if (
        any(other != tier for other in (b["tier"], data["runs"]["a"]["tier"], data["runs"]["b"]["tier"]))
        or any(a["inputs"][key] != b["inputs"][key] for key in ("prcp", "tavg", "usgs_awc"))
        or a["calibration_years"] != b["calibration_years"]
        or not data["same_tier"]
        or not data["same_source_files"]
        or data["cells"] != tier["land_cells"]
    ):
        raise SystemExit("gridded comparison inputs, calibration or land coverage differ")
    total = 0
    maximum = 0.0
    for index in ("pdsi", "phdi", "pmdi", "zindex"):
        row = data["stored_outputs"][index]
        count = row["differing"]
        if (
            row["compared"] != data["cells"] * tier["months"]
            or count != row["one_ulp"] + row["more_than_one_ulp"]
            or row["nan_position_mismatches"]
            or row["infinity_mismatches"]
            or row["max_abs_difference"] != max((item["abs_difference"] for item in row["largest"]), default=0.0)
        ):
            raise SystemExit(f"inconsistent land comparison for {index}")
        ledger.add(f"machine-{index}", count, str(count), COMPARISON, f"stored_outputs.{index}.differing")
        total += count
        maximum = max(maximum, row["max_abs_difference"])
    ledger.derive("machine-total", total, str(total), [COMPARISON], "Sum differing for pdsi, phdi, pmdi, zindex")
    ledger.derive(
        "machine-max", maximum, sig(maximum, 3), [COMPARISON], "Max max_abs_difference for pdsi, phdi, pmdi, zindex"
    )


def render(out: Path, ledger: Ledger) -> None:  # NOSONAR (S1172) make.py calls render(out, ledger) on every module
    """Register quantities cited directly by the manuscript."""
    _printed(ledger)
    _fortran(ledger)
    _order(ledger)
    _machines(ledger)
