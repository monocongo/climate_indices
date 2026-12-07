"""REFIMPL-31 (issue 1633): the verdicts of the pre-registered hypotheses, read from one comparison.

Applies the criteria of ``docs/research/reference-papers/palmer-comparison-prereg.md`` (the hypotheses
table and the H3 text, Amendment 3) to the files ``study.py compare`` wrote. It computes no new measure.

usage: verdicts.py RESULTS_DIR
    RESULTS_DIR holds metrics.json (or metrics.json.gz), attribution.json and inputs.json;
    verdicts.json is written beside them. Exit status is 0 whatever the verdicts are.
"""

from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402

TAG, TAG_COMMIT = "prereg/1633-1", "7d09408abcdddbeb4ee7d423979d3ddaa3bf7a6d"
ORACLE_D = 5e-5  # the tolerance the library is held to against the Wells oracle arrays
H3_SHARE, H3_SHARE_TOL = 6.316, 0.05  # percent of months, REFIMPL-29
H3_MAX, H3_MAX_TOL = 8.135, 0.001

PDI_DP = (study.LIBRARY_PDSI, "pdi_f-supplied-dp")
JONKING = (study.LIBRARY_PDSI, "jonking93")
BACKENDS = (("library-native/pdsi", study.LIBRARY_PDSI), ("library-native/scpdsi", study.LIBRARY_SCPDSI))
KTRIPA = (study.LIBRARY_SCPDSI, "ktripa")
WELLS = (study.LIBRARY_SCPDSI, "wells-oracle")

# hypothesis -> (pair, stage, criterion); "class" = same class in all divisions, "oracle" = d <= ORACLE_D in all
HYPOTHESES: dict[str, list[tuple[tuple[str, str], str, str]]] = {
    "H1a": [(PDI_DP, "z", "class")],
    "H1b": [(pair, "z", "class") for pair in BACKENDS],
    "H1c": [(KTRIPA, "z", "class")],
    "H1d": [(WELLS, "z_final", "oracle")],
    "H2a": [(PDI_DP, stage, "class") for stage in study.INDEXES],
    "H2b": [(JONKING, stage, "class") for stage in ("pdsi", "pmdi")],
    "H2c": [(pair, stage, "class") for pair in BACKENDS for stage in study.INDEXES],
    "H2d": [(WELLS, stage, "oracle") for stage in study.INDEXES],
    "H4a": [(KTRIPA, stage, "class") for stage in ("kprime", "z")],
    "H4b": [(WELLS, "dur", "oracle")],
}
EXPECTATIONS = {1: ("H1a", "H1b", "H1c", "H1d"), 2: ("H2a", "H2b", "H2c", "H2d"), 3: ("H3",), 4: ("H4a", "H4b")}
H3_KEY = "H3 recursion cross-check"


def _row(
    by_unit: dict[str, Any], mismatch: dict[str, Any], pair: tuple[str, str], stage: str, criterion: str
) -> dict[str, Any]:
    """One pair and stage: the share of the registered divisions that satisfy the criterion."""
    divisions = study.all_divisions()
    passing = 0
    for division in divisions:
        measured = by_unit.get(division)
        if measured is None or mismatch.get(division, {}).get("value") != 0:
            continue
        d = measured["d"]  # null (not a number) when the pair has no overlap, which fails both criteria
        passing += (d is not None and d <= ORACLE_D) if criterion == "oracle" else measured["class"] in study.CLOSE
    worst = [m["d"] for m in by_unit.values() if m["d"] is not None]
    return {
        "pair": " vs ".join(pair),
        "stage": stage,
        "criterion": criterion,
        "divisions": len(divisions),
        "divisions_recorded": len(by_unit),
        "divisions_passing": passing,
        "max_d": max(worst) if worst else None,
        "max_mask_mismatch": max((m["value"] for m in mismatch.values() if m["value"] is not None), default=None),
        "passed": passing == len(divisions) and len(by_unit) == len(divisions),
    }


def _index(records: list[dict[str, Any]]) -> dict[tuple[int, str, str], dict[str, Any]]:
    """(row, pair, stage) -> unit -> values, for the per-division rows 5 and 9."""
    index: dict[tuple[int, str, str], dict[str, Any]] = collections.defaultdict(dict)
    for record in records:
        if record["row"] in (5, 9) and record["unit"] is not None:
            options = record["options"]
            by_unit = index[record["row"], options["pair"], options["stage"]]
            if record["unit"] in by_unit:  # which of two records is the measure? study.compare writes one
                raise SystemExit(
                    f"two row {record['row']} records for {options['pair']} {options['stage']} {record['unit']}"
                )
            by_unit[record["unit"]] = record["values"]
    return index


def h3(crosscheck: dict[str, float]) -> dict[str, Any]:
    share = 100 * crosscheck["share"]
    return {
        **crosscheck,
        "share_percent": share,
        "passed": crosscheck["months"] > 0
        and abs(share - H3_SHARE) <= H3_SHARE_TOL
        and abs(crosscheck["max_abs"] - H3_MAX) <= H3_MAX_TOL,
    }


def attributions(attribution: dict[str, Any]) -> dict[str, Any]:
    """Per pair: the divisions whose final index differs above reporting precision, by first differing stage."""
    summary = {}
    for pair, entry in attribution.items():
        if pair == H3_KEY:
            continue
        final = [unit for unit in entry["units"].values() if unit["final_above_reporting_precision"]]
        stages = collections.Counter(u["first_differing_stage"] for u in final if u["first_differing_stage"])
        summary[pair] = {
            "compared_stages": entry["compared_stages"],
            "divisions_with_final_difference": len(final),
            "unattributed": sum(u["first_differing_stage"] is None for u in final),
            "by_first_differing_stage": dict(stages),
        }
    return summary


def load_metrics(results: Path) -> dict[str, Any]:
    """metrics.json (or .gz) of the registered comparison; refuses any other, or one beside a different manifest."""
    path = results / "metrics.json"
    document = json.loads(
        path.read_text() if path.exists() else gzip.decompress((results / "metrics.json.gz").read_bytes())
    )
    if document.get("preregistration") != {"tag": TAG, "commit": TAG_COMMIT}:
        raise SystemExit(f"not a comparison against {TAG} at {TAG_COMMIT}: {document.get('preregistration')}")
    if document["harness"]["git_dirty"]:
        raise SystemExit("the comparison ran from a modified working tree")
    if study.contract.sha256_file(results / study.INPUT_MANIFEST) != document["manifest_sha256"]:
        raise SystemExit(f"{study.INPUT_MANIFEST} is not the manifest this metrics.json records")
    return document


def verdicts(results: Path) -> dict[str, Any]:
    document = load_metrics(results)
    index = _index(document["records"])
    hypotheses: dict[str, Any] = {}
    for name, rows in HYPOTHESES.items():
        measured = [_row(index[5, " vs ".join(p), s], index[9, " vs ".join(p), s], p, s, c) for p, s, c in rows]
        hypotheses[name] = {"passed": all(row["passed"] for row in measured), "rows": measured}
    attribution = json.loads((results / "attribution.json").read_text())
    if H3_KEY not in attribution:
        raise SystemExit(f"attribution.json has no {H3_KEY!r}, the measure of H3")
    hypotheses["H3"] = h3(attribution[H3_KEY])
    expectations = {
        str(number): {"hypotheses": list(names), "passed": all(hypotheses[n]["passed"] for n in names)}
        for number, names in EXPECTATIONS.items()
    }
    return {
        "preregistration": document["preregistration"],
        "harness_commit": document["harness"]["git_commit"],
        "expectations": expectations,
        "hypotheses": hypotheses,
        "attribution": attributions(attribution),
    }


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise SystemExit(__doc__)
    results = study.contract.path_arg(argv[0])
    document = study.metrics.jsonable(verdicts(results))
    study.contract.write_json(results / "verdicts.json", document)
    for number, entry in document["expectations"].items():
        print(f"expectation {number}: {'pass' if entry['passed'] else 'FAIL'} ({', '.join(entry['hypotheses'])})")


if __name__ == "__main__":
    main(sys.argv[1:])
