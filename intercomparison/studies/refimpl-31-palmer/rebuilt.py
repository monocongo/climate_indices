"""Accept or refuse arrays of the v3.4.1 rerun that were rebuilt instead of kept (issue 2050).

The stored record of that rerun (R39, ``metrics-v3.4.1.json.gz``) has the SHA-256 that issue 2050 names. Another
processor or math library changes the last bits of some statistics, so a rebuild elsewhere cannot give that digest. The
maintainer approved these limits on 2027-01-01, after the stored study and before any of the four checks ran, so they
are post hoc. For the pairs of the standard indices:

* every category value (rows 6 to 8 of the protocol, and their summaries and intervals) is identical;
* every month count of the double-precision ``pdi.f`` runs (``exploratory-pdi-per-process-v3.4.1.json``) is identical;
* every other number is within 0.005, half of the last decimal that NCEI publishes.

A difference class is a label for a number on one side of a limit, so a last-bit change can move it. Labels that moved
are listed, not refused. A rebuild that gives the stored digest passes as well, with nothing listed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study  # noqa: E402

TAG_COMMIT = "e27bcd9a876d152bc6275bd92c6f976d0b40edc4"  # v3.4.1
STORED = HERE / "results/metrics-v3.4.1.json.gz"
STORED_SHA256 = "8935a9176b4d20757a82af09e3e22cd99b7bf584ca46405040c951ffccce06cf"  # R39, uncompressed
COUNTS = "exploratory-pdi-per-process"
LIMIT = 0.005
SELF_CALIBRATING = ("scpdsi", "ktripa", "wells-oracle")  # the paper reports the standard indices only
CATEGORY_ROWS = (6, 7, 8)
SINGLE = "registered_single_precision_vs_double_precision"
RUNS = ("library-python", "pdi_f-published", "pdi_f-supplied-dp", "jonking93")  # the runs that the four checks read


def leaves(node: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    if isinstance(node, dict):
        for key in sorted(node):
            yield from leaves(node[key], (*path, key))
    elif isinstance(node, list):
        for i, child in enumerate(node):
            yield from leaves(child, (*path, str(i)))
    else:
        yield path, node


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare_records(stored: list[dict[str, Any]], rebuilt: list[dict[str, Any]]) -> dict[str, Any]:
    """How far the records of the standard indices are from the stored ones; stops when one is outside the limits."""
    if len(stored) != len(rebuilt):
        raise SystemExit(f"{len(rebuilt)} records, the stored file has {len(stored)}")
    categories = others = changed = 0
    largest: dict[str, Any] = {"difference": 0.0}
    labels = []
    for a, b in zip(stored, rebuilt, strict=True):
        where = {"pair": a["options"]["pair"], "stage": a["options"]["stage"], "unit": a["unit"], "row": a["row"]}
        if (a["options"], a["unit"], a["row"]) != (b["options"], b["unit"], b["row"]):
            raise SystemExit(f"{where}: the rebuilt file has another record here")
        if any(name in where["pair"] for name in SELF_CALIBRATING):
            continue
        category = a["row"] in CATEGORY_ROWS or a["options"].get("of_row") in CATEGORY_ROWS
        for (path, x), (other, y) in zip(leaves(a["values"]), leaves(b["values"]), strict=True):
            if path != other:
                raise SystemExit(f"{where}: {path} against {other}")
            categories, others = categories + category, others + (not category)
            if x == y:
                continue
            if path == ("class",):
                labels.append({**where, "stored": x, "rebuilt": y, "d": [a["values"]["d"], b["values"]["d"]]})
                continue
            if category or not (_number(x) and _number(y)) or not math.isclose(x, y, rel_tol=0, abs_tol=LIMIT):
                raise SystemExit(f"{where}: {'/'.join(path)} is {y}, stored {x}: outside the approved limits")
            changed += 1
            if abs(x - y) > largest["difference"]:
                largest = {**where, "value": "/".join(path), "difference": abs(x - y)}
    return {
        "category_values_identical": categories,
        "other_values": others,
        "other_values_that_differ": changed,
        "largest_difference": largest,
        "difference_classes_that_moved": labels,
    }


def compare_counts(stored: dict[str, Any], rebuilt: dict[str, Any]) -> dict[str, int]:
    """The month counts of the double-precision runs; stops when one is not the stored one."""
    checked = 0
    for index in study.INDEXES:
        names = sorted(stored[index].keys() - {SINGLE})
        if names != sorted(rebuilt[index].keys() - {SINGLE}):
            raise SystemExit(f"{index}: the rebuilt counts are of other comparisons")
        for name in names:
            for (path, x), (other, y) in zip(
                leaves(stored[index][name], (index, name)), leaves(rebuilt[index][name], (index, name)), strict=True
            ):
                same = math.isclose(x, y, rel_tol=0, abs_tol=LIMIT) if isinstance(x, float) else x == y
                if path != other or not same:
                    raise SystemExit(f"{'/'.join(path)} is {y}, stored {x}: outside the approved limits")
                checked += 1
    return {"double_precision_values_checked": checked}


def accept(work: Path) -> dict[str, Any]:
    """What a results file says about the arrays in ``work``; stops when they are outside the limits above."""
    results = work / "results"
    stored = gzip.decompress(STORED.read_bytes())
    if hashlib.sha256(stored).hexdigest() != STORED_SHA256:
        raise SystemExit(f"{STORED.name} is not the record that the inventory names")
    manifest = study.contract.read_json(results / study.INPUT_MANIFEST)
    runs = {name: study.contract.read_json(study.run_directory(name, work) / "provenance.json") for name in RUNS}
    for name, run in runs.items():
        if run != manifest["runs"][name]:
            raise SystemExit(f"{name}: not the run that {results.name}/metrics.json was made from")
        if run["git_commit"] != TAG_COMMIT or run["git_dirty"]:
            raise SystemExit(f"{name}: not made from a clean checkout of v3.4.1")
    rebuilt = (results / "metrics.json").read_bytes()
    document = json.loads(rebuilt)
    if document["manifest_sha256"] != study.contract.sha256_file(results / study.INPUT_MANIFEST):
        raise SystemExit("metrics.json and inputs.json are not of one comparison")
    records = compare_records(json.loads(stored)["records"], document["records"])
    counts = compare_counts(
        study.contract.read_json(HERE / f"results/{COUNTS}-v3.4.1.json"),
        study.contract.read_json(results / f"{COUNTS}.json"),
    )
    digest = hashlib.sha256(rebuilt).hexdigest()
    return {
        "library": {"tag": "v3.4.1", "git_commit": TAG_COMMIT},
        "platform": runs["pdi_f-supplied-dp"]["platform"],
        "gfortran": runs["pdi_f-supplied-dp"]["gfortran"],
        "stored_record_sha256": STORED_SHA256,
        "rebuilt_record_sha256": digest,
        "stored_digest_reproduced": digest == STORED_SHA256,
        "limit": LIMIT,
        **records,
        **counts,
    }
