"""Category changes, single-rule episodes and two traces for the ``pdi.f`` and Wells recursions (issue 2046, post hoc).

The study it extends is ``docs/research/reference-papers/palmer-recursion-divergence.md`` (REFIMPL-29). Its scripts and
the Wells recursion were removed after v3.4.1 (issue 1765), so this script runs against a checkout of that tag and calls
the study's own functions there. It refuses a checkout whose package, study script or inputs differ from the tag, and it
stops, writing nothing, unless the run first gives the stored values that issue 2046 lists.

The registered hypotheses and their verdicts are not touched: every result here was chosen after they were known.

usage, from the root of this repository:
    git worktree add --detach ../climate_indices-v3.4.1 v3.4.1
    uv run --project ../climate_indices-v3.4.1 python \\
        intercomparison/studies/palmer-recursion-categories/categories.py --checkout "$PWD/../climate_indices-v3.4.1"
Writes results/categories.json (about 3 minutes).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess  # nosec B404 # git, with literal arguments and no shell
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1]))
import contract  # noqa: E402

RECORD = HERE / "results/categories.json"
STORED = ROOT / "docs/research/reference-papers/palmer-recursion-divergence-results-v3.4.1.json"
STORED_SHA256 = "430f1cd9d0e142fb329451e1f3b4350aebea0c3e833b20aa9a191cc872102762"  # R50 in reproducibility.md
TAG_COMMIT = "e27bcd9a876d152bc6275bd92c6f976d0b40edc4"  # v3.4.1
MODULES = ("_palmer_pdi", "_palmer_wells", "_palmer_duration", "_palmer_common")
PINNED = (
    "src/climate_indices",  # importing the recursion modules runs the package around them too
    "scripts/characterize_palmer_recursion_divergence.py",
    "tests/fixture/palmer",
    "tests/fixture/nclimdiv",
)
START_YEAR = 1895
EDGES = (0.5, 1.0, 2.0, 3.0, 4.0)
CLASSES = (  # class -5 to 5; Palmer (1965), Table 11
    "extreme drought",
    "severe drought",
    "moderate drought",
    "mild drought",
    "incipient drought",
    "near normal",
    "incipient wet spell",
    "slightly wet",
    "moderately wet",
    "very wet",
    "extremely wet",
)
MORE_THRESHOLDS = (0.005, 0.05)
DIVERGENT = ("0501", 249)  # division and month index (October 1915) of the largest difference
EXAMPLE = ("0101", 288, 310)  # half-open: January 1919 to October 1920, the months of figure specification 2
STATE = ("x1", "x2", "x3", "end_probability")  # what the study compares month by month
PLACES = 6  # decimals stored


def category(x: Any) -> np.ndarray:
    """Palmer's class, -5 to 5. A value on a boundary belongs to the class farther from zero."""
    values = np.asarray(x, dtype=float)
    return (np.sign(values) * np.digitize(np.abs(values), EDGES)).astype(int)


def transitions(pdi: np.ndarray, wells: np.ndarray) -> np.ndarray:
    """Month counts by class: row, under the pdi.f rules; column, under the Wells rules; both from -5 to 5."""
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (category(pdi).ravel() + 5, category(wells).ravel() + 5), 1)
    return matrix


def month_name(index: int) -> str:
    return f"{START_YEAR + index // 12}-{index % 12 + 1:02d}"


def git(directory: Path, *arguments: str) -> str:
    """What git prints, or a stop with git's own error."""
    # GIT_DIR, GIT_WORK_TREE and friends would point git at another repository
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment["GIT_NO_REPLACE_OBJECTS"] = "1"  # a replacement ref could alter the tag's tree
    proc = subprocess.run(  # nosec B603 B607 # literal arguments, no shell
        ["git", *arguments], cwd=directory, env=environment, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise SystemExit(f"git {arguments[0]} failed in {directory}: {proc.stderr.strip()}")
    return proc.stdout


def blob_id(path: Path) -> str:
    """Git's object id of the file as it is on disk, without the clean filters that a checkout can configure."""
    data = path.read_bytes()
    if path.suffix != ".npy":  # git may have given a text file CRLF line ends
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def verify_checkout(checkout: Path) -> None:
    """Refuse a checkout that is not at the tag, or in which a file that the study reads differs from the tag's.

    The files are hashed from disk, because ``git diff`` trusts an index that can be told to assume a file unchanged.
    """
    head = git(checkout, "rev-parse", "HEAD").strip()
    if head != TAG_COMMIT:
        raise SystemExit(f"{checkout} is at {head}, not at v3.4.1 ({TAG_COMMIT})")
    for line in git(checkout, "ls-tree", "-r", TAG_COMMIT, "--", *PINNED).splitlines():
        entry, path = line.split("\t", 1)
        if not (checkout / path).is_file():
            raise SystemExit(f"{path} is missing from {checkout}")
        if entry.split()[2] != blob_id(checkout / path):
            raise SystemExit(f"{path} in {checkout} differs from v3.4.1 ({TAG_COMMIT})")


def read_stored() -> dict[str, Any]:
    """The study's v3.4.1 results, after checking that they are the bytes that the inventory records."""
    data = STORED.read_bytes()
    if hashlib.sha256(data).hexdigest() != STORED_SHA256:
        raise SystemExit(f"{STORED.name} is not the file recorded as R50")
    document: dict[str, Any] = json.loads(data)
    return document


def load_study(checkout: Path) -> Any:
    """The study's module from the checkout, after checking that it runs the checkout's recursion modules."""
    verify_checkout(checkout)
    sys.pycache_prefix = tempfile.mkdtemp()  # compile the checked sources; do not read bytecode cached in the checkout
    atexit.register(shutil.rmtree, sys.pycache_prefix, ignore_errors=True)
    sys.path.insert(0, str(checkout / "scripts"))
    study = importlib.import_module("characterize_palmer_recursion_divergence")
    for name in MODULES:
        origin = Path(str(sys.modules[f"climate_indices.drought.{name}"].__file__)).resolve()
        if origin != (checkout / f"src/climate_indices/drought/{name}.py").resolve():
            raise SystemExit(f"{name} was imported from {origin}, not from {checkout}: run with uv run --project")
    study.verify_pinned_sources()
    return study


def require_equal(what: str, found: Any, stored: Any) -> None:
    if found != stored:
        raise SystemExit(f"{what}: this run gives {found}, the stored v3.4.1 results give {stored}")


def single_rules(study: Any, wells: dict[str, np.ndarray], base: dict[str, np.ndarray]) -> dict[str, Any]:
    """Per rule: what is left when only it takes the Wells form, and when every other rule does.

    An episode is one of the study's, a run of differing months in the unchanged recursions. It is removed when no
    month of its span still differs, and it remains when at least one does. ``months_left`` counts every month that
    differs after the change; ``months_new`` of them lie outside every episode, so they did not differ before it.
    """
    episodes = [(d, start, stop) for d in base for start, stop in study.episodes(base[d])]
    names = study.MECH_NAMES
    if any(mask.any() for mask in study.variant_masks(names, wells).values()):
        raise SystemExit("months still differ after all the rules are changed")

    def count(rules: tuple[str, ...]) -> tuple[dict[str, int], int]:
        masks = study.variant_masks(rules, wells)
        left = sum(int(mask.sum()) for mask in masks.values())
        spans = [int(masks[d][start:stop].sum()) for d, start, stop in episodes]
        return {"months_left": left, "months_new": left - sum(spans)}, sum(months > 0 for months in spans)

    rows = {}
    for name in names:
        only_months, only_episodes = count((name,))
        but_months, but_episodes = count(tuple(other for other in names if other != name))
        rows[name] = {
            "only_this_changed": only_months | {"episodes_removed": len(episodes) - only_episodes},
            "all_but_this_changed": but_months | {"episodes_remaining": but_episodes},
        }
    return {"episodes": len(episodes), "rules": rows}


def trace(study: Any, division: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Each month's Z and, for each recursion, its state, PDSI and class; and which state values differ, unrounded."""
    z = study.load_z(division)
    pdi_factors, wells_factors = study.default_factors()
    pdi, pdi_rows = study.trace_pdi(z, pdi_factors)
    wells = study.run_both(z, pdi_factors, wells_factors)[1]
    states = {
        "pdi": (np.array([row["post"] for row in pdi_rows]), pdi.pdsi.reshape(-1)),
        "wells": (np.column_stack([wells.x1, wells.x2, wells.x3, wells.probability]), wells.pdsi),
    }

    def number(value: float) -> float:
        return round(float(value), PLACES) + 0.0  # no negative zero

    months = [
        {"index": t, "month": month_name(t), "z": number(z[t])}
        | {
            name: dict(zip(STATE, map(number, state[t]), strict=True))
            | {"pdsi": number(pdsi[t]), "category": int(category(pdsi[t]))}
            for name, (state, pdsi) in states.items()
        }
        for t in range(z.size)
    ]
    return months, np.abs(states["pdi"][0] - states["wells"][0]) > study.STATE_TOL


def divergent_trace(study: Any, base: dict[str, np.ndarray]) -> dict[str, Any]:
    """Division 0501, from the last month with one state to the month in which the states agree again."""
    division, peak = DIVERGENT
    months, differs = trace(study, division)
    start, stop = next(span for span in study.episodes(differs.any(axis=1)) if span[0] <= peak < span[1])
    output = next(span for span in study.episodes(base[division]) if span[0] <= peak < span[1])
    return {
        "division": division,
        "largest_difference": month_name(peak),
        "last_same_state": month_name(start - 1),
        "first_different_state": month_name(start),
        "first_different_fields": [name for name, differ in zip(STATE, differs[start], strict=True) if differ],
        "pdsi_differs": [month_name(output[0]), month_name(output[1] - 1)],
        "same_state_again": month_name(stop),
        "months": months[start - 1 : stop + 1],
    }


def example_series(study: Any, base: dict[str, np.ndarray]) -> dict[str, Any]:
    """Division 0101, the months of figure specification 2, with the months that the figure marks (issue 1949)."""
    division, start, stop = EXAMPLE
    months, _ = trace(study, division)

    def established(t: int, name: str) -> bool:
        return months[t][name]["x3"] != 0  # the recursions clear a spell by assigning zero

    # The sign tells a new spell from the one it ends in the same month.
    only_wells = [
        t
        for t in range(start, stop)
        if established(t, "wells")
        and np.sign(months[t]["wells"]["x3"]) != np.sign(months[t - 1]["wells"]["x3"])
        and not established(t, "pdi")
    ]
    spans = [span for span in study.episodes(base[division]) if start <= span[0] and span[1] < stop]
    if len(spans) != 1:
        raise SystemExit(f"division {division}: expected one episode inside the stored months, found {spans}")
    return {
        "division": division,
        "wells_alone_establishes": [month_name(t) for t in only_wells],
        "first_different_pdsi": month_name(spans[0][0]),
        "same_pdsi_again": month_name(spans[0][1]),
        "month_before": months[start - 1],
        "months": months[start:stop],
    }


def compute(study: Any, stored: dict[str, Any]) -> dict[str, Any]:
    divisions = study.divisions()
    pdi, wells, base, x3 = study._base_masks(divisions)
    pdi_all, wells_all = (np.stack([series[d] for d in divisions]) for series in (pdi, wells))
    gap = np.abs(pdi_all - wells_all)
    if not np.array_equal(category(pdi_all), study.palmer_category(pdi_all)):
        raise SystemExit("the class rule here is not the study's palmer_category")

    # First the stored values.
    headline, peak = stored["headline"]["P"], stored["largest_by_label"]["A"]
    require_equal("months", int(gap.size), headline["months"])
    counts = {key: int((gap > float(key)).sum()) for key in headline["disagree_counts"]}
    require_equal("months over each limit", counts, headline["disagree_counts"])
    row, column = np.unravel_index(gap.argmax(), gap.shape)
    require_equal(
        "largest difference",
        (round(float(gap.max()), PLACES), divisions[row], int(column), month_name(int(column))),
        (peak["abs_diff"], peak["division"], peak["month_index"], f"{peak['year']}-{peak['month']:02d}"),
    )
    require_equal("largest difference traced", (divisions[row], int(column)), DIVERGENT)
    matrix = transitions(pdi_all, wells_all)
    changed = category(pdi_all) != category(wells_all)
    require_equal("months in different classes", int(changed.sum()), stored["category_changes"]["months"])
    require_equal("drought classes", study._drought_class_moves(pdi, wells), stored["post_hoc"]["drought_classes"])
    subset = {d: study._h5_months(*x3[d], n_series=gap.shape[1]) for d in divisions}
    h5 = stored["hypotheses"]["H5"]
    found = (sum(map(len, subset.values())), sum(int(base[d][subset[d]].sum()) for d in divisions))
    require_equal("H5 months", found, (h5["n"], h5["disagreeing"]))
    rules = single_rules(study, wells, base)
    require_equal("episodes", rules["episodes"], stored["episodes"])
    remaining, labels = (stored["attribution"][k] for k in ("remaining_disagreeing_months", "episodes_by_label"))
    for name, rule in rules["rules"].items():
        only, but = rule["only_this_changed"], rule["all_but_this_changed"]
        require_equal(f"only {name}", only["months_left"], remaining[f"only {name}"])
        require_equal(f"all but {name}", but["months_left"], remaining[f"all but {name}"])
        # An "overdetermined:" label lists rules that each remove the episode alone, so it needs none of them.
        needed = sum(n for label, n in labels.items() if ":" not in label and name in label.split("+"))
        require_equal(f"episodes that need {name}", but["episodes_remaining"], needed)

    per_division = {}
    for i, d in enumerate(divisions):
        in_subset = int(changed[i][subset[d]].sum())
        per_division[d] = {
            "changed": int(changed[i].sum()),
            "share": round(float(changed[i].mean()), PLACES),
            "established_months": len(subset[d]),
            "established_changed": in_subset,
            "established_share": round(in_subset / len(subset[d]), PLACES) if subset[d] else None,
        }
    in_subset = sum(row["established_changed"] for row in per_division.values())
    return {
        "months": int(gap.size),
        "months_per_division": int(gap.shape[1]),
        "over": {str(limit): int((gap > limit).sum()) for limit in MORE_THRESHOLDS},
        "category_matrix": {
            "classes": list(CLASSES),
            "rows": "pdi.f rules",
            "columns": "Wells rules",
            "months": matrix.tolist(),
            "boundary_cases": {f"{x:+.2f}": CLASSES[int(category(x)) + 5] for x in (2.0, -2.0)},
            "values_on_a_boundary": int(sum(np.isin(np.abs(v), EDGES).sum() for v in (pdi_all, wells_all))),
        },
        "category_changes": {
            "months": int(changed.sum()),
            "established": {"months": found[0], "changed": in_subset, "share": round(in_subset / found[0], PLACES)},
            "by_division": per_division,
        },
        "single_rules": rules,
        "traces": {"0501": divergent_trace(study, base), "0101": example_series(study, base)},
    }


def harness_commit(allow_dirty: bool) -> dict[str, Any]:
    commit = git(ROOT, "rev-parse", "HEAD").strip()
    sources = (str(Path(name).resolve()) for name in (__file__, str(contract.__file__), STORED))
    dirty = bool(git(ROOT, "status", "--porcelain", "--", *sources).strip())
    if dirty and not allow_dirty:
        raise SystemExit("commit this script and contract.py first, or pass --allow-dirty with --out for a trial run")
    return {"git_commit": commit, "git_dirty": dirty}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Category changes and traces of the two Palmer recursions.")
    parser.add_argument("--checkout", type=contract.path_arg, required=True, help="a checkout of the tag v3.4.1")
    parser.add_argument("--out", type=contract.path_arg, default=RECORD)
    parser.add_argument("--allow-dirty", action="store_true", help="a trial run; needs an --out of its own")
    arguments = parser.parse_args(argv)
    if arguments.out.resolve() == STORED:
        parser.error("--out must not replace the stored baseline")
    if arguments.allow_dirty and arguments.out.resolve() == RECORD:
        parser.error("--allow-dirty needs --out: a trial run must not replace the committed record")
    harness = harness_commit(arguments.allow_dirty)
    results = compute(load_study(arguments.checkout), read_stored())
    verify_checkout(arguments.checkout)  # nothing that the run read has changed since the first check
    document = {
        "post_hoc": True,
        "library": {"tag": "v3.4.1", "git_commit": TAG_COMMIT},
        "harness": harness,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        **results,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    contract.write_json(arguments.out, document)


if __name__ == "__main__":
    main()
