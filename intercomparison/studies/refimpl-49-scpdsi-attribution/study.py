"""REFIMPL-49 (issue 2018): exchange the stages of the self-calibrating PDSI programs, and judge H1 to H7.

The design, the hypotheses and the criteria are in
``docs/research/reference-papers/scpdsi-attribution-prereg.md``.

usage:
    study.py exchange --work DIR --exchange {E1,E2} [--divisions 0101,...]
    study.py compare --work DIR --divisions 0101                 the pilot
    study.py compare --work DIR --prereg-tag prereg/2018-1       H1 to H5, on every division, at the tagged commit

H6 and H7 wait for a second registration, ``prereg/2018-2``. Until ``PRINTED_DECIMALS`` fixes their tolerances they are
*not run*, and ``compare`` refuses a work directory that holds ``wells-original``.

``--work`` holds one directory per run:

* ``library-python`` and ``library-native``, from ``study.py library`` of REFIMPL-31 (``../refimpl-31-palmer``);
* ``ktripa``, from the recipe ``docs/research/reference-papers/containers/palmer-ktripa``;
* ``wells-original``, from the recipe of the original C++: ``stages.npz`` with ``pdsi`` (division, month) and
  ``dur`` (division; wetm, wetb, drym, dryb), ``divisions.json``, and the ``provenance.json`` of
  ``containers/_provenance.py`` with ``archive_sha256``, ``source_sha256``, ``decimals_pdsi`` and ``decimals_dur``;
* ``exchange-E1`` and ``exchange-E2``, from ``exchange``.

``exchange`` writes arrays and compares nothing. E1 runs on this checkout and calls ``scpdsi-tools`` in
``<work>/ktripa/upstream``. E2 needs the library of ``dde6000c``, which holds both cores: put the ``src`` directory of
a clean checkout of that commit on ``PYTHONPATH``.

A chain is named by the stages taken from the other program: F (duration factors), C (rescaling loop) and R
(recursion). ``chain_none`` is the new core alone. The chains attribute differences: no chain is the output of a
program, so their results are written to ``attribution.json`` and never to ``metrics.json``.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import importlib.util
import json
import re
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def _load(name: str, path: Path) -> ModuleType:
    """Load one file as a module, without putting its directory on ``sys.path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


refimpl31 = _load("refimpl31_palmer_study", ROOT / "intercomparison/studies/refimpl-31-palmer/study.py")
_provenance, contract, metrics = refimpl31._provenance, refimpl31.contract, refimpl31.metrics

SEED = 2018
SHARE_ROW = 6  # the measure that H4 and H5 summarize; it keys their bootstrap
PILOT = ["0101"]
RESULTS = "results-refimpl-49"  # REFIMPL-31 writes to <work>/results
EARLIER_COMMIT = "dde6000cfc3412bca2610e898b553420949cf3b9"
KTRIPA_COMMIT = "c73b22c89218236e766fbf2895f2a16ebd8f366e"
ARCHIVE_SHA256 = "52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba"  # scPDSI.zip
CALIBRATION = slice(
    (refimpl31.CAL_FIRST - refimpl31.START_YEAR) * 12, (refimpl31.CAL_LAST - refimpl31.START_YEAR + 1) * 12
)

EQUIVALENT = 1e-6  # the protocol's "equivalent"
STORED = 5e-5  # the tolerance of the stored arrays of the earlier path
RECORDED_SHARE, SHARE_TOLERANCE = 23.08, 0.05  # H1, in percent and percentage points
# Decimals that the original C++ prints, by stage ("pdsi", "dur"). They fix the tolerances of H6 and H7, so they are
# set here before the tag and are not read from the run. Empty until the second registration, which adds H6 and H7.
PRINTED_DECIMALS: dict[str, int] = {}
FIRST_TAG = "prereg/2018-1"  # registers H1 to H5 only

LIBRARY, NATIVE, ORACLE, KTRIPA, ORIGINAL = (
    refimpl31.LIBRARY_SCPDSI, "library-native/scpdsi", "wells-oracle", "ktripa", "wells-original",
)  # fmt: skip
EXCHANGES = {"E1": "exchange-E1", "E2": "exchange-E2"}
# whole-program run -> lineage.json implementation id
PROGRAMS = {
    LIBRARY: "climate_indices", NATIVE: "climate_indices", ORACLE: "sibada_scpdsi", KTRIPA: "ktripa_scpdsi",
    ORIGINAL: "wells_cpp",
}  # fmt: skip
FINAL = ("pdsi", "phdi", "pmdi", "z_final", "dur")  # the stages reported for every whole-program pair
H2_STAGES = ("pdsi", "phdi", "pmdi", "z_final")
# (package run, reference run) -> the hypothesis that each stage decides; every other stage is exploratory
PAIRS: dict[tuple[str, str], dict[str, str]] = {
    (LIBRARY, ORACLE): {"pdsi": "H1"},
    (NATIVE, LIBRARY): dict.fromkeys(H2_STAGES, "H2"),
    (LIBRARY, KTRIPA): {"kprime": "H3", "z": "H3", "pdsi": "H4"},
    (ORACLE, KTRIPA): {"pdsi": "H4"},
    (ORIGINAL, ORACLE): {"dur": "H6"},
    (LIBRARY, ORIGINAL): {},
    (ORIGINAL, KTRIPA): {},
    (NATIVE, ORACLE): {},
    (NATIVE, KTRIPA): {},
    (NATIVE, ORIGINAL): {},
}
CHAINS = ("none", "F", "C", "R", "FC", "FR", "CR", "FCR")

# protocol C6 fields that are the same for every run of the study
PROTOCOL_FIELDS = {
    "protocol_version": metrics.PROTOCOL_VERSION,
    "seed": SEED,
    "configured_calibration_years": [refimpl31.CAL_FIRST, refimpl31.CAL_LAST],
    "period_label": {"rule": "calendar month of each step; the record starts in January", "labels": list(range(1, 13))},
    "output_bound": None,
    "zero_handling": "not applicable",
}

Stages = dict[str, np.ndarray]  # stage name -> array whose first axis is the division
Runs = dict[str, Any]  # run name -> its Stages, or None when the run is absent
Recurse = Callable[[np.ndarray], np.ndarray]


# --- the programs, one division at a time -------------------------------------------------------


class Factors(NamedTuple):
    """Duration factors in both forms, so a program never reads a converted copy of its own."""

    mb: tuple[float, float, float, float]  # wetm, wetb, drym, dryb
    pq: tuple[float, float, float, float]  # p_dry, q_dry, p_wet, q_wet


class Program(NamedTuple):
    """The three stages of one program, all starting from the same unscaled Z."""

    factors: Factors  # F
    rescale: Callable[..., np.ndarray]  # C: (factors, recurse) -> the index after the last pass
    recurse: Callable[[Factors, np.ndarray], np.ndarray]  # R: (factors, Z) -> the index


def factors_from_mb(wetm: float, wetb: float, drym: float, dryb: float) -> Factors:
    wet, dry = wetm + wetb, drym + dryb
    return Factors(mb=(wetm, wetb, drym, dryb), pq=(dryb / dry, 1.0 / dry, wetb / wet, 1.0 / wet))


def factors_from_pq(p_dry: float, q_dry: float, p_wet: float, q_wet: float) -> Factors:
    return Factors(
        mb=((1.0 - p_wet) / q_wet, p_wet / q_wet, (1.0 - p_dry) / q_dry, p_dry / q_dry),
        pq=(p_dry, q_dry, p_wet, q_wet),
    )


def new_core(precips: np.ndarray, pet: np.ndarray, awc: float) -> tuple[Program, Stages, Any]:
    """The clean-room core, called as ``scpdsi()`` calls it, with its unscaled Z, K' and duration factors.

    The third value is the prepared water balance, which the earlier path shares.
    """
    from climate_indices.drought import _palmer_selfcal as core
    from climate_indices.drought import palmer

    prepared = palmer._initialize_prepared(
        precips, pet, awc, refimpl31.START_YEAR, refimpl31.CAL_FIRST, refimpl31.CAL_LAST
    )
    palmer._calc_water_balances(prepared)
    palmer._calc_cafec_coefficients(prepared)
    prepared.ak = np.ones((12, prepared.n_cells))  # with every K factor 1, the Z-index is the moisture departure
    departures = palmer._calc_raw_zindex(prepared).reshape(-1)
    years = prepared.n_calb_years
    calibrate = partial(
        core.self_calibrated_palmer,
        departures,
        start_month=1,
        mean_pet=prepared.petsum[:, 0] / years,
        mean_recharge=prepared.rsum[:, 0] / years,
        mean_runoff=prepared.rosum[:, 0] / years,
        mean_precip=prepared.psum[:, 0] / years,
        mean_loss=prepared.tlsum[:, 0] / years,
        calibration=(CALIBRATION.start, CALIBRATION.stop - 1),
    )
    passes: list[np.ndarray] = []

    def record(anomalies: np.ndarray, duration_factors: Any) -> Any:
        passes.append(anomalies)  # the result holds the rescaled Z only
        return core.index_from_anomalies(anomalies, duration_factors=duration_factors)

    result = calibrate(recursion=record)
    if not passes:
        raise ValueError(f"the new core cannot calibrate this division: {result.status!r}")

    def rescale(factors: Factors, recurse: Recurse) -> np.ndarray:
        def recursion(anomalies: np.ndarray, duration_factors: Any) -> Any:
            x = recurse(anomalies)
            unused = np.full_like(x, np.nan)
            return core.IndexSeries(x=x, x1=unused, x2=unused, x3=unused, probability=unused)

        x: np.ndarray = calibrate(duration_factors=core.DurationFactors(*factors.pq), recursion=recursion).x
        return x

    def recurse(factors: Factors, z: np.ndarray) -> np.ndarray:
        x: np.ndarray = core.index_from_anomalies(z, duration_factors=core.DurationFactors(*factors.pq)).x
        return x

    program = Program(factors_from_pq(*result.duration_factors), rescale, recurse)
    return program, {"z": passes[0], "kprime": result.k_prime, "dur": np.array(program.factors.mb)}, prepared


def damped_rescaling(z: np.ndarray, factors: Factors | None, recurse: Recurse) -> np.ndarray:
    """The rescaling loop of ``scpdsi-tools`` at ``KTRIPA_COMMIT`` (MIT, Copyright (c) 2026 Kumar P Tripathy).

    It is restated because that program has no function for it: the loop is part of its ``scpdsi()``.
    """
    series, best, best_score = z, z, np.inf
    for _ in range(8):
        low, high = np.nanpercentile(recurse(series)[CALIBRATION], (2.0, 98.0))
        if not (np.isfinite(low) and np.isfinite(high) and low < 0.0 < high):
            break
        score = abs(low + 4.0) + abs(high - 4.0)
        if score < best_score:
            best, best_score = series, score
        if score < 0.1:
            break
        dry, wet = (np.clip(np.sqrt(4.0 / size), 0.5, 2.0) for size in (-low, high))
        series = np.where(series < 0.0, series * dry, series * wet)
    return recurse(best)


def tools_program(tools: Any, z: np.ndarray) -> Program:
    """``scpdsi-tools``: its factors and recursion as they are, its loop restated."""
    national = ((1.0 - tools.PALMER_P) / tools.PALMER_Q, tools.PALMER_P / tools.PALMER_Q)
    wet, dry = (tools._duration_factors(z[CALIBRATION], sign, 48) or national for sign in (1, -1))

    def recurse(factors: Factors, series: np.ndarray) -> np.ndarray:
        x: np.ndarray = tools._recursion(series, factors.mb[:2], factors.mb[2:])[0]
        return x

    return Program(factors_from_mb(*wet, *dry), partial(damped_rescaling, z), recurse)


def earlier_program(z: np.ndarray) -> Program:
    """The earlier path of ``scpdsi()`` at ``EARLIER_COMMIT``, with the loop of its private entry point restated."""
    from climate_indices.drought import palmer, self_calibration

    wet, dry = (
        palmer._scpdsi_duration_factors(z[CALIBRATION], sign)
        for sign in (self_calibration.WET_SIGN, self_calibration.DRY_SIGN)
    )

    def rescale(factors: Factors, recurse: Recurse, passes: int = 3) -> np.ndarray:
        series, x = z, recurse(z)
        for _ in range(passes):
            low, high = (self_calibration.nan_safe_percentile(x[CALIBRATION], share) for share in (0.02, 0.98))
            series = palmer._rescale_scpdsi_zindex(series, low, high)
            x = recurse(series)
        return x

    def recurse(factors: Factors, series: np.ndarray) -> np.ndarray:
        x: np.ndarray = palmer._wells_recursion(series, palmer.DurationFactors.from_fitted(*factors.mb))[0]
        return x

    return Program(factors_from_mb(*wet, *dry), rescale, recurse)


def earlier_z(prepared: Any) -> np.ndarray:
    """The unscaled Z of the earlier path at ``EARLIER_COMMIT``."""
    from climate_indices.drought import palmer

    palmer._calc_zindex_factors(prepared)
    palmer._calc_scpdsi_k_factors(prepared)
    z: np.ndarray = palmer._calc_raw_zindex(prepared).reshape(-1)
    return z


def run_chains(new: Program, other: Program) -> Stages:
    """The index of each of the eight chains; each stage function runs unmodified."""
    chains = {}
    for name in CHAINS:
        fit, loop, spell = (other if stage in name else new for stage in "FCR")
        chains[f"chain_{name}"] = loop.rescale(fit.factors, partial(spell.recurse, fit.factors))
    return chains


# --- exchange -----------------------------------------------------------------------------------


def require_library(commit: str | None) -> str:
    """The commit of the imported library, which must be this checkout (``None``) or a clean ``commit``."""
    import climate_indices

    root = Path(climate_indices.__file__).resolve().parents[2]
    if commit is None and root != ROOT:
        raise SystemExit(f"climate_indices comes from {root}, not from this checkout ({ROOT})")
    found: str = _provenance.snapshot(root) if (root / ".git").exists() else "not a checkout"
    if commit is not None and found != commit:
        raise SystemExit(f"climate_indices must come from a clean checkout of {commit}: {root} is {found}")
    return found.partition("+")[0]


def require_tools(work: Path) -> Path:
    """The checkout of ``scpdsi-tools`` that its recipe made, unmodified and at the pinned commit."""
    upstream = work / "ktripa/upstream"
    found = _provenance.snapshot(upstream) if (upstream / ".git").exists() else "absent"
    if found != KTRIPA_COMMIT:
        raise SystemExit(f"{upstream} must be a clean checkout of {KTRIPA_COMMIT}, it is {found}: run palmer-ktripa")
    return upstream


def load_tools(work: Path) -> ModuleType:
    upstream = require_tools(work)
    sys.dont_write_bytecode = True  # a __pycache__ in the checkout would make it modified
    return _load("scpdsi_tools", upstream / "scpdsi_tools.py")


def division_stages(exchange: str, division: str, awc: float, tools: ModuleType | None) -> Stages:
    try:
        return _division_stages(exchange, division, awc, tools)
    except Exception as error:
        error.add_note(f"division {division}")
        raise


def _division_stages(exchange: str, division: str, awc: float, tools: ModuleType | None) -> Stages:
    directory = ROOT / "tests/fixture/palmer" / division
    precips, pet = (np.load(directory / f"{name}.npy").astype(np.float64) for name in ("precips", "pet"))
    with np.errstate(all="ignore"):
        new, stages, prepared = new_core(precips, pet, awc)
        if exchange == "E1":
            other = tools_program(tools, stages["z"])
        else:
            other = earlier_program(stages["z"])
            stages["z_earlier"] = earlier_z(prepared)
            recurse = partial(other.recurse, other.factors)
            stages["chain_one_pass"] = other.rescale(other.factors, recurse, passes=1)  # H7
        stages.update(run_chains(new, other), dur_other=np.array(other.factors.mb))
    if bad := sorted(name for name, values in stages.items() if not np.isfinite(values).all()):
        raise SystemExit(f"division {division}: {bad} are not finite in every month")
    return stages


def write_exchange(work: Path, exchange: str, divisions: Sequence[str]) -> None:
    from climate_indices.drought import palmer

    started_at = _provenance.snapshot(ROOT)
    library = EARLIER_COMMIT if exchange == "E2" else None
    fields = {"exchange": exchange, "library_commit": require_library(library)}
    tools = None
    if exchange == "E1":
        tools = load_tools(work)
        fields["upstream_commit"] = KTRIPA_COMMIT
    awc = json.loads((ROOT / "tests/fixture/palmer_awc.json").read_text())
    out = work / EXCHANGES[exchange]
    out.mkdir(parents=True, exist_ok=True)
    (out / _provenance.FILENAME).unlink(missing_ok=True)  # written last: marks a complete run
    previous, palmer._native = palmer._native, None  # the Python path, as in library-python
    try:
        rows = [division_stages(exchange, division, awc[division], tools) for division in divisions]
    finally:
        palmer._native = previous
    require_library(library)  # neither checkout that the run imports from may have changed since the start
    if exchange == "E1":
        require_tools(work)
    np.savez_compressed(out / "stages.npz", **refimpl31.stack(rows))
    contract.write_json(out / "divisions.json", {"divisions": list(divisions)})
    _provenance.write(ROOT, out, started_at, **fields, **PROTOCOL_FIELDS)
    print(out)


# --- the criteria -------------------------------------------------------------------------------


def same_masks(a: np.ndarray, b: np.ndarray) -> bool:
    return not any(metrics.mask_mismatch(x, y) for x, y in zip(a, b, strict=True))


def agreement(a: np.ndarray, b: np.ndarray, tolerance: float) -> dict[str, Any]:
    """The divisions in which ``max|a - b|`` exceeds the tolerance, or a value is finite in one series only."""
    deviations = [
        np.nan if metrics.mask_mismatch(x, y) else metrics.difference_class(x, y, edges=None)["d"]
        for x, y in zip(a, b, strict=True)
    ]
    # NaN (no common mask, or no finite value) is never within the tolerance
    over = sum(not metrics.within_tolerance(d, tolerance) for d in deviations)
    return {"tolerance": tolerance, "max_deviation": float(np.max(deviations)), "divisions_over": over}


def class_shares(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per division, the share of months in another class on Palmer's edges."""
    return np.array(
        [
            metrics.class_change_share(x, y, scale=refimpl31.PDSI_EDGES, drought_codes=metrics.DROUGHT_CODES)["share"]
            for x, y in zip(a, b, strict=True)
        ]
    )


def share_interval(values: np.ndarray) -> tuple[float, float]:
    interval: tuple[float, float] = metrics.median_interval(values, seed=SEED, row=SHARE_ROW)
    return interval


def printed_tolerance(stage: str) -> float:
    """Half a unit of the last decimal that the original C++ prints, and at least 1e-6."""
    return max(0.5 * 10.0 ** -PRINTED_DECIMALS[stage], EQUIVALENT)


def _verdict(passed: bool, **evidence: Any) -> dict[str, Any]:
    return {"verdict": "pass" if passed else "fail", **evidence}


def _not_run(reason: str) -> dict[str, Any]:
    return {"verdict": "not run", "reason": reason}


def _h1(library: Stages, oracle: Stages) -> dict[str, Any]:
    from climate_indices.drought import _palmer_selfcal

    a, b = (_palmer_selfcal._classify(stages["pdsi"]) for stages in (library, oracle))
    known = (a >= 0) & (b >= 0)
    share = 100.0 * float(np.mean(a[known] != b[known]))
    close = metrics.within_tolerance(abs(share - RECORDED_SHARE), SHARE_TOLERANCE)
    return _verdict(close and same_masks(library["pdsi"], oracle["pdsi"]), share_percent=share)


def _same_class(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """H2 and H3: every division of every stage is numerically identical or equivalent."""
    stages = {stage: agreement(a, b, EQUIVALENT) for stage, (a, b) in pairs.items()}
    return _verdict(all(result["divisions_over"] == 0 for result in stages.values()), stages=stages)


def _h4(library: Stages, oracle: Stages, ktripa: Stages) -> dict[str, Any]:
    new, earlier = (class_shares(stages["pdsi"], ktripa["pdsi"]) for stages in (library, oracle))
    interval = share_interval(new - earlier)
    masks = all(same_masks(stages["pdsi"], ktripa["pdsi"]) for stages in (library, oracle))
    return _verdict(masks and interval[1] < 0.0, median=float(np.median(new - earlier)), interval=interval)


def _h5(e1: Stages) -> dict[str, Any]:
    base = e1["chain_none"]
    effects = {stage: class_shares(e1[f"chain_{stage}"], base) for stage in "FCR"}
    medians = {stage: float(np.median(values)) for stage, values in effects.items()}
    intervals = {stage: share_interval(effects["F"] - effects[stage]) for stage in "CR"}
    passed = all(same_masks(e1[f"chain_{stage}"], base) for stage in "FCR") and all(
        medians["F"] > medians[stage] and intervals[stage][0] > 0.0 for stage in "CR"
    )
    return _verdict(passed, medians=medians, interval_F_minus_C=intervals["C"], interval_F_minus_R=intervals["R"])


def _h6(original: Stages | None, oracle: Stages) -> dict[str, Any]:
    if "dur" not in PRINTED_DECIMALS:
        return _not_run("no tolerance is registered: PRINTED_DECIMALS has no 'dur'")
    if original is None:
        return _not_run("wells-original is absent")
    if "dur" not in original:
        return _not_run("wells-original has no duration factors")
    wet, dry = (
        agreement(original["dur"][:, side], oracle["dur"][:, side], printed_tolerance("dur"))
        for side in (slice(0, 2), slice(2, 4))
    )
    result = _verdict(wet["divisions_over"] == 0, wet=wet, dry=dry)
    if dry["divisions_over"]:  # the inputs or the fit differ, so the wet factors do not test the filter
        result["verdict"] = "not decided"
    return result


def _h7(original: Stages | None, e2: Stages) -> dict[str, Any]:
    if "pdsi" not in PRINTED_DECIMALS:
        return _not_run("no tolerance is registered: PRINTED_DECIMALS has no 'pdsi'")
    if original is None:
        return _not_run("wells-original is absent")
    result = agreement(original["pdsi"], e2["chain_one_pass"], printed_tolerance("pdsi"))
    return _verdict(result["divisions_over"] == 0, **result)


def verdicts(runs: Runs) -> dict[str, dict[str, Any]]:
    """The registered criteria, applied to the runs."""
    library, native, oracle, ktripa = (runs[name] for name in (LIBRARY, NATIVE, ORACLE, KTRIPA))
    e1, e2 = (runs[name] for name in EXCHANGES.values())
    return {
        "H1": _h1(library, oracle),
        "H2": _same_class({stage: (native[stage], library[stage]) for stage in H2_STAGES}),
        "H3": _same_class({stage: (e1[stage], ktripa[stage]) for stage in ("kprime", "z")}),
        "H4": _h4(library, oracle, ktripa),
        "H5": _h5(e1),
        "H6": _h6(runs[ORIGINAL], oracle),
        "H7": _h7(runs[ORIGINAL], e2),
    }


# --- what stops the study -----------------------------------------------------------------------


def stopping_problems(runs: Runs) -> list[str]:
    """The registered checks that fail. A message gives no size, because the pilot must not show one."""
    library, oracle, ktripa = (runs[name] for name in (LIBRARY, ORACLE, KTRIPA))
    e1, e2 = (runs[name] for name in EXCHANGES.values())
    own = "every stage from"
    checks = (
        (f"E1: {own} the new core, against scpdsi()", e1["chain_none"], library["pdsi"], EQUIVALENT),
        (f"E1: {own} scpdsi-tools, against its scpdsi()", e1["chain_FCR"], ktripa["pdsi"], EQUIVALENT),
        ("E1: unscaled Z of the new core and of scpdsi-tools (also in H3)", e1["z"], ktripa["z"], EQUIVALENT),
        (f"E2: {own} the new core, exactly scpdsi()", e2["chain_none"], library["pdsi"], 0.0),
        (f"E2: {own} the earlier path, against wells-oracle", e2["chain_FCR"], oracle["pdsi"], STORED),
        ("E2: unscaled Z of the new core and of the earlier path", e2["z"], e2["z_earlier"], EQUIVALENT),
    )
    problems = []
    for label, a, b, tolerance in checks:
        if over := agreement(a, b, tolerance)["divisions_over"]:
            problems.append(f"{label}: over {tolerance:g} in {over} of {len(a)} divisions")
    return problems


def original_problems(stages: Stages, record: dict[str, Any]) -> list[str]:
    """Why the run of the original C++ is not the one whose tolerances this script fixes."""
    if not PRINTED_DECIMALS:  # whatever stages the run holds
        return [f"{ORIGINAL}: PRINTED_DECIMALS is empty, so no output of this program is compared"]
    problems = []
    if record.get("archive_sha256") != ARCHIVE_SHA256:
        problems.append(f"{ORIGINAL}: made from another archive than the registered one")
    if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("source_sha256")), flags=re.ASCII):
        problems.append(f"{ORIGINAL}: records no source_sha256, the digest of src/scpdsi.cpp")
    if "pdsi" not in stages:  # its duration factors are optional, its index is not
        problems.append(f"{ORIGINAL}: holds no pdsi")
    for stage in ("pdsi", "dur"):
        fixed, printed = PRINTED_DECIMALS.get(stage), record.get(f"decimals_{stage}")
        if fixed is not None and str(printed) != str(fixed):
            problems.append(f"{ORIGINAL}: records {printed} decimals of {stage}, but PRINTED_DECIMALS fixes {fixed}")
        elif fixed is None and stage in stages:
            problems.append(f"{ORIGINAL}: PRINTED_DECIMALS fixes no tolerance for {stage}")
    return problems


def identity_problems(provenance: dict[str, Any]) -> list[str]:
    """Runs that do not come from the program, backend or commit that their directory stands for."""
    expected = {
        KTRIPA: {"upstream_commit": KTRIPA_COMMIT},
        EXCHANGES["E1"]: {"exchange": "E1", "upstream_commit": KTRIPA_COMMIT},
        EXCHANGES["E2"]: {"exchange": "E2", "library_commit": EARLIER_COMMIT},
    }
    problems: list[str] = refimpl31.identity_problems(provenance)
    for directory, fields in expected.items():
        for field, value in fields.items():
            if (found := provenance[directory].get(field)) != value:
                problems.append(f"{directory}: recorded {field} is {found!r}, expected {value!r}")
    return problems


def run_problems(
    runs: Runs, provenance: dict[str, Any], environment: dict[str, Any], divisions: Sequence[str], tag: str | None
) -> list[str]:
    """Why these runs cannot be compared, or not under this tag."""
    commit = str(environment["git_commit"])
    problems = identity_problems(provenance)
    if runs[ORIGINAL] is not None:
        problems += original_problems(runs[ORIGINAL], provenance[ORIGINAL])
    if tag is None:
        made_at = {directory: record["git_commit"] for directory, record in provenance.items()}
        return problems + [
            f"{run}: made at {made}, compared at {commit}" for run, made in made_at.items() if made != commit
        ]
    required = {name: stages for name, stages in runs.items() if name != ORIGINAL or tag != FIRST_TAG}
    problems += refimpl31.registration_problems(required, provenance, commit, divisions)  # checks the commits too
    if PRINTED_DECIMALS and tag == FIRST_TAG:
        problems.append(f"{FIRST_TAG} does not register H6 and H7, but PRINTED_DECIMALS is set")
    if tag != FIRST_TAG and "pdsi" not in PRINTED_DECIMALS:  # H7 runs without duration factors, H6 does not
        problems.append(f"{tag} registers H6 and H7, but PRINTED_DECIMALS fixes no tolerance for pdsi")
    if environment["git_dirty"]:
        problems.append("comparing from a modified working tree")
    return problems


# --- compare ------------------------------------------------------------------------------------


def unit_measures(x: np.ndarray, y: np.ndarray, edges: Sequence[float] | None) -> dict[int, dict[str, Any]]:
    """Rows 4, 5 and 9 of one division, and row 6 for a stage that has class edges."""
    measured: dict[int, dict[str, Any]] = {
        4: metrics.pair_agreement(x, y),
        5: metrics.difference_class(x, y, edges=edges),
        9: {"value": metrics.mask_mismatch(x, y)},
    }
    if edges is not None:
        measured[6] = metrics.class_change_share(x, y, scale=edges, drought_codes=metrics.DROUGHT_CODES)
    return measured


def summary_records(
    record: Callable[..., dict[str, Any]], units: Sequence[dict[int, dict[str, Any]]], options: dict[str, Any]
) -> list[dict[str, Any]]:
    """The counts of row 5, and rows 16 and 17 of every other scalar, across divisions."""
    classes = collections.Counter(measured[5]["class"] for measured in units)
    shares = {name: count / len(units) for name, count in classes.items()}
    records = [record(5, {"counts": dict(classes), "shares": shares}, unit=None, options=options)]
    scalars = [(row, key) for row, values in units[0].items() for key in values if key not in ("n", "class")]
    for row, key in scalars:
        values = [measured[row][key] for measured in units]
        of = {**options, "scalar": key, "of_row": row}
        interval = metrics.median_interval(values, seed=SEED, row=row)  # keyed on the summarized row
        records.append(record(16, metrics.across_unit_summary(values), unit=None, options=of))
        records.append(record(17, interval, unit=None, options={**of, "seed": SEED}))
    return records


def pair_records(pair: tuple[str, str], a: Stages, b: Stages, divisions: Sequence[str]) -> list[dict[str, Any]]:
    """Rows 4, 5, 6 and 9 of one whole-program pair per division, and rows 16 and 17 across divisions."""
    record = partial(metrics.record, implementations=[PROGRAMS[run] for run in pair], rung="P1")
    records = []
    for stage in dict.fromkeys((*FINAL, *PAIRS[pair])):
        if stage not in a or stage not in b:
            continue
        options: dict[str, Any] = {
            "pair": " vs ".join(pair), "stage": stage, "hypothesis": PAIRS[pair].get(stage, "exploratory"),
        }  # fmt: skip
        if stage in ("kprime", "z"):
            options["source"] = EXCHANGES["E1"]  # the core's own, which scpdsi() does not return
        edges = refimpl31.PDSI_EDGES if stage in refimpl31.INDEXES else None
        options_of = {6: {**options, "edges": list(refimpl31.PDSI_EDGES)}}
        units = [unit_measures(x, y, edges) for x, y in zip(a[stage], b[stage], strict=True)]
        records += [
            record(row, values, unit=division, options=options_of.get(row, options))
            for division, measured in zip(divisions, units, strict=True)
            for row, values in measured.items()
        ]
        records += summary_records(record, units, options)
    return records


def stage_effects(chains: Stages, divisions: Sequence[str]) -> dict[str, Any]:
    """The effect of each stage, pair of stages, and all three, on the class of the new core's months."""
    effects = {}
    for name in CHAINS[1:]:
        shares = class_shares(chains[f"chain_{name}"], chains["chain_none"])
        effects[name] = {
            **metrics.across_unit_summary(shares),
            "interval": share_interval(shares),
            "units": dict(zip(divisions, shares, strict=True)),
        }
    return effects


def compare(work: Path, divisions: Sequence[str], prereg_tag: str | None) -> None:
    if prereg_tag is None and list(divisions) != PILOT:
        raise SystemExit("without --prereg-tag, only division 0101 is compared (the pilot): pass --divisions 0101")
    started_at = _provenance.snapshot(ROOT)
    registration = _provenance.preregistration(repo=ROOT, tag=prereg_tag)
    if registration is not None and registration["commit"] != (commit := started_at.partition("+")[0]):
        raise SystemExit(
            f"{prereg_tag} is {registration['commit']}, this checkout is {commit}: the study runs at the tagged commit only"
        )
    results = work / RESULTS
    # metrics.json marks a complete set, so nothing of an earlier comparison may survive one that fails
    for name in ("metrics.json", "verdicts.json", "attribution.json", refimpl31.INPUT_MANIFEST):
        (results / name).unlink(missing_ok=True)
    require_library(None)  # H1 uses its class rule
    runs: Runs = {name: refimpl31.load_run(name, work, divisions) for name in (*PROGRAMS, *EXCHANGES.values())}
    if absent := [name for name, stages in runs.items() if stages is None and name != ORIGINAL]:
        raise SystemExit(f"run absent: {', '.join(absent)}")
    provenance = refimpl31.run_provenance(work, runs)
    environment = _provenance.environment(ROOT)
    if problems := run_problems(runs, provenance, environment, divisions, prereg_tag):
        raise SystemExit("these runs cannot be compared:\n  " + "\n  ".join(problems))
    if problems := stopping_problems(runs):
        raise SystemExit("the study stops:\n  " + "\n  ".join(problems))

    e1, e2 = (runs[name] for name in EXCHANGES.values())
    judged = verdicts(runs)
    # the library run has K' and the unscaled Z of the standard index; H3 is about those of the core
    runs[LIBRARY] = {**runs[LIBRARY], "kprime": e1["kprime"], "z": e1["z"]}
    records = [
        record
        for pair in PAIRS
        if runs[pair[0]] is not None and runs[pair[1]] is not None
        for record in pair_records(pair, runs[pair[0]], runs[pair[1]], divisions)
    ]
    attribution = {
        "note": "Effects of exchanged stages on the new core. No chain is the output of a program.",
        "measure": "share of months in another class than chain_none",
        "effects": {name: stage_effects(chains, divisions) for name, chains in (("E1", e1), ("E2", e2))},
    }
    unverified = dict.fromkeys((ORACLE, ORIGINAL), "unverified")
    manifest = {
        **refimpl31.input_manifest(divisions),
        **PROTOCOL_FIELDS,
        "effective_calibration_years": {
            **dict.fromkeys(provenance, PROTOCOL_FIELDS["configured_calibration_years"]),
            **unverified,
        },
        "arguments": {"command": "compare", "divisions": list(divisions), "prereg_tag": prereg_tag},
        "preregistration": registration,
        "compare": environment,
        "runs": provenance,
        "absent_runs": [name for name, stages in runs.items() if stages is None],
    }
    refimpl31._require_unchanged(started_at)  # every input has been read and hashed by now

    results.mkdir(parents=True, exist_ok=True)
    contract.write_json(results / refimpl31.INPUT_MANIFEST, manifest)
    contract.write_json(results / "attribution.json", metrics.jsonable(attribution))
    contract.write_json(
        results / "verdicts.json",
        metrics.jsonable(
            {
                "preregistration": registration,
                "divisions": len(divisions),
                "note": "Neighbouring divisions are correlated, so the bootstrap intervals understate uncertainty.",
                "hypotheses": judged,
            }
        ),
    )
    metrics.write_metrics(  # last: marks a complete set
        results / "metrics.json",
        {
            "schema_version": metrics.SCHEMA_VERSION,
            "protocol_version": metrics.PROTOCOL_VERSION,
            "study": "refimpl-49-scpdsi-attribution",
            "created": datetime.date.today().isoformat(),
            "harness": {key: environment[key] for key in ("git_commit", "git_dirty")},
            "preregistration": registration,
            "manifest_sha256": contract.sha256_file(results / refimpl31.INPUT_MANIFEST),
            "records": records,
        },
    )
    print(results)


def prereg_tag_argument(value: str) -> str:
    """A ``prereg/2018-N`` tag, rebuilt from its number so no option-like text reaches git."""
    match = re.fullmatch(r"prereg/2018-([1-9]\d*)", value, flags=re.ASCII)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected a tag like prereg/2018-1, not {value!r}")
    return f"prereg/2018-{int(match[1])}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("exchange", "compare"))
    parser.add_argument("--work", required=True, type=contract.path_arg)
    parser.add_argument("--exchange", choices=tuple(EXCHANGES))
    parser.add_argument("--divisions", help="comma-separated ids; default: all of divisions.json")
    parser.add_argument("--prereg-tag", type=prereg_tag_argument)
    arguments = parser.parse_args(argv)
    known = refimpl31.all_divisions()
    divisions = arguments.divisions.split(",") if arguments.divisions else known
    if unknown := sorted(set(divisions) - set(known)):
        parser.error(f"unknown divisions: {unknown}")
    if len(set(divisions)) != len(divisions):
        parser.error("a division is listed more than once")
    if arguments.command == "compare":
        compare(arguments.work, divisions, arguments.prereg_tag)
    elif arguments.exchange is None:
        parser.error("exchange needs --exchange E1 or E2")
    else:
        write_exchange(arguments.work, arguments.exchange, divisions)


if __name__ == "__main__":
    main()
