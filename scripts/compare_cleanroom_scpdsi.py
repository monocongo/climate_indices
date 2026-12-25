"""Compare the clean-room self-calibrating Palmer core with the committed scPDSI arrays (#1765).

The arrays in ``tests/fixture/palmer/`` are a baseline and not the truth: they come from a build of
the reference C++ (see ``provenance.json`` there). The script feeds the 344 climate divisions to the
new core, measures the differences, and then changes one choice at a time in a scratch copy of the
new core to attribute them. It is descriptive and changes nothing in the library.

Run: ``uv run python scripts/compare_cleanroom_scpdsi.py``
(writes ``docs/research/reference-papers/scpdsi-cleanroom-differences.json``).

It imports the previous self-calibrating modules, so it runs only at a commit that still has them;
``scpdsi-cleanroom-differences.md`` says how to find one. It exits with an error, writing nothing,
unless the pipeline with no change equals the new core exactly.
"""

from __future__ import annotations

import json
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from climate_indices.drought import _palmer_pdi, _palmer_selfcal, palmer, self_calibration

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixture" / "palmer"
OUTPUT = ROOT / "docs" / "research" / "reference-papers" / "scpdsi-cleanroom-differences.json"
START_YEAR, CALIBRATION_YEARS = 1895, (1931, 1990)
SPAN = slice((CALIBRATION_YEARS[0] - START_YEAR) * 12, (CALIBRATION_YEARS[1] - START_YEAR + 1) * 12)

THRESHOLD = "threshold 0.5 (OC-13 b)"
CARRY = "X2 carry with the wet intercept (D6)"
PASSES = "three rescaling passes (D7)"
PERCENTILE = "truncated order statistic (OC-23, row 24)"
FILTER = "1.25 filter on wet sums (OC-06, row 24)"
CANDIDATE = "opposite candidate kept at establishment (OC-21 case 4)"
ENDING = "spell continues when P_e is negative (OC-17, OC-33)"
RECORD_END = "undecided months at the end of the record report X3 (OC-20)"
CHOICES = (THRESHOLD, CARRY, PASSES, PERCENTILE, FILTER, CANDIDATE, ENDING, RECORD_END)
# Both paths use half the fitted slope here, so this is a sensitivity and not a difference between them.
FIXED_OFFSET = "sensitivity: offset fixed at 0.15 (OC-15 a, D5)"

Recursion = Callable[..., _palmer_selfcal.IndexSeries]


def scratch_recursion(choices: frozenset[str]) -> Recursion:
    """The new Step 10 with the previous path's rule substituted for each chosen line."""
    source = Path(_palmer_selfcal.__file__).read_text()
    edits = []
    if THRESHOLD in choices:
        edits += [
            ("if x1 >= 1.0 or x2 <= -1.0:", "if x1 >= 0.5 or x2 <= -0.5:"),
            ("own = x1s if x1 >= 1.0 else x2s", "own = x1s if x1 >= 0.5 else x2s"),
        ]
    if CARRY in choices:
        carry = "(p_wet / q_wet) / ((1.0 - p_dry) / q_dry + p_wet / q_wet)"
        edits += [("x2 = min(0.0, p_dry * x2 + q_dry * z)", f"x2 = min(0.0, {carry} * x2 + q_dry * z)")]
    if CANDIDATE in choices:
        reset = "x1 = x2 = 0.0  # OC-21 case 4"
        edits += [(reset, "x1, x2 = (0.0, x2) if own is x1s else (x1, 0.0)")]
    if ENDING in choices:
        edits += [("elif sign * w <= sign * required:", "elif w / required >= 1.0 - 1e-7:")]
    if RECORD_END in choices:
        edits += [("if x3 != 0.0:  # an ending period is open", "if True:")]
    if FIXED_OFFSET in choices:
        edits += [
            ("offset_dry = 0.5 * (1.0 - p_dry) / q_dry", "offset_dry = 0.15"),
            ("offset_wet = 0.5 * (1.0 - p_wet) / q_wet", "offset_wet = 0.15"),
        ]
    for old, new in edits:
        if source.count(old) != 1:
            raise SystemExit(f"the new core has changed; cannot substitute {old!r}")
        source = source.replace(old, new)
    module = types.ModuleType("scratch_selfcal")
    module.__dict__["__name__"] = _palmer_selfcal.__name__  # dataclasses look their module up by name
    exec(compile(source, "scratch_selfcal", "exec"), module.__dict__)  # noqa: S102
    recursion: Recursion = module.__dict__["index_from_anomalies"]
    return recursion


def duration_factors(z_first: np.ndarray, *, wet_filter: bool) -> _palmer_selfcal.DurationFactors:
    """Steps 4 to 9 of the new core, optionally with the previous path's filter on the wet sums."""
    window = z_first[SPAN]
    lengths = np.array(_palmer_selfcal._LENGTHS, dtype=float)
    sums = [np.lib.stride_tricks.sliding_window_view(window, n).sum(axis=1) for n in _palmer_selfcal._LENGTHS]
    driest = np.array([s.min() for s in sums])
    wettest = np.array([s.max() for s in sums])
    if wet_filter:
        wettest = np.array([self_calibration.extreme_z_sum(window, n, 1) for n in _palmer_selfcal._LENGTHS])
    dry = _palmer_selfcal._side_factors(lengths=lengths, extremes=driest, sign=-1.0)
    wet = _palmer_selfcal._side_factors(lengths=lengths, extremes=wettest, sign=1.0)
    if dry is None or wet is None:
        raise SystemExit("a division has degenerate duration factors")
    return _palmer_selfcal.DurationFactors(p_dry=dry[0], q_dry=dry[1], p_wet=wet[0], q_wet=wet[1])


def run(z_first: np.ndarray, choices: frozenset[str], recursion: Recursion) -> dict[str, np.ndarray]:
    """The whole calibration from the first-pass anomaly, with the chosen changes."""
    factors = duration_factors(z_first, wet_filter=FILTER in choices)
    z = z_first
    result = recursion(z, duration_factors=factors)
    for _ in range(3 if PASSES in choices else 1):
        window = result.x[SPAN]
        if PERCENTILE in choices:
            low, high = (self_calibration.nan_safe_percentile(window, f) for f in (0.02, 0.98))
        else:
            low, high = (_palmer_selfcal._percentile(ordered=np.sort(window), fraction=f) for f in (0.02, 0.98))
        z = z * np.where(z < 0.0, -4.0 / low, 4.0 / high)
        result = recursion(z, duration_factors=factors)
    return series(result, z) | {"scdurfact": line(factors)}


def series(result: Any, z: np.ndarray) -> dict[str, np.ndarray]:
    """The four public series, PHDI and PMDI derived as the standard Palmer path derives them."""
    return {
        "scpdsi": result.x,
        "scphdi": np.where(result.x3 == 0.0, result.x, result.x3),
        "scpmdi": _palmer_pdi._case(result.probability, result.x1, result.x2, result.x3),
        "sczindex": z,
    }


def line(factors: _palmer_selfcal.DurationFactors) -> np.ndarray:
    """(wetm, wetb, drym, dryb) as ``scpdsi()`` reports them: m = (1 - p) / q, b = p / q."""
    p_dry, q_dry, p_wet, q_wet = factors
    return np.array([(1 - p_wet) / q_wet, p_wet / q_wet, (1 - p_dry) / q_dry, p_dry / q_dry])


def difference(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    """Size of the differences between two stacked arrays."""
    size = np.abs(new - old)
    return {
        "median": float(np.median(size)),
        "p95": float(np.percentile(size, 95)),
        "max": float(size.max()),
        "share_above_0.5": float((size > 0.5).mean()),
    }


def index_difference(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    """``difference`` plus the changes that a reader of an index sees."""
    codes = [_palmer_selfcal._classify(values).astype(int) for values in (new, old)]
    return difference(new, old) | {
        "class_changed": float((codes[0] != codes[1]).mean()),
        "class_changed_by_2_or_more": float((np.abs(codes[0] - codes[1]) >= 2).mean()),
        "sign_changed": float((new * old < 0).mean()),
        "correlation": float(np.corrcoef(new.ravel(), old.ravel())[0, 1]),
    }


def extremes(x: np.ndarray) -> dict[str, float]:
    """Time spent in the extreme classes inside the calibration interval, over the divisions."""
    window = x[:, SPAN]
    dry, wet = (window <= -4.0).mean(axis=1), (window >= 4.0).mean(axis=1)
    return {
        "mean_share_extreme_dry": float(dry.mean()),
        "mean_share_extreme_wet": float(wet.mean()),
        "divisions_dry_share_1_to_3_percent": float(((dry >= 0.01) & (dry <= 0.03)).mean()),
        "largest_dry_share_whole_record": float((x <= -4.0).mean(axis=1).max()),
        "divisions_dry_share_above_5_percent_whole_record": int(((x <= -4.0).mean(axis=1) > 0.05).sum()),
        "smallest_value": float(x.min()),
        "largest_value": float(x.max()),
    }


def first_pass(division: str, awc: float) -> tuple[np.ndarray, _palmer_selfcal.SelfCalibratedPalmer]:
    """The first-pass anomaly and the new core's result, from the library's own water balance."""
    precips, pet = (np.load(FIXTURE / division / f"{name}.npy") for name in ("precips", "pet"))
    prepared, _ = palmer._prepare_palmer_data(precips, pet, awc, START_YEAR, *CALIBRATION_YEARS, None, palmer._logger)
    prepared.ak = np.ones_like(prepared.ak)
    departures = palmer._calc_raw_zindex(prepared).reshape(-1)
    means = {
        name: getattr(prepared, field)[:, 0] / prepared.n_calb_years
        for name, field in (
            ("mean_pet", "petsum"),
            ("mean_recharge", "rsum"),
            ("mean_runoff", "rosum"),
            ("mean_precip", "psum"),
            ("mean_loss", "tlsum"),
        )
    }
    result = _palmer_selfcal.self_calibrated_palmer(
        departures, start_month=1, calibration=(SPAN.start, SPAN.stop - 1), **means
    )
    return departures * np.tile(result.k_prime, precips.size // 12), result


def main() -> None:
    awcs = json.loads((FIXTURE.parent / "palmer_awc.json").read_text())
    divisions = sorted(p.name for p in FIXTURE.iterdir() if p.is_dir())
    names = ("scpdsi", "scphdi", "scpmdi", "sczindex", "scdurfact")
    old = {name: np.stack([np.load(FIXTURE / d / f"{name}.npy") for d in divisions]) for name in names}
    prepared = [first_pass(d, awcs[d]) for d in divisions]

    variants = {"no change": frozenset[str]()}
    variants |= {choice: frozenset({choice}) for choice in CHOICES}
    variants |= {f"all except: {choice}": frozenset(CHOICES) - {choice} for choice in CHOICES}
    variants["all"] = frozenset(CHOICES)
    variants[FIXED_OFFSET] = frozenset({FIXED_OFFSET})
    outputs = {}
    for label, choices in variants.items():
        recursion = scratch_recursion(choices)
        rows = [run(z_first, choices, recursion) for z_first, _ in prepared]
        outputs[label] = {name: np.stack([row[name] for row in rows]) for name in names}

    new = outputs["no change"]
    core = np.stack([result.x for _, result in prepared])
    if not np.array_equal(new["scpdsi"], core):
        raise SystemExit("the pipeline with no change does not reproduce the new core")

    indices = names[:3]
    gap = np.abs(core - old["scpdsi"])
    report = {
        "divisions": len(divisions),
        "months": int(core.size),
        "status_flags": sorted({str(int(result.status)) for _, result in prepared}),
        "new_against_baseline": {name: index_difference(new[name], old[name]) for name in indices}
        | {name: difference(new[name], old[name]) for name in names[3:]},
        "scpdsi_by_baseline_sign": {
            side: difference(core[months], old["scpdsi"][months])
            for side, months in (("dry", old["scpdsi"] < 0.0), ("wet", old["scpdsi"] > 0.0))
        },
        "scpdsi_differences_above_2": {
            "share_of_months": float((gap > 2.0).mean()),
            "of_these_scphdi_within_1": float((np.abs(new["scphdi"] - old["scphdi"])[gap > 2.0] <= 1.0).mean()),
        },
        "divisions_by_median_difference": {
            "above_0.1": int((np.median(gap, axis=1) > 0.1).sum()),
            "above_0.5": int((np.median(gap, axis=1) > 0.5).sum()),
            "above_1.0": int((np.median(gap, axis=1) > 1.0).sum()),
        },
        "divisions_with_different_duration_factors": int(
            (np.abs(new["scdurfact"] - old["scdurfact"]) > 1e-3).any(axis=1).sum()
        ),
        "extremes": {"new": extremes(new["scpdsi"]), "baseline": extremes(old["scpdsi"])},
        "one_choice_changed": {
            label: {
                "moves_scpdsi_by": index_difference(result["scpdsi"], new["scpdsi"]),
                "left_against_baseline": index_difference(result["scpdsi"], old["scpdsi"]),
                "scdurfact_left_against_baseline": difference(result["scdurfact"], old["scdurfact"]),
            }
            for label, result in outputs.items()
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
