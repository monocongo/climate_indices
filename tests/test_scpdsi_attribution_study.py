"""Offline tests of the REFIMPL-49 study code (issue 2018).

No comparator is downloaded or run, and no test compares the output of two programs: H1 to H7 are tested on
made-up arrays.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from climate_indices.drought import palmer

ROOT = Path(__file__).parent.parent
STUDY = ROOT / "intercomparison/studies/refimpl-49-scpdsi-attribution/study.py"
_spec = importlib.util.spec_from_file_location("refimpl49_study", STUDY)
assert _spec is not None
assert _spec.loader is not None
study = importlib.util.module_from_spec(_spec)
sys.modules["refimpl49_study"] = study
_spec.loader.exec_module(study)

UNITS, STEPS = 10, 1000
DECIMALS = {"pdsi": 4, "dur": 4}
HALF_UNIT = 5e-5  # of the fourth decimal

Runs = dict[str, Any]


# --- the chains ---------------------------------------------------------------------------------


def test_the_chain_of_the_new_core_is_the_public_function(
    palmer_division_inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(palmer, "_native", None)
    precips, pet, awc = palmer_division_inputs["0101"]
    expected, _, _, _, params = palmer.scpdsi(precips, pet, awc, 1895, 1931, 1990)
    new, stages, _ = study.new_core(precips, pet, awc)
    chains = study.run_chains(new, new)
    assert list(chains) == [f"chain_{name}" for name in study.CHAINS]
    for name, x in chains.items():
        np.testing.assert_array_equal(x, expected, err_msg=name)
    assert params is not None
    assert stages["dur"].tolist() == [params[key] for key in ("wetm", "wetb", "drym", "dryb")]
    # H3 needs K' and the Z of the first pass: the standard index has the same two, before its own K factors
    standard = study.refimpl31.library_stages(precips, pet, awc, "scpdsi")
    for stage in ("kprime", "z"):
        np.testing.assert_allclose(stages[stage], standard[stage], rtol=1e-12, atol=1e-12, err_msg=stage)


def test_each_chain_takes_the_named_stages_from_the_other_program() -> None:
    def program(name: str) -> Any:
        factors = study.Factors(mb=(name,), pq=(name,))
        return study.Program(
            factors=factors,
            rescale=lambda fitted, recurse: (name, recurse("z")),
            recurse=lambda fitted, z: (name, fitted.mb[0]),
        )

    chains = study.run_chains(program("new"), program("other"))
    for name in study.CHAINS:
        taken = {stage: "other" if stage in name else "new" for stage in "FCR"}
        assert chains[f"chain_{name}"] == (taken["C"], (taken["R"], taken["F"]))


def test_duration_factors_keep_the_form_they_were_fitted_in() -> None:
    fitted = (0.1, 2.0, 0.2, 3.0)
    factors = study.factors_from_mb(*fitted)
    assert factors.mb == fitted
    assert factors.pq == (3.0 / 3.2, 1 / 3.2, 2.0 / 2.1, 1 / 2.1)  # p_dry, q_dry, p_wet, q_wet
    back = study.factors_from_pq(*factors.pq)
    assert back.pq == factors.pq
    np.testing.assert_allclose(back.mb, fitted, rtol=1e-12)


def _symmetric_z(size: float) -> np.ndarray:
    """A series whose 2nd and 98th percentiles over the calibration period are -size and size."""
    return size * np.where(np.arange(1536) % 2 == 0, 1.0, -1.0)


@pytest.mark.parametrize(
    ("size", "gain", "calls"),
    [
        (3.96, 1.0, 2),  # the score is already below 0.1: nothing is rescaled
        (0.01, 2.0**7, 9),  # the ratio is held at 2 in each of the 7 updates of 8 passes
        (4000.0, 0.5**7, 9),  # and at 0.5
        (1.0, 4.0 * 0.25 ** (1 / 128), 9),  # inside the limits, the square root halves the distance in log space
    ],
)
def test_the_restated_loop_of_scpdsi_tools_on_a_linear_recursion(size: float, gain: float, calls: int) -> None:
    seen: list[np.ndarray] = []

    def recurse(z: np.ndarray) -> np.ndarray:
        seen.append(z)
        return z

    z = _symmetric_z(size)
    np.testing.assert_allclose(study.damped_rescaling(z, None, recurse), gain * z, rtol=1e-12)
    assert len(seen) == calls


def test_the_restated_loop_rescales_each_side_by_its_own_ratio() -> None:
    dry, wet = np.arange(1536) % 2 == 0, np.arange(1536) % 2 == 1
    # the wet side is at 4 from the start; the sixth update brings the dry side within 0.1 of -4
    expected = np.where(wet, 4.0, -4.0 * 0.25 ** (1 / 64))
    x = study.damped_rescaling(np.where(dry, -1.0, 4.0), None, lambda series: series)
    np.testing.assert_allclose(x, expected, rtol=1e-12)


def test_the_restated_loop_keeps_the_best_series() -> None:
    sizes = iter([2.0, 3.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # the second pass has the best score
    seen: list[np.ndarray] = []

    def recurse(z: np.ndarray) -> np.ndarray:
        seen.append(z)
        return _symmetric_z(next(sizes, 0.0))

    study.damped_rescaling(_symmetric_z(1.0), None, recurse)
    assert len(seen) == 9
    np.testing.assert_array_equal(seen[-1], seen[1])


def test_the_restated_loop_reads_the_2nd_and_98th_percentiles_of_the_calibration_period() -> None:
    z = np.zeros(1536)
    ranks = np.linspace(-1.0, 1.0, 720)
    z[study.CALIBRATION] = 4.0 * np.sign(ranks) * np.abs(ranks / 0.96) ** 9  # -4 and 4 at exactly those two
    np.testing.assert_array_equal(study.damped_rescaling(z, None, lambda series: series), z)


def test_the_restated_loop_stops_without_a_dry_and_a_wet_percentile() -> None:
    z = np.ones(1536)
    np.testing.assert_array_equal(study.damped_rescaling(z, None, lambda series: series), z)


def test_scpdsi_tools_falls_back_to_the_national_factors() -> None:
    def fit(z: np.ndarray, sign: int, longest: int) -> tuple[float, float] | None:
        assert (z.size, longest) == (720, 48)
        return None if sign > 0 else (0.2, 3.0)

    def recursion(z: np.ndarray, wet: tuple[float, float], dry: tuple[float, float]) -> tuple[np.ndarray, None, None]:
        return z * (wet[1] - dry[1]), None, None

    tools = SimpleNamespace(PALMER_P=0.9, PALMER_Q=0.5, _duration_factors=fit, _recursion=recursion)
    program = study.tools_program(tools, np.ones(1536))
    assert program.factors.mb == pytest.approx((0.2, 1.8, 0.2, 3.0))
    assert program.recurse(program.factors, np.ones(3)) == pytest.approx([-1.2] * 3)


def test_the_earlier_path_makes_three_passes_and_one_for_h7(
    palmer_division_inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The helpers exist at dde6000c only. These stand-ins are linear, and each pass doubles the series."""
    shares: list[float] = []
    helpers = SimpleNamespace(
        WET_SIGN=1, DRY_SIGN=-1, nan_safe_percentile=lambda x, share: shares.append(share) or (share, x.size)
    )

    def double(z: np.ndarray, dry: tuple[float, int], wet: tuple[float, int]) -> np.ndarray:
        assert (dry, wet) == ((0.02, 720), (0.98, 720))
        return 2.0 * z

    monkeypatch.setattr("climate_indices.drought.self_calibration", helpers, raising=False)
    stand_ins = {
        "_scpdsi_duration_factors": lambda z, sign: (0.1, 2.0) if sign > 0 else (0.2, 3.0),
        "_rescale_scpdsi_zindex": double,
        "_wells_recursion": lambda z, factors: (z, None, None),
        "DurationFactors": SimpleNamespace(from_fitted=lambda *mb: mb),
    }
    for name, value in stand_ins.items():
        monkeypatch.setattr(palmer, name, value, raising=False)
    monkeypatch.setattr(study, "earlier_z", lambda prepared: np.zeros(1536))
    awc = palmer_division_inputs["0101"][2]
    stages = study.division_stages("E2", "0101", awc, None)
    assert stages["dur_other"].tolist() == [0.1, 2.0, 0.2, 3.0]
    np.testing.assert_array_equal(stages["chain_one_pass"], 2.0 * stages["z"])
    np.testing.assert_array_equal(stages["chain_FCR"], 8.0 * stages["z"])


def test_a_failing_division_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*arguments: object) -> None:
        raise ValueError("no fit")

    monkeypatch.setattr(study, "new_core", fail)
    with pytest.raises(ValueError, match="no fit") as caught:
        study.division_stages("E2", "0101", 6.0, None)
    assert caught.value.__notes__ == ["division 0101"]


def test_a_division_that_cannot_be_calibrated_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def without_passes(*arguments: object, **options: object) -> SimpleNamespace:
        return SimpleNamespace(status="no fit")

    monkeypatch.setattr("climate_indices.drought._palmer_selfcal.self_calibrated_palmer", without_passes)
    with pytest.raises(ValueError, match="cannot calibrate this division: 'no fit'") as caught:
        study.division_stages("E2", "0101", 6.0, None)
    assert caught.value.__notes__ == ["division 0101"]


def test_the_earlier_path_scales_z_by_its_own_k_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    for name in ("_calc_zindex_factors", "_calc_scpdsi_k_factors"):
        monkeypatch.setattr(palmer, name, lambda prepared, name=name: calls.append(name), raising=False)
    monkeypatch.setattr(
        palmer, "_calc_raw_zindex", lambda prepared: calls.append("z") or np.arange(24.0).reshape(2, 12, 1)
    )
    assert study.earlier_z(None).tolist() == list(range(24))
    assert calls == ["_calc_zindex_factors", "_calc_scpdsi_k_factors", "z"]


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_month_that_is_not_finite_stops_an_exchange(
    palmer_division_inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    chains = {"chain_F": np.array([0.0, value]), "chain_R": np.zeros(2)}
    monkeypatch.setattr(study, "tools_program", lambda tools, z: SimpleNamespace(factors=SimpleNamespace(mb=(1.0,))))
    monkeypatch.setattr(study, "run_chains", lambda new, other: chains)
    with pytest.raises(SystemExit, match=r"division 0101: \['chain_F'\] are not finite"):
        study.division_stages("E1", "0101", palmer_division_inputs["0101"][2], None)


@pytest.mark.parametrize("exchange", ["E1", "E2"])
def test_an_exchange_records_what_made_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exchange: str) -> None:
    head = study._provenance.snapshot(ROOT).partition("+")[0]
    kernels = object()
    monkeypatch.setattr(palmer, "_native", kernels)
    monkeypatch.setattr(study, "require_library", lambda commit: commit or head)
    monkeypatch.setattr(study, "load_tools", lambda work: "tools")
    monkeypatch.setattr(study, "require_tools", lambda work: work)
    seen: list[tuple[Any, ...]] = []

    def stages(exchange: str, division: str, awc: float, tools: Any) -> dict[str, np.ndarray]:
        seen.append((exchange, division, awc, tools, palmer._native))
        return {"z": np.full(3, float(division))}

    monkeypatch.setattr(study, "division_stages", stages)
    arguments = ["exchange", "--work", str(tmp_path), "--exchange", exchange]
    study.main([*arguments, "--divisions", "0102,0101,0103"])
    awc = json.loads((ROOT / "tests/fixture/palmer_awc.json").read_text())
    tools = "tools" if exchange == "E1" else None
    assert seen == [(exchange, division, awc[division], tools, None) for division in ("0102", "0101", "0103")]
    assert palmer._native is kernels

    run = tmp_path / study.EXCHANGES[exchange]
    record = json.loads((run / "provenance.json").read_text())
    assert (record["git_commit"], record["exchange"], record["seed"]) == (head, exchange, 2018)
    registered = {
        "protocol_version": "1.1.0", "seed": 2018, "configured_calibration_years": [1931, 1990],
        "output_bound": None, "zero_handling": "not applicable",
    }  # fmt: skip
    assert record.items() >= registered.items()
    assert record["period_label"]["labels"] == list(range(1, 13))
    assert record["library_commit"] == (head if exchange == "E1" else study.EARLIER_COMMIT)
    assert record.get("upstream_commit") == (study.KTRIPA_COMMIT if exchange == "E1" else None)
    loaded = study.refimpl31.load_run(study.EXCHANGES[exchange], tmp_path, ["0101", "0102"])
    assert loaded["z"][:, 0].tolist() == [101.0, 102.0]  # each row still belongs to its division

    def fail(*arguments: object) -> None:
        raise ValueError("no fit")

    with monkeypatch.context() as context:
        context.setattr(study, "division_stages", fail)
        with pytest.raises(ValueError, match="no fit"):
            study.main(arguments)
    assert not (run / "provenance.json").exists()  # so the arrays of the earlier run are not read
    assert palmer._native is kernels


@pytest.mark.parametrize(
    ("exchange", "checkout"), [("E1", "require_tools"), ("E1", "require_library"), ("E2", "require_library")]
)
def test_a_checkout_that_changes_during_an_exchange_leaves_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exchange: str, checkout: str
) -> None:
    asked = tmp_path if checkout == "require_tools" else {"E1": None, "E2": study.EARLIER_COMMIT}[exchange]

    def refuse(*arguments: object) -> None:
        raise SystemExit(f"the checkout changed: {arguments[0]}")

    def stages(*arguments: object) -> dict[str, np.ndarray]:
        monkeypatch.setattr(study, checkout, refuse)  # the checks before the first division have passed
        return {"z": np.zeros(3)}

    monkeypatch.setattr(study, "require_library", lambda commit: commit or "head")
    monkeypatch.setattr(study, "load_tools", lambda work: None)
    monkeypatch.setattr(study, "require_tools", lambda work: work)
    monkeypatch.setattr(study, "division_stages", stages)
    with pytest.raises(SystemExit, match=re.escape(f"the checkout changed: {asked}")):
        study.write_exchange(tmp_path, exchange, ["0101"])
    assert list((tmp_path / study.EXCHANGES[exchange]).iterdir()) == []


def test_an_exchange_runs_on_every_division_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[Any] = []
    monkeypatch.setattr(study, "write_exchange", lambda *arguments: ran.append(arguments))
    study.main(["exchange", "--work", str(tmp_path), "--exchange", "E2"])
    assert ran == [(tmp_path.resolve(), "E2", study.refimpl31.all_divisions())]
    for divisions in ("0101,0101", "9999"):
        with pytest.raises(SystemExit):
            study.main(["exchange", "--work", str(tmp_path), "--exchange", "E2", "--divisions", divisions])
    assert len(ran) == 1


# --- the hypotheses, on made-up arrays ------------------------------------------------------------


def _changed(counts: list[int]) -> np.ndarray:
    """Zeros, with the first ``counts[i]`` months of division ``i`` in the next wet class."""
    x = np.zeros((len(counts), STEPS))
    for row, count in zip(x, counts, strict=True):
        row[:count] = 0.75
    return x


def _final(pdsi: np.ndarray) -> dict[str, np.ndarray]:
    z = np.tile(np.linspace(-5.0, 5.0, STEPS), (UNITS, 1))
    dur = np.tile([0.1, 2.0, 0.2, 3.0], (UNITS, 1))
    return {"pdsi": pdsi, "phdi": pdsi, "pmdi": pdsi, "z_final": z, "dur": dur}


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> Runs:
    """Made-up runs on which every hypothesis passes and no check stops the study."""
    monkeypatch.setattr(study, "PRINTED_DECIMALS", dict(DECIMALS))
    quiet = np.zeros((UNITS, STEPS))
    oracle = _changed([231] * 8 + [230] * 2)  # 2,308 of 10,000 months: the 23.08% of the record
    z = np.tile(np.linspace(-3.0, 3.0, STEPS), (UNITS, 1))
    kprime = np.ones((UNITS, 12))
    share = {"F": 300, "C": 100, "R": 50}
    one_pass = _changed([200] * UNITS)
    singles = {f"chain_{stage}": _changed([count] * UNITS) for stage, count in share.items()}
    pairs = {f"chain_{pair}": quiet for pair in ("FC", "FR", "CR")}
    shared = {"z": z, "kprime": kprime, "chain_none": quiet, **singles, **pairs}
    made_up = {
        study.LIBRARY: _final(quiet),
        study.NATIVE: _final(quiet),
        "wells-oracle": _final(oracle),
        "ktripa": {**_final(quiet), "z": z, "kprime": kprime},
        "exchange-E1": {**shared, "chain_FCR": quiet},
        "exchange-E2": {**shared, "chain_FCR": oracle, "chain_one_pass": one_pass, "z_earlier": z},
        "wells-original": {"pdsi": one_pass, "dur": _final(quiet)["dur"]},
    }
    # each run gets its own arrays, so a test can change one of them
    return {name: {stage: values.copy() for stage, values in stages.items()} for name, stages in made_up.items()}


def _verdicts(runs: Runs) -> dict[str, str]:
    return {name: result["verdict"] for name, result in study.verdicts(runs).items()}


def test_made_up_runs_that_meet_every_criterion(runs: Runs) -> None:
    assert _verdicts(runs) == dict.fromkeys(("H1", "H2", "H3", "H4", "H5", "H6", "H7"), "pass")
    assert study.stopping_problems(runs) == []


def _replace(run: str, stage: str, value: np.ndarray) -> Callable[[Runs], None]:
    return lambda runs: runs[run].update({stage: value})


def _add(run: str, stage: str, amount: float, column: int = 0) -> Callable[[Runs], None]:
    """Move one value of one division: a criterion holds in every division or it fails."""

    def change(runs: Runs) -> None:
        runs[run][stage][UNITS - 1, column] += amount

    return change


@pytest.mark.parametrize(
    ("hypothesis", "change", "verdict"),
    [
        ("H1", _replace("wells-oracle", "pdsi", _changed([231] * 9 + [234])), "pass"),  # 23.13%, the limit
        ("H1", _replace("wells-oracle", "pdsi", _changed([231] * 9 + [235])), "fail"),  # 23.14%
        ("H1", _replace("wells-oracle", "pdsi", _changed([230] * 10)), "fail"),  # 23.00%
        # 0.5 is wet by the symmetric rule of the record, and near normal by the rule of every other measure
        ("H1", _replace("wells-oracle", "pdsi", _changed([231] * 8 + [230] * 2) / 1.5), "pass"),
        ("H2", _add("library-native/scpdsi", "pmdi", 1e-6), "pass"),
        ("H2", _add("library-native/scpdsi", "pmdi", 1.1e-6), "fail"),
        ("H2", _add("library-native/scpdsi", "phdi", 1.1e-6), "fail"),
        ("H2", _add("library-native/scpdsi", "z_final", 1.1e-6), "fail"),
        ("H3", _add("ktripa", "kprime", 0.9e-6), "pass"),
        ("H3", _add("ktripa", "kprime", 1.1e-6), "fail"),
        ("H3", _add("ktripa", "z", 1.1e-6), "fail"),
        ("H4", _replace("ktripa", "pdsi", _changed([231] * 8 + [230] * 2)), "fail"),
        ("H4", _replace("ktripa", "pdsi", _changed([231] * 5 + [0] * 5)), "fail"),  # the interval holds 0
        ("H4", _replace("ktripa", "pdsi", np.full((UNITS, STEPS), 3.5)), "fail"),  # exactly as far from both
        ("H5", _replace("exchange-E1", "chain_C", _changed([300] * UNITS)), "fail"),  # a tie is not larger
        ("H5", _replace("exchange-E1", "chain_R", _changed([400] * UNITS)), "fail"),
        ("H5", _replace("exchange-E1", "chain_F", _changed([100] * 4 + [200] * 6)), "fail"),  # the interval starts at 0
        ("H5", _replace("exchange-E1", "chain_C", _changed([400] * 5 + [100] * 5)), "fail"),  # the interval holds 0
        ("H6", _add("wells-original", "dur", HALF_UNIT * (1 - 1e-6), column=1), "pass"),
        ("H6", _add("wells-original", "dur", 1.1 * HALF_UNIT, column=1), "fail"),
        ("H6", _add("wells-original", "dur", 1.1 * HALF_UNIT, column=2), "not decided"),
        ("H7", _add("wells-original", "pdsi", HALF_UNIT, column=STEPS - 1), "pass"),
        ("H7", _add("wells-original", "pdsi", 1.1 * HALF_UNIT, column=STEPS - 1), "fail"),
    ],
)
def test_each_criterion_at_its_limit(runs: Runs, hypothesis: str, change: Callable[[Runs], None], verdict: str) -> None:
    change(runs)
    assert _verdicts(runs)[hypothesis] == verdict


@pytest.mark.parametrize(
    ("run", "stage", "failing"),
    [
        ("library-python/scpdsi", "pdsi", {"H1", "H2", "H4"}),
        ("wells-oracle", "pdsi", {"H1", "H4"}),
        ("ktripa", "z", {"H3"}),
        ("ktripa", "pdsi", {"H4"}),
        ("exchange-E1", "chain_F", {"H5"}),
        ("exchange-E1", "chain_C", {"H5"}),
        ("exchange-E1", "chain_R", {"H5"}),
        ("wells-original", "pdsi", {"H7"}),
    ],
)
def test_a_missing_month_in_one_series_fails_the_row(runs: Runs, run: str, stage: str, failing: set[str]) -> None:
    runs[run][stage][0, 0] = np.nan
    assert {name for name, verdict in _verdicts(runs).items() if verdict == "fail"} == failing


def test_the_original_program_is_not_run_without_its_output(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    factors = runs["wells-original"].pop("dur")
    assert _verdicts(runs)["H6"] == "not run"
    assert _verdicts(runs)["H7"] == "pass"
    runs["wells-original"]["dur"] = factors
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {})
    assert {_verdicts(runs)[name] for name in ("H6", "H7")} == {"not run"}
    runs["wells-original"] = None
    monkeypatch.setattr(study, "PRINTED_DECIMALS", dict(DECIMALS))
    assert {_verdicts(runs)[name] for name in ("H6", "H7")} == {"not run"}


def test_the_tolerance_has_a_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {"pdsi": 2, "dur": 7})
    assert study.printed_tolerance("pdsi") == pytest.approx(0.005)
    assert study.printed_tolerance("dur") == 1e-6


def test_h5_needs_the_larger_median_and_the_interval(runs: Runs) -> None:
    fitted = [10 * i for i in range(1, UNITS + 1)]
    # F is larger than C in nine divisions of ten, but the tenth moves the median of C above that of F
    runs["exchange-E1"]["chain_F"] = _changed(fitted)
    runs["exchange-E1"]["chain_C"] = _changed([200, *(count - 5 for count in fitted[1:])])
    runs["exchange-E1"]["chain_R"] = _changed([0] * UNITS)
    result = study.verdicts(runs)["H5"]
    assert result["interval_F_minus_C"][0] > 0
    assert result["medians"]["F"] < result["medians"]["C"]
    assert result["verdict"] == "fail"


def test_h4_and_h5_use_the_registered_bootstrap(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, int]] = []

    def interval(values: np.ndarray, **options: int) -> tuple[float, float]:
        calls.append(options)
        return 0.0, 0.0

    # the options are checked, not the interval: on few units another seed or key gives the same one
    monkeypatch.setattr(study.metrics, "median_interval", interval)
    study.verdicts(runs)
    assert calls == [{"seed": 2018, "row": 6}] * 3


# --- what stops the study ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (_add("exchange-E1", "chain_none", 1.1e-6), "E1: every stage from the new core"),
        (_add("exchange-E1", "chain_FCR", 1.1e-6), "E1: every stage from scpdsi-tools"),
        (_add("ktripa", "z", 1.1e-6), "E1: unscaled Z"),
        (_add("exchange-E2", "chain_none", 1e-12), "E2: every stage from the new core"),  # an exact check
        (_add("exchange-E2", "chain_FCR", 5.1e-5), "E2: every stage from the earlier path"),
        (_add("exchange-E2", "z_earlier", 1.1e-6), "E2: unscaled Z"),
        (_add("exchange-E2", "z", 1.1e-6), "E2: unscaled Z"),
    ],
)
def test_a_chain_that_does_not_reproduce_its_program_stops_the_study(
    runs: Runs, change: Callable[[Runs], None], named: str
) -> None:
    change(runs)
    (problem,) = study.stopping_problems(runs)
    assert problem.startswith(named)
    assert f"1 of {UNITS} divisions" in problem


def test_the_earlier_path_may_differ_from_its_stored_arrays_by_their_precision(runs: Runs) -> None:
    _add("exchange-E2", "chain_FCR", 4.9e-5)(runs)
    assert study.stopping_problems(runs) == []


def test_decimals_that_differ_from_the_registered_ones_are_refused(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    stages = runs["wells-original"]
    record = {
        "decimals_pdsi": "4", "decimals_dur": "4", "archive_sha256": study.ARCHIVE_SHA256, "source_sha256": "a" * 64,
    }  # fmt: skip
    problems = partial(study.original_problems, stages)
    assert problems(record) == []
    assert "3 decimals of pdsi" in problems({**record, "decimals_pdsi": "3"})[0]
    assert "3 decimals of dur" in problems({**record, "decimals_dur": "3"})[0]
    assert study.original_problems({"dur": stages["dur"]}, record) == ["wells-original: holds no pdsi"]
    assert "archive" in problems({**record, "archive_sha256": "0" * 64})[0]
    for source in (None, "", "a" * 63):
        assert "source_sha256" in problems({**record, "source_sha256": source})[0]
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {"pdsi": 4})
    assert problems(record) == ["wells-original: PRINTED_DECIMALS fixes no tolerance for dur"]
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {})
    for held in (stages, {"z_final": stages["pdsi"]}):  # a stage without a tolerance of its own is refused too
        (problem,) = study.original_problems(held, record)
        assert "PRINTED_DECIMALS is empty" in problem


def test_only_the_pilot_division_is_compared_without_a_tag(tmp_path: Path) -> None:
    for divisions in (["0102"], ["0101", "0102"], study.refimpl31.all_divisions()):
        with pytest.raises(SystemExit, match="only division 0101"):
            study.compare(tmp_path, divisions, None)
    assert list(tmp_path.iterdir()) == []


def test_an_exchange_needs_the_library_it_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert study.require_library(None) == study._provenance.snapshot(ROOT).partition("+")[0]
    earlier = study.EARLIER_COMMIT
    for found in ("0" * 40, f"{earlier}+dirty"):
        monkeypatch.setattr(study._provenance, "snapshot", lambda repo, found=found: found)
        with pytest.raises(SystemExit, match=earlier):
            study.require_library(earlier)
    monkeypatch.setattr(study._provenance, "snapshot", lambda repo: earlier)
    assert study.require_library(earlier) == earlier
    monkeypatch.setattr(study, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="not from this checkout"):
        study.require_library(None)


def test_scpdsi_tools_must_be_the_pinned_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match=study.KTRIPA_COMMIT):
        study.load_tools(tmp_path)
    (tmp_path / "ktripa/upstream/.git").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "scpdsi_tools", None)  # so that the stand-in is removed afterwards
    (tmp_path / "ktripa/upstream/scpdsi_tools.py").write_text("PALMER_P = 0.897\n")
    for found in (f"{study.KTRIPA_COMMIT}+dirty", "0" * 40):
        monkeypatch.setattr(study._provenance, "snapshot", lambda repo, found=found: found)
        with pytest.raises(SystemExit, match=study.KTRIPA_COMMIT):
            study.load_tools(tmp_path)
    monkeypatch.setattr(study._provenance, "snapshot", lambda repo: study.KTRIPA_COMMIT)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    assert study.load_tools(tmp_path).PALMER_P == 0.897
    assert {path.name for path in (tmp_path / "ktripa/upstream").iterdir()} == {".git", "scpdsi_tools.py"}


def test_only_a_tag_of_this_study_is_accepted() -> None:
    assert study.prereg_tag_argument("prereg/2018-1") == "prereg/2018-1"
    for value in ("prereg/1633-1", "prereg/2018-0", "--output=x", "prereg/2018-1\n"):
        with pytest.raises(study.argparse.ArgumentTypeError):
            study.prereg_tag_argument(value)


# --- the comparison, on made-up runs ----------------------------------------------------------------


@pytest.fixture
def one_division(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> Runs:
    """``compare`` reads the first division of the made-up runs instead of a work directory."""
    head = study._provenance.snapshot(ROOT).partition("+")[0]
    record = {"git_commit": head, "git_dirty": False}
    provenance = {
        "library-python": {**record, "backend": "python"},
        "library-native": {**record, "backend": "native"},
        "ktripa": {**record, "upstream_commit": study.KTRIPA_COMMIT},
        "exchange-E1": {**record, "exchange": "E1", "library_commit": head, "upstream_commit": study.KTRIPA_COMMIT},
        "exchange-E2": {**record, "exchange": "E2", "library_commit": study.EARLIER_COMMIT},
        "wells-original": {
            **record,
            "decimals_pdsi": "4",
            "decimals_dur": "4",
            "archive_sha256": study.ARCHIVE_SHA256,
            "source_sha256": "a" * 64,
        },
    }
    first = {name: {stage: values[:1] for stage, values in stages.items()} for name, stages in runs.items()}
    monkeypatch.setattr(study.refimpl31, "load_run", lambda name, work, divisions: first.get(name))
    monkeypatch.setattr(study.refimpl31, "run_provenance", lambda work, runs: provenance)
    return {"runs": first, "provenance": provenance}


def test_a_comparison_writes_its_four_files_and_prints_only_where(
    tmp_path: Path, one_division: Runs, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("jsonschema")
    study.compare(tmp_path, ["0101"], None)
    results = tmp_path / "results-refimpl-49"  # REFIMPL-31 writes to results
    assert capsys.readouterr().out == f"{results}\n"
    assert {path.name for path in results.iterdir()} == {
        "attribution.json", "inputs.json", "metrics.json", "verdicts.json",
    }  # fmt: skip
    documents = {path.stem: json.loads(path.read_text()) for path in results.iterdir()}
    assert list(documents["verdicts"]["hypotheses"]) == ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]
    assert documents["verdicts"]["preregistration"] is None
    assert set(documents["attribution"]["effects"]) == {"E1", "E2"}
    effects = documents["attribution"]["effects"]["E1"]
    assert {name: effect["median"] for name, effect in effects.items()} == {
        "F": 0.3, "C": 0.1, "R": 0.05, "FC": 0.0, "FR": 0.0, "CR": 0.0, "FCR": 0.0,
    }  # fmt: skip
    earlier = documents["attribution"]["effects"]["E2"]
    assert (earlier["F"]["median"], earlier["FCR"]["median"]) == (0.3, 0.231)
    assert "chain" not in (results / "metrics.json").read_text()  # never reported as output of a program
    assert documents["inputs"]["seed"] == 2018
    assert documents["inputs"]["arguments"] == {"command": "compare", "divisions": ["0101"], "prereg_tag": None}
    assert "tests/fixture/palmer/0101/scdurfact.npy" in documents["inputs"]["inputs"]
    effective = documents["inputs"]["effective_calibration_years"]
    assert (effective["ktripa"], effective["wells-oracle"]) == ([1931, 1990], "unverified")
    assert documents["verdicts"]["divisions"] == 1
    assert documents["metrics"]["study"] == "refimpl-49-scpdsi-attribution"
    assert documents["metrics"]["manifest_sha256"] == study.contract.sha256_file(results / "inputs.json")
    records = study.metrics.read_metrics(results / "metrics.json")["records"]
    (bias,) = (
        record["values"]["bias"]
        for record in records
        if (record["row"], record["unit"], record["options"]["stage"]) == (4, "0101", "pdsi")
        and record["options"]["pair"] == "library-python/scpdsi vs wells-oracle"
    )
    assert bias == pytest.approx(-0.75 * 0.231)  # the first run of the pair minus the second
    assert {record["row"] for record in records} == {4, 5, 6, 9, 16, 17}
    assert {record["options"]["seed"] for record in records if record["row"] == 17} == {2018}
    labels = {record["options"]["hypothesis"] for record in records}
    assert labels == {"H1", "H2", "H3", "H4", "H6", "exploratory"}
    assert len({record["options"]["pair"] for record in records}) == 10  # every pair of the five whole-program runs
    captured = {record["options"]["stage"] for record in records if record["options"].get("source") == "exchange-E1"}
    assert captured == {"kprime", "z"}


def test_the_records_of_a_pair_name_their_division_and_their_row(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    keys: list[tuple[int, int]] = []
    monkeypatch.setattr(study.metrics, "median_interval", lambda values, seed, row: keys.append((seed, row)) or (0, 0))
    divisions = [f"d{unit}" for unit in range(UNITS)]
    library, oracle = runs["library-python/scpdsi"], runs["wells-oracle"]
    oracle["pdsi"] = _changed(list(range(UNITS)))
    oracle["pdsi"][0, 0] = -0.75  # the only change that touches a drought class
    records = study.pair_records(("library-python/scpdsi", "wells-oracle"), library, oracle, divisions)
    pdsi = [record for record in records if record["options"]["stage"] == "pdsi"]
    shares = {record["unit"]: record["values"] for record in pdsi if record["row"] == 6}
    assert {unit: values["share"] for unit, values in shares.items()} == {
        "d0": 0.001, **{f"d{unit}": unit / STEPS for unit in range(1, UNITS)},
    }  # fmt: skip
    assert (shares["d0"]["share_touching_drought"], shares["d1"]["share_touching_drought"]) == (1.0, 0.0)
    summaries = [record["options"] for record in pdsi if record["row"] == 17]
    assert {(options["of_row"], options["scalar"]) for options in summaries} == {
        *((4, key) for key in ("bias", "mae", "rmse", "r", "max_abs")),
        (5, "d"), (6, "share"), (6, "share_touching_drought"), (9, "value"),
    }  # fmt: skip
    intervals = [record["options"]["of_row"] for record in records if record["row"] == 17]
    assert keys == [(2018, row) for row in intervals]  # the bootstrap is keyed on the summarized row


def test_a_checkout_that_changes_during_the_comparison_writes_nothing(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = study.verdicts

    def verdicts(runs: Runs) -> Any:
        monkeypatch.setattr(study._provenance, "snapshot", lambda repo: "moved")
        return judge(runs)

    monkeypatch.setattr(study, "verdicts", verdicts)
    with pytest.raises(SystemExit, match="the checkout changed during the comparison"):
        study.compare(tmp_path, ["0101"], None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("directory", "field", "value"),
    [
        ("library-python", "backend", "native"),
        ("library-native", "backend", "python"),
        ("ktripa", "upstream_commit", "0" * 40),
        ("exchange-E1", "exchange", "E2"),
        ("exchange-E1", "upstream_commit", "0" * 40),
        ("exchange-E2", "exchange", "E1"),
        ("exchange-E2", "library_commit", "0" * 40),
    ],
)
def test_a_run_of_another_program_is_refused(
    tmp_path: Path, one_division: Runs, directory: str, field: str, value: str
) -> None:
    one_division["provenance"][directory][field] = value
    with pytest.raises(SystemExit, match=f"{directory}: recorded {field} is '{value}'"):
        study.compare(tmp_path, ["0101"], None)
    assert list(tmp_path.iterdir()) == []


def test_a_stopped_or_unidentified_comparison_writes_nothing(tmp_path: Path, one_division: Runs) -> None:
    record = one_division["provenance"]["exchange-E2"]
    record["library_commit"] = "0" * 40
    with pytest.raises(SystemExit, match="exchange-E2"):
        study.compare(tmp_path, ["0101"], None)
    record["library_commit"] = study.EARLIER_COMMIT
    stages = one_division["runs"]["exchange-E1"]
    stages["chain_FCR"] = stages["chain_FCR"] + 1.0
    with pytest.raises(SystemExit, match="the study stops"):
        study.compare(tmp_path, ["0101"], None)
    del one_division["runs"]["ktripa"]
    with pytest.raises(SystemExit, match="ktripa"):
        study.compare(tmp_path, ["0101"], None)
    assert list(tmp_path.iterdir()) == []


def test_the_pilot_refuses_a_run_of_another_commit(tmp_path: Path, one_division: Runs) -> None:
    one_division["provenance"]["ktripa"]["git_commit"] = "0" * 40
    with pytest.raises(SystemExit, match=f"ktripa: made at {'0' * 40}"):
        study.compare(tmp_path, ["0101"], None)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_comparison_leaves_no_earlier_result(tmp_path: Path, one_division: Runs) -> None:
    pytest.importorskip("jsonschema")
    study.compare(tmp_path, ["0101"], None)
    results = tmp_path / study.RESULTS
    for divisions, tag in ((["0102"], None), (["0101"], "prereg/2018-99")):  # a mistyped command deletes nothing
        with pytest.raises(SystemExit):
            study.compare(tmp_path, divisions, tag)
        assert len(list(results.iterdir())) == 4
    stages = one_division["runs"]["exchange-E1"]
    stages["chain_FCR"] = stages["chain_FCR"] + 1.0
    with pytest.raises(SystemExit, match="the study stops"):
        study.compare(tmp_path, ["0101"], None)
    assert list(results.iterdir()) == []


def test_a_library_of_another_checkout_leaves_no_earlier_result(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("jsonschema")
    study.compare(tmp_path, ["0101"], None)
    monkeypatch.setattr("climate_indices.__file__", str(tmp_path / "other/src/climate_indices/__init__.py"))
    with pytest.raises(SystemExit, match="not from this checkout"):
        study.compare(tmp_path, ["0101"], None)
    assert list((tmp_path / study.RESULTS).iterdir()) == []


def _tagged(monkeypatch: pytest.MonkeyPatch, tag: str) -> dict[str, str]:
    """Neither the state of this checkout nor the number of divisions is under test."""
    registration = {"tag": tag, "commit": study._provenance.snapshot(ROOT).partition("+")[0]}
    environment = study._provenance.environment
    monkeypatch.setattr(study._provenance, "preregistration", lambda repo, tag: registration)
    monkeypatch.setattr(study._provenance, "environment", lambda repo: {**environment(repo), "git_dirty": False})
    monkeypatch.setattr(study.refimpl31, "all_divisions", lambda: ["0101"])
    return registration


def _without_the_original(one_division: Runs) -> None:
    for runs in one_division.values():
        runs.pop("wells-original")


def test_the_second_registration_needs_the_original_program(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tagged(monkeypatch, "prereg/2018-2")
    _without_the_original(one_division)
    with pytest.raises(SystemExit, match="run absent: wells-original"):
        study.compare(tmp_path, ["0101"], "prereg/2018-2")
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {})  # the tag needs the program, whatever the constant holds
    with pytest.raises(SystemExit, match="run absent: wells-original") as caught:
        study.compare(tmp_path, ["0101"], "prereg/2018-2")
    assert "fixes no tolerance for pdsi" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_the_first_registration_refuses_the_original_program(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tagged(monkeypatch, "prereg/2018-1")
    with pytest.raises(SystemExit, match="does not register H6 and H7"):
        study.compare(tmp_path, ["0101"], "prereg/2018-1")
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {})
    with pytest.raises(SystemExit, match="PRINTED_DECIMALS is empty"):
        study.compare(tmp_path, ["0101"], "prereg/2018-1")
    assert list(tmp_path.iterdir()) == []


def test_a_tagged_comparison_runs_at_the_tagged_commit_only(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("jsonschema")
    registration = _tagged(monkeypatch, "prereg/2018-2")
    study.compare(tmp_path, ["0101"], "prereg/2018-2")
    registration["commit"] = "b" * 40  # an ancestor: the tag is found, but this checkout is a later commit
    with pytest.raises(SystemExit, match=f"prereg/2018-2 is {'b' * 40}, .* the tagged commit only"):
        study.compare(tmp_path, ["0101"], "prereg/2018-2")
    assert len(list((tmp_path / study.RESULTS).iterdir())) == 4  # the results of the tagged commit stay


def test_a_tagged_comparison_needs_a_clean_checkout_and_clean_runs(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    population = study.refimpl31.all_divisions
    _tagged(monkeypatch, "prereg/2018-1")
    monkeypatch.setattr(study, "PRINTED_DECIMALS", {})
    _without_the_original(one_division)
    with monkeypatch.context() as context:
        context.setattr(study.refimpl31, "all_divisions", population)
        with pytest.raises(SystemExit, match="compared 1 divisions; the registration needs each of the 344"):
            study.compare(tmp_path, ["0101"], "prereg/2018-1")
    one_division["provenance"]["exchange-E2"]["git_dirty"] = True
    with pytest.raises(SystemExit, match="exchange-E2: made from a modified working tree"):
        study.compare(tmp_path, ["0101"], "prereg/2018-1")
    one_division["provenance"]["exchange-E2"]["git_dirty"] = False
    environment = study._provenance.environment
    monkeypatch.setattr(study._provenance, "environment", lambda repo: {**environment(repo), "git_dirty": True})
    with pytest.raises(SystemExit, match="comparing from a modified working tree"):
        study.compare(tmp_path, ["0101"], "prereg/2018-1")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("tag", ["prereg/2018-1", "prereg/2018-2"])
def test_a_tagged_comparison_records_the_registration(
    tmp_path: Path, one_division: Runs, monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    pytest.importorskip("jsonschema")
    registration = _tagged(monkeypatch, tag)
    first = tag == "prereg/2018-1"
    if first:
        monkeypatch.setattr(study, "PRINTED_DECIMALS", {})
        _without_the_original(one_division)
    study.compare(tmp_path, ["0101"], tag)
    results = tmp_path / study.RESULTS
    assert study.metrics.read_metrics(results / "metrics.json")["preregistration"] == registration
    written = json.loads((results / "verdicts.json").read_text())
    assert written["preregistration"] == registration
    not_run = {name for name, result in written["hypotheses"].items() if result["verdict"] == "not run"}
    assert not_run == ({"H6", "H7"} if first else set())
    manifest = json.loads((results / "inputs.json").read_text())
    assert manifest["absent_runs"] == (["wells-original"] if first else [])
    if first:
        assert "no tolerance is registered" in written["hypotheses"]["H7"]["reason"]
