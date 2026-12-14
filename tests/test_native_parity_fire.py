"""Parity of the Rust fire kernels with the Python reference implementations.

Each test computes the same result twice through the public ``climate_indices.fire``
API: once with ``climate_indices.fire._native._native`` replaced by a recorder
around the Rust extension, and once with it set to None, which runs the
pure-Python recurrences. The recorder proves the first run reached the Rust
kernels, so the comparison is never Python against Python. The contract is
``rtol = atol = 1e-10`` with matching NaN positions, and — for the recurrence
tests — an identical returned state.

Native dispatch also requires NumPy floating-point errors to be ignored, as in
``compute._native_float64``, so every run here is wrapped in ``np.errstate``.
Skipped when the extension is not built (``uv run maturin develop --release``),
unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1`` is set, as in CI's native legs.
"""

from __future__ import annotations

import csv
import itertools
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from climate_indices import fire
from climate_indices._recurrence import _raise_non_finite
from climate_indices.exceptions import InvalidArgumentError
from climate_indices.fire import _native as fire_native
from tests import conftest

native = conftest.import_native()

_FIXTURE_DIR = Path(__file__).parent / "fixture" / "cffwis_vwp1985"
_KBDI_FIXTURE = Path(__file__).parent / "fixture" / "kbdi_ghcn" / "fresno_1991_2020.csv"
# the reference record names the DMC column "dmc", the kernel is "duff_moisture_code"
_KERNEL_BY_COMPONENT = {"ffmc": "ffmc", "dmc": "duff_moisture_code", "dc": "drought_code"}


def _rust_and_python(monkeypatch: pytest.MonkeyPatch, run: Callable[[], Any]) -> tuple[Any, Any, set[str]]:
    return conftest.rust_and_python(monkeypatch, fire_native, run)


_assert_parity = conftest.assert_native_parity


def _cffwis_fixture() -> dict[str, np.ndarray]:
    """The NRCan reference record of tests/test_fire_cffwis_reference.py."""
    with (_FIXTURE_DIR / "reference.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def _kbdi_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The GHCN daily record of tests/test_fire_kbdi_reference.py."""
    with _KBDI_FIXTURE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    precipitation = np.array([float(row["precipitation_mm"]) for row in rows])
    temperature = np.array([float(row["maximum_temperature_c"]) for row in rows])
    kbdi = np.array([float(row["kbdi_mm"]) for row in rows])
    return precipitation, temperature, kbdi


def _with_gaps(values: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """A copy with NaN on a fraction of its days, which the gap policy reads as missing."""
    gappy = values.copy()
    rng = np.random.default_rng(seed)
    gappy[rng.random(gappy.shape) < fraction] = np.nan
    return gappy


def _cffwis_run(columns: dict[str, np.ndarray], **kwargs: Any) -> Callable[[], Any]:
    return partial(
        fire.cffwis,
        columns["temperature_celsius"],
        columns["relative_humidity_percent"],
        columns["wind_speed_kmh"] / 3.6,
        columns["precipitation_mm"],
        columns["latitude"][0],
        columns["month"].astype(int),
        **kwargs,
    )


# The moisture codes: the NRCan reference record.


@pytest.mark.parametrize("component", ["ffmc", "dmc", "dc"])
def test_moisture_code_reference_record(monkeypatch, component: str) -> None:
    columns = _cffwis_fixture()
    temperature = columns["temperature_celsius"]
    humidity = columns["relative_humidity_percent"]
    precipitation = columns["precipitation_mm"]
    latitude = columns["latitude"][0]
    months = columns["month"].astype(int)
    if component == "ffmc":
        run = partial(
            fire.ffmc,
            temperature,
            humidity,
            columns["wind_speed_kmh"] / 3.6,
            precipitation,
            return_state=True,
        )
    elif component == "dmc":
        run = partial(
            fire.duff_moisture_code, temperature, humidity, precipitation, latitude, months, return_state=True
        )
    else:
        run = partial(fire.drought_code, temperature, precipitation, latitude, months, return_state=True)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {_KERNEL_BY_COMPONENT[component]}
    _assert_parity(rust, python)
    # the fixture's own reference column, at the committed CSV round-trip bound
    np.testing.assert_allclose(np.asarray(rust.values).ravel(), columns[component], atol=1e-9, equal_nan=True)


def test_moisture_codes_over_a_spatial_block(monkeypatch) -> None:
    """Four latitude bands at once, so the day-length tables are indexed per cell."""
    columns = _cffwis_fixture()
    latitude = np.array([55.0, 20.0, 0.0, -40.0])
    temperature = np.repeat(columns["temperature_celsius"][:, None], latitude.size, axis=1)
    precipitation = np.repeat(columns["precipitation_mm"][:, None], latitude.size, axis=1)
    months = np.repeat(columns["month"][:, None].astype(int), latitude.size, axis=1)

    def run() -> tuple[Any, Any]:
        return (
            fire.duff_moisture_code(temperature, 40.0, precipitation, latitude, months, return_state=True),
            fire.drought_code(temperature, precipitation, latitude, months, return_state=True),
        )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"duff_moisture_code", "drought_code"}
    _assert_parity(rust, python)


def test_moisture_codes_with_missing_days(monkeypatch) -> None:
    """Bridged gaps: one short gap resumes the cell, a long one poisons it."""
    columns = _cffwis_fixture()
    temperature = _with_gaps(columns["temperature_celsius"], 0.2, seed=1)
    precipitation = columns["precipitation_mm"]
    latitude = columns["latitude"][0]
    months = columns["month"].astype(int)

    def run() -> tuple[Any, Any]:
        return (
            fire.duff_moisture_code(
                temperature,
                40.0,
                precipitation,
                latitude,
                months,
                nan_policy="bridge",
                max_gap_days=2,
                return_state=True,
            ),
            fire.drought_code(
                temperature,
                precipitation,
                latitude,
                months,
                nan_policy="bridge",
                max_gap_days=2,
                return_state=True,
            ),
        )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"duff_moisture_code", "drought_code"}
    _assert_parity(rust, python)


def test_moisture_codes_with_propagated_gaps(monkeypatch) -> None:
    """The default policy poisons a cell at its first missing day, on both paths."""
    columns = _cffwis_fixture()
    temperature = _with_gaps(columns["temperature_celsius"], 0.2, seed=5)
    precipitation = _with_gaps(columns["precipitation_mm"], 0.1, seed=6)
    kbdi_precipitation, kbdi_temperature, _ = _kbdi_fixture()
    kbdi_precipitation = _with_gaps(kbdi_precipitation[:500], 0.05, seed=7)
    kbdi_temperature = _with_gaps(kbdi_temperature[:500], 0.05, seed=8)

    def run() -> tuple[Any, Any, Any]:
        return (
            fire.ffmc(
                temperature,
                columns["relative_humidity_percent"],
                columns["wind_speed_kmh"] / 3.6,
                precipitation,
                return_state=True,
            ),
            fire.drought_code(
                temperature,
                precipitation,
                columns["latitude"][0],
                columns["month"].astype(int),
                return_state=True,
            ),
            fire.kbdi(kbdi_precipitation, kbdi_temperature, 300.0, return_state=True),
        )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"ffmc", "drought_code", "kbdi"}
    _assert_parity(rust, python)
    # a poisoned cell stops advancing, so the runs are NaN from their first gap on
    assert np.isnan(np.asarray(rust[0].values)).any()
    assert np.isnan(np.asarray(rust[2].values)).any()


def test_multi_season_run_with_overwintering(monkeypatch) -> None:
    """Two seasons chained through the overwinter equation and non-default seeds."""
    columns = _cffwis_fixture()
    days = columns["month"].size
    temperature = np.repeat(columns["temperature_celsius"][:, None], 2, axis=1)
    precipitation = np.repeat(columns["precipitation_mm"][:, None], 2, axis=1)
    latitude = np.array([55.0, 55.0])
    months = np.repeat(columns["month"][:, None].astype(int), 2, axis=1)
    first_season = np.zeros(days, dtype=bool)
    first_season[: days // 2] = True
    second_season = np.zeros(days, dtype=bool)
    second_season[days // 2 + 4 :] = True

    def run() -> tuple[Any, Any, Any]:
        autumn = fire.drought_code(
            temperature,
            precipitation,
            latitude,
            months,
            in_season=first_season,
            return_state=True,
        )
        assert autumn.state is not None
        spring_seed = fire.overwinter_drought_code(np.asarray(autumn.state.dc), np.array([120.0, 400.0]))
        next_season = fire.drought_code(
            temperature,
            precipitation,
            latitude,
            months,
            in_season=second_season,
            initial_dc=spring_seed,
            return_state=True,
        )
        return autumn, next_season, spring_seed

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"drought_code", "overwinter_dc"}
    _assert_parity(rust, python)
    # the fully recharged cell starts the second season at the published seed
    assert rust[2][1] == 15.0


def test_drought_code_seasonal_carry(monkeypatch) -> None:
    """The ADR-0010 shutdown half: off-season days carry the code instead of a gap NaN."""
    columns = _cffwis_fixture()
    in_season = np.zeros(columns["month"].size, dtype=bool)
    in_season[:20] = True
    in_season[38:] = True
    run = partial(
        fire.drought_code,
        columns["temperature_celsius"],
        columns["precipitation_mm"],
        columns["latitude"][0],
        columns["month"].astype(int),
        in_season=in_season,
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"drought_code"}
    _assert_parity(rust, python)
    # the off-season days carry the code rather than recording a gap
    assert np.isfinite(np.asarray(rust.values)).all()


def test_moisture_code_is_run_with_a_seasonal_mask_kept_by_the_kernel(monkeypatch) -> None:
    """A masked run and an unmasked one differ only where the mask says so."""
    columns = _cffwis_fixture()
    in_season = np.ones(columns["month"].size, dtype=bool)
    in_season[10:20] = False
    arguments = (
        columns["temperature_celsius"],
        columns["precipitation_mm"],
        columns["latitude"][0],
        columns["month"].astype(int),
    )
    rust, python, calls = _rust_and_python(
        monkeypatch, partial(fire.drought_code, *arguments, in_season=in_season, return_state=True)
    )
    assert calls == {"drought_code"}
    _assert_parity(rust, python)
    # within the off-season the code is carried, not advanced
    values = np.asarray(rust.values).ravel()
    assert len(set(values[10:20])) == 1
    assert values[10] == values[9]


def _spatial_drought_code_run(columns: dict[str, np.ndarray], in_season: np.ndarray) -> Callable[[], Any]:
    """A drought-code run over a (time, 2, 3) block with one shared month series."""
    latitude = np.array([[55.0, 20.0, 0.0], [-10.0, -25.0, -40.0]])
    spatial = (columns["month"].size, *latitude.shape)
    return partial(
        fire.drought_code,
        np.broadcast_to(columns["temperature_celsius"][:, None, None], spatial).copy(),
        np.broadcast_to(columns["precipitation_mm"][:, None, None], spatial).copy(),
        latitude,
        columns["month"].astype(int),
        in_season=in_season,
        return_state=True,
    )


def test_broadcast_calendar_inputs_reach_the_kernel_as_views(monkeypatch) -> None:
    """A shared month series and season mask cross as broadcast views, not full-size copies."""
    columns = _cffwis_fixture()
    in_season = np.ones(columns["month"].size, dtype=bool)
    in_season[10:20] = False
    recorder = conftest.NativeRecorder(native)
    run = _spatial_drought_code_run(columns, in_season)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(fire_native, "_native", recorder)
        rust = run()
        monkeypatch.setattr(fire_native, "_native", None)
        python = run()
    assert recorder.calls == {"drought_code"}
    _assert_parity(rust, python)
    arguments = recorder.arguments["drought_code"]
    assert arguments["months"].strides[1] == 0
    assert arguments["in_season"].strides[1] == 0


def test_a_layout_whose_cells_cannot_be_viewed_as_one_axis_keeps_the_python_path(monkeypatch) -> None:
    """Reshaping a sliced season mask would copy it, so the recurrence stays in Python."""
    columns = _cffwis_fixture()
    wide = np.ones((columns["month"].size, 2, 5), dtype=bool)
    wide[10:20] = False
    run = _spatial_drought_code_run(columns, wide[:, :, :3])

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == set()
    _assert_parity(rust, python)


def test_moisture_code_resumes_from_a_returned_state(monkeypatch) -> None:
    """A state returned by one run seeds the next, on both paths."""
    columns = _cffwis_fixture()
    arguments = (
        columns["temperature_celsius"],
        columns["precipitation_mm"],
        columns["latitude"][0],
        columns["month"].astype(int),
    )

    def run() -> tuple[Any, Any]:
        first = fire.drought_code(*arguments, return_state=True)
        assert first.state is not None
        second = fire.drought_code(*arguments, initial_state=first.state, return_state=True)
        return first, second

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"drought_code"}
    _assert_parity(rust, python)


def test_moisture_code_resumes_from_a_split_run(monkeypatch) -> None:
    """Two halves chained through the returned state, the second resumed poisoned."""
    columns = _cffwis_fixture()
    half = columns["month"].size // 2
    temperature = columns["temperature_celsius"].copy()
    # the last day of the first half is missing, so the resumed state is poisoned
    temperature[half - 1] = np.nan
    precipitation = columns["precipitation_mm"]
    latitude = columns["latitude"][0]
    months = columns["month"].astype(int)

    def run() -> tuple[Any, Any]:
        first = fire.duff_moisture_code(
            temperature[:half], 40.0, precipitation[:half], latitude, months[:half], return_state=True
        )
        assert first.state is not None
        second = fire.duff_moisture_code(
            temperature[half:],
            40.0,
            precipitation[half:],
            latitude,
            months[half:],
            initial_state=first.state,
            return_state=True,
        )
        return first, second

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"duff_moisture_code"}
    _assert_parity(rust, python)
    # a poisoned state stays poisoned, so the second half never recovers
    assert np.isnan(np.asarray(rust[1].values)).all()


def test_moisture_code_spin_up(monkeypatch) -> None:
    columns = _cffwis_fixture()
    run = partial(
        fire.ffmc,
        columns["temperature_celsius"],
        columns["relative_humidity_percent"],
        columns["wind_speed_kmh"] / 3.6,
        columns["precipitation_mm"],
        spin_up=10,
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"ffmc"}
    _assert_parity(rust, python)
    assert np.asarray(rust.values).shape[0] == columns["month"].size - 10


# KBDI: the committed GHCN daily record.


def test_kbdi_reference_record(monkeypatch) -> None:
    """The committed record, with the climatology derived inside ``fire.kbdi``."""
    precipitation, temperature, reference = _kbdi_fixture()
    run = partial(fire.kbdi, precipitation, temperature, return_state=True)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)
    # the same tolerance tests/test_fire_kbdi_reference.py holds the Python path to
    tolerance = json.loads((_KBDI_FIXTURE.parent / "provenance.json").read_text())["validation_tolerance"]
    np.testing.assert_allclose(
        np.asarray(rust.values).ravel(),
        reference,
        rtol=tolerance["regression_rtol"],
        atol=tolerance["regression_atol_mm"],
    )


def test_kbdi_with_missing_days_and_spatial_blocks(monkeypatch) -> None:
    precipitation, temperature, _ = _kbdi_fixture()
    precipitation = np.repeat(precipitation[:, None], 3, axis=1)
    temperature = np.repeat(temperature[:, None], 3, axis=1)
    precipitation[:, 1] = _with_gaps(precipitation[:, 1], 0.3, seed=2)
    temperature[:, 2] = _with_gaps(temperature[:, 2], 0.15, seed=3)
    run = partial(
        fire.kbdi,
        precipitation,
        temperature,
        np.array([250.0, 300.0, 350.0]),
        nan_policy="bridge",
        max_gap_days=5,
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)


def test_kbdi_over_complete_input_across_lanes_and_tiles(monkeypatch) -> None:
    """Complete input takes the reordered fast path (ADR-0025) and stays within the contract.

    300 cells cover a full 256-cell tile, whole 8-cell lane groups, and a partial one.
    """
    rng = np.random.default_rng(20261027)
    days, cells = 800, 300
    rain_day = rng.random((days, cells)) < 0.3
    precipitation = np.where(rain_day, rng.gamma(0.8, 12.0, (days, cells)), 0.0)
    temperature = 22.0 + 10.0 * rng.standard_normal((days, cells))
    run = partial(
        fire.kbdi,
        precipitation,
        temperature,
        rng.uniform(200.0, 2500.0, cells),
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)


def test_kbdi_se38_figure1_with_its_published_initial_value(monkeypatch) -> None:
    """The published SE-38 example, seeded with its previous-day KBDI in inches."""
    fixture = Path(__file__).parent / "fixture" / "kbdi_se38_figure1" / "figure1.csv"
    with fixture.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    precipitation = np.array([float(row["precipitation_in"]) for row in rows])
    temperature = np.array([float(row["maximum_temperature_f"]) for row in rows])
    published = np.array([float(row["published_kbdi_hundredths_in"]) for row in rows])
    run = partial(
        fire.kbdi,
        precipitation,
        temperature,
        50.0,
        units="imperial",
        initial_kbdi=164.0,
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)
    # the same tolerance tests/test_fire_kbdi_reference.py holds the Python path to
    tolerance = json.loads((fixture.parent / "provenance.json").read_text())["validation_tolerance"]
    np.testing.assert_allclose(
        np.asarray(rust.values),
        published,
        atol=tolerance["figure1_continuous_equation_atol_hundredths_in"],
    )


def test_kbdi_imperial_units(monkeypatch) -> None:
    """The imperial path converts to metric before the recurrence and back after."""
    precipitation, temperature, _ = _kbdi_fixture()
    run = partial(
        fire.kbdi,
        precipitation[:365] / 25.4,
        temperature[:365] * 9.0 / 5.0 + 32.0,
        12.0,
        units="imperial",
        return_state=True,
    )

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)


def test_kbdi_resumes_from_a_returned_state(monkeypatch) -> None:
    precipitation, temperature, _ = _kbdi_fixture()
    precipitation = precipitation[:400]
    temperature = temperature[:400]

    def run() -> tuple[Any, Any]:
        first = fire.kbdi(precipitation, temperature, 300.0, return_state=True)
        assert first.state is not None
        second = fire.kbdi(precipitation, temperature, 300.0, initial_state=first.state, return_state=True)
        return first, second

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"kbdi"}
    _assert_parity(rust, python)


# The behavior indices and the overwinter start-up Drought Code.

_BEHAVIOR_COMPONENTS = ("isi", "bui", "fwi", "dsr")
_ALL_COMPONENTS = ("ffmc", "dmc", "dc", "isi", "bui", "fwi", "dsr")


def test_behavior_indices_reference_record(monkeypatch) -> None:
    """The NRCan record's derived columns, through the orchestrator on the Rust path."""
    columns = _cffwis_fixture()
    run = _cffwis_run(columns, outputs=_BEHAVIOR_COMPONENTS, return_state=True)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {
        "ffmc",
        "duff_moisture_code",
        "drought_code",
        "initial_spread_index",
        "buildup_index",
        "fwi",
        "daily_severity_rating",
    }
    _assert_parity(rust, python)
    # the fixture's own reference columns, at the committed CSV round-trip bound
    for name in _BEHAVIOR_COMPONENTS:
        np.testing.assert_allclose(np.asarray(getattr(rust, name)).ravel(), columns[name], atol=1e-9, equal_nan=True)


def test_default_policy_orchestrator_and_public_derivatives_use_different_backends(monkeypatch) -> None:
    """Default reporting keeps the orchestrator in Python, but public wrappers can use Rust."""
    columns = _cffwis_fixture()
    recorder = conftest.NativeRecorder(native)
    monkeypatch.setattr(fire_native, "_native", recorder)
    with np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"):
        result = _cffwis_run(columns)()
        assert recorder.calls == set()
        isi = fire.initial_spread_index(result.ffmc, columns["wind_speed_kmh"] / 3.6)
        bui = fire.buildup_index(result.dmc, result.dc)
        fwi = fire.cffwis_fwi(isi, bui)
        dsr = fire.daily_severity_rating(fwi)
    assert recorder.calls == {"initial_spread_index", "buildup_index", "fwi", "daily_severity_rating"}
    for name, expected in zip(_BEHAVIOR_COMPONENTS, (isi, bui, fwi, dsr), strict=True):
        # AVX-512 NumPy power and scalar Rust powf need only meet ADR-0017's 1e-10 bound.
        _assert_parity(getattr(result, name), expected)


def test_behavior_index_boundaries_reach_the_kernels(monkeypatch) -> None:
    """The exact-zero, threshold, and NaN branches match on both paths.

    The private helpers are the seam the orchestrator reads, so they take the
    raw (unmasked) values the boundary cases need.
    """
    from climate_indices.fire import _cffwis_behavior as behavior

    # DMC = DC = 0, DMC = 0 with DC > 0, NaN, and negative inputs
    ffmc = np.array([85.0, 0.0, 101.0, np.nan, -1.0])
    wind = np.array([20.0, 0.0, 10.0, 10.0, 10.0])
    dmc = np.array([0.0, 0.0, 34.0, np.nan, -1.0])
    dc = np.array([0.0, 50.0, 100.0, 100.0, 100.0])

    def run() -> tuple[Any, Any, Any, Any]:
        isi = behavior._initial_spread_index(ffmc, wind)
        bui = behavior._buildup_index(dmc, dc)
        fwi = behavior._cffwis_fwi(isi, bui)
        return isi, bui, fwi, behavior._daily_severity_rating(fwi)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"initial_spread_index", "buildup_index", "fwi", "daily_severity_rating"}
    _assert_parity(rust, python)
    # the exact-zero branches and the NaN positions survive the kernels
    assert rust[1][0] == 0.0
    assert rust[1][1] == 0.0
    assert np.isnan(rust[0][3])
    assert np.isnan(rust[1][3])
    assert np.isnan(rust[2][3])


def test_fwi_threshold_and_initial_branches_reach_the_kernel(monkeypatch) -> None:
    """BUI at 80 on both sides and an initial of exactly one match on both paths."""
    from climate_indices.fire import _cffwis_behavior as behavior

    # ISI 5 with BUI 0 makes the initial exactly one, the unchanged branch
    isi = np.array([5.0, 10.0, np.nan, -1.0])
    bui = np.array([0.0, 80.0 - 1e-9, 100.0, 0.0])
    run = partial(behavior._cffwis_fwi, isi, bui)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"fwi"}
    _assert_parity(rust, python)
    assert rust[0] == 1.0
    assert rust[1] > 1.0
    assert np.isfinite(rust[1])
    assert np.isnan(rust[2])
    assert rust[3] == -0.2


def test_behavior_indices_with_a_transposed_layout_keep_the_python_path(monkeypatch) -> None:
    """A layout that cannot be viewed as (n, 1) without a copy leaves the expression in Python."""
    from climate_indices.fire import _cffwis_behavior as behavior

    ffmc = np.arange(12.0).reshape(3, 4).T
    wind = np.arange(12.0).reshape(3, 4).T
    run = partial(behavior._initial_spread_index, ffmc, wind)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == set()
    _assert_parity(rust, python)


def test_public_buildup_index_with_broadcast_operands_keeps_the_python_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Public broadcasting can produce layouts that require copies to flatten."""
    run = partial(fire.buildup_index, np.arange(4.0)[:, None], np.arange(3.0)[None, :])

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == set()
    _assert_parity(rust, python)


@pytest.mark.parametrize(
    "outputs",
    [combo for size in range(1, len(_ALL_COMPONENTS) + 1) for combo in itertools.combinations(_ALL_COMPONENTS, size)],
    ids=lambda outputs: "+".join(outputs),
)
def test_cffwis_returns_identical_outputs_for_every_subset(monkeypatch, outputs) -> None:
    """Every outputs subset selects the same components on both backends."""
    columns = _cffwis_fixture()
    run = _cffwis_run(columns, outputs=outputs, return_state=True)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    # the three moisture codes always run; a derived kernel runs only for a selection that reads it
    derived = {
        "initial_spread_index": {"isi", "fwi", "dsr"},
        "buildup_index": {"bui", "fwi", "dsr"},
        "fwi": {"fwi", "dsr"},
        "daily_severity_rating": {"dsr"},
    }
    expected = {"ffmc", "duff_moisture_code", "drought_code"}
    assert calls == expected | {kernel for kernel, readers in derived.items() if readers & set(outputs)}
    _assert_parity(rust, python)
    for name in _ALL_COMPONENTS:
        assert (getattr(rust, name) is None) == (name not in outputs)


def test_overwinter_dc_matches_on_both_backends(monkeypatch) -> None:
    """The reference cases, a dry winter, a full recharge, and the undefined zero equivalent."""
    final_fall_dc = np.array([300.0, 100.0, 500.0, 250.0, np.nan, -1.0])
    # precipitation of zero, a full recharge, and the reference cases' totals
    overwinter_precipitation = np.array([0.0, 200.0, 110.0, 0.0, 50.0, 50.0])

    for carry_over_fraction, wetting_efficiency in ((0.75, 0.75), (1.0, 0.9), (0.0, 0.0)):
        run = partial(
            fire.overwinter_drought_code,
            final_fall_dc,
            overwinter_precipitation,
            carry_over_fraction=carry_over_fraction,
            wetting_efficiency=wetting_efficiency,
        )
        rust, python, calls = _rust_and_python(monkeypatch, run)
        assert calls == {"overwinter_dc"}
        _assert_parity(rust, python)
        if carry_over_fraction > 0.0:
            # the start-up code never falls below the published seed where it is defined
            assert np.nanmin(rust) >= 15.0
        else:
            # both fractions zero leave the start-up moisture equivalent at zero,
            # so the whole result is the masked NaN
            assert np.isnan(rust).all()
    # a full recharge reaches the seed exactly
    assert fire.overwinter_drought_code(np.array([100.0]), np.array([200.0]))[0] == 15.0


# The combined orchestrator: three codes through one shared day loop, and a
# selection that keeps only some of their histories.


def test_cffwis_orchestrator(monkeypatch) -> None:
    rust, python, calls = _rust_and_python(monkeypatch, _cffwis_run(_cffwis_fixture(), return_state=True))
    assert calls == {
        "ffmc",
        "duff_moisture_code",
        "drought_code",
        "initial_spread_index",
        "buildup_index",
        "fwi",
        "daily_severity_rating",
    }
    _assert_parity(rust, python)


def test_cffwis_orchestrator_with_a_partial_selection(monkeypatch) -> None:
    """A selection keeps only what it reads, so a code can run without recording."""
    run = _cffwis_run(_cffwis_fixture(), outputs=("dc", "isi"), return_state=True)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"ffmc", "duff_moisture_code", "drought_code", "initial_spread_index"}
    # the DMC feeds neither output, so its history is never allocated
    assert rust.dmc is None
    _assert_parity(rust, python)


def test_cffwis_orchestrator_with_missing_days(monkeypatch) -> None:
    columns = _cffwis_fixture()
    columns["temperature_celsius"] = _with_gaps(columns["temperature_celsius"], 0.1, seed=4)
    run = _cffwis_run(columns, nan_policy="bridge", max_gap_days=1)
    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {
        "ffmc",
        "duff_moisture_code",
        "drought_code",
        "initial_spread_index",
        "buildup_index",
        "fwi",
        "daily_severity_rating",
    }
    _assert_parity(rust, python)


@pytest.mark.usefixtures("python_backend")
def test_the_python_backend_fixture_pins_the_fire_recurrences() -> None:
    """The shared fixture turns the dispatch off where it would otherwise engage."""
    assert fire_native._native is None
    columns = _cffwis_fixture()
    with np.errstate(all="ignore"):
        result = fire.ffmc(
            columns["temperature_celsius"],
            columns["relative_humidity_percent"],
            columns["wind_speed_kmh"] / 3.6,
            columns["precipitation_mm"],
            return_state=True,
        )
    np.testing.assert_allclose(np.asarray(result.values), columns["ffmc"], atol=1e-9, equal_nan=True)


def test_the_non_finite_translation_raises_the_python_error() -> None:
    """The kernel's non-finite signal becomes the error the Python driver raises.

    No caller-supplied input reaches this today (the Python steps reject the same
    values with a finite result), so the mapping is checked directly; the kernel
    side is covered by ``recurrence::tests::a_non_finite_step_result_is_an_error``.
    """
    underlying = native.NonFiniteResultError("non-finite")
    with pytest.raises(InvalidArgumentError, match="kbdi produced a non-finite value from finite inputs"):
        _raise_non_finite("kbdi", underlying)


def test_default_error_policies_keep_the_python_path(monkeypatch) -> None:
    """Native dispatch requires NumPy floating-point errors to be ignored.

    The Rust kernels do not implement NumPy's warning, exception, callback,
    logging, or printing policies, so an install with the usual policies still
    computes in Python even when the extension is built.
    """
    columns = _cffwis_fixture()
    recorder = conftest.NativeRecorder(native)
    monkeypatch.setattr(fire_native, "_native", recorder)
    with np.errstate(divide="warn", over="warn", under="ignore", invalid="warn"):
        result = fire.ffmc(
            columns["temperature_celsius"],
            columns["relative_humidity_percent"],
            columns["wind_speed_kmh"] / 3.6,
            columns["precipitation_mm"],
            return_state=True,
        )
    assert recorder.calls == set()
    assert np.isfinite(np.asarray(result.values)).all()


@pytest.mark.parametrize(
    "options",
    # max_gap_days cannot exceed int64 (the counter's maximum), so only spin_up can be wider
    [{"spin_up": 2**63}],
)
def test_an_option_wider_than_the_binding_keeps_the_python_path(monkeypatch, options) -> None:
    """Options the Rust integer types cannot represent fall back instead of overflowing."""
    days = 30
    temperature = np.full(days, 22.0)
    humidity = np.full(days, 40.0)
    wind = np.full(days, 5.0)
    precipitation = np.zeros(days)
    recorder = conftest.NativeRecorder(native)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(fire_native, "_native", recorder)
        rust = fire.ffmc(temperature, humidity, wind, precipitation, **options)
        monkeypatch.setattr(fire_native, "_native", None)
        python = fire.ffmc(temperature, humidity, wind, precipitation, **options)
    assert recorder.calls == set()
    np.testing.assert_array_equal(rust, python)


def test_a_varying_month_per_cell_still_indexes_the_tables_per_cell(monkeypatch) -> None:
    """A month series that differs by cell indexes the day-length tables per cell."""
    columns = _cffwis_fixture()
    latitude = np.array([55.0, -40.0])
    temperature = np.repeat(columns["temperature_celsius"][:, None], latitude.size, axis=1)
    precipitation = np.repeat(columns["precipitation_mm"][:, None], latitude.size, axis=1)
    months = np.repeat(columns["month"][:, None].astype(int), latitude.size, axis=1)
    months[::2, 1] = np.clip(months[::2, 1] + 1, 1, 12)
    run = partial(fire.duff_moisture_code, temperature, 40.0, precipitation, latitude, months, return_state=True)

    rust, python, calls = _rust_and_python(monkeypatch, run)
    assert calls == {"duff_moisture_code"}
    _assert_parity(rust, python)
