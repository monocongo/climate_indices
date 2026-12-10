"""Smoke tests for the optional Rust extension, ``climate_indices._native``.

The extension is built by ``uv run maturin develop --release`` and is absent from
pure-Python installs, so every test that needs it skips when it cannot be imported,
unless ``CLIMATE_INDICES_REQUIRE_NATIVE=1`` is set (CI's native legs), which makes a
missing extension a failure.
"""

import re
import subprocess
import sys
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from climate_indices import _native_backend, compute, fire
from climate_indices._distributions import empirical as empirical_family
from climate_indices.drought import eto, indices, palmer, pm_eto
from climate_indices.fire import _native as fire_native
from climate_indices.flood import _native as flood_native
from tests import conftest


def test_native_extension_reports_crate_version() -> None:
    native = conftest.import_native()
    # the crate's own version, which is a pre-release while the rehearsal lane is
    # on main (docs/release-process.md) and a stable version otherwise
    assert re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", native.__version__)


def test_compute_dispatches_to_the_built_extension() -> None:
    native = conftest.import_native()
    assert compute._native is native


def test_every_family_reading_the_extension_has_a_test_switch() -> None:
    """A family missing from ``NATIVE_FAMILIES`` would keep running Rust under ``python_backend``."""
    package = Path(compute.__file__).parent
    readers = {
        ".".join(("climate_indices", *path.relative_to(package).with_suffix("").parts))
        for path in package.rglob("*.py")
        if "_native_backend.EXTENSION" in path.read_text(encoding="utf-8")
    }
    switched = {module.__name__ for module in conftest.NATIVE_FAMILIES.values()}
    # the stand-in for undispatched kernels is not a library module, so no source file reads it
    assert readers == switched - {conftest.UNDISPATCHED.__name__}


def test_disable_native_switches_off_only_the_named_family(monkeypatch: pytest.MonkeyPatch) -> None:
    conftest.disable_native(monkeypatch, "fire")
    assert fire_native._native is None
    others = [module for name, module in conftest.NATIVE_FAMILIES.items() if name != "fire"]
    assert all(module._native is _native_backend.EXTENSION for module in others)


def test_one_family_switch_does_not_gate_another(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disabling ``compute`` leaves Palmer on the extension: each family reads only its own switch."""
    native = conftest.import_native()
    conftest.disable_native(monkeypatch, "compute")
    with np.errstate(all="ignore"):
        assert palmer._palmer_native("palmer_pdi", np.zeros((1, 12, 1))) is native


def test_pet_dispatches_to_the_built_extension() -> None:
    native = conftest.import_native()
    assert eto._native is native
    assert pm_eto._native is native


def test_pet_python_implementation_runs_when_the_extension_is_absent() -> None:
    """Blocking the import leaves the PET entry points on their Python kernels."""
    code = """
import sys
sys.modules["climate_indices._native"] = None
import numpy as np
from climate_indices.drought import eto, pm_eto
assert eto._native is None and pm_eto._native is None
pet = eto.eto_thornthwaite(np.full(24, 15.0), 40.0, 2001)
assert np.isfinite(pet).all()
daily = np.full(366, 15.0)
hargreaves = eto.eto_hargreaves(daily - 3.0, daily + 5.0, daily, 35.0)
assert np.isfinite(hargreaves).all()
penman = pm_eto.penman_monteith_eto(12.3, 21.5, 50.8, 100.0, 2.78, 187, wind_speed_height_m=10.0)
assert np.isfinite(penman)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


_DAILY = np.random.default_rng(0).normal(15.0, 5.0, 366)


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda: eto.eto_thornthwaite(_DAILY[:24], 40.0, 2001), id="thornthwaite"),
        pytest.param(lambda: eto.eto_hargreaves(_DAILY - 4.0, _DAILY + 4.0, _DAILY, 35.0), id="hargreaves"),
        pytest.param(
            lambda: pm_eto.pm_eto(*(np.full(3, value) for value in (13.3, 0.1, 16.9, 2.1, 2.0, 1.4, 0.1, 0.07))),
            id="pm_eto",
        ),
        pytest.param(
            lambda: pm_eto.penman_monteith_eto(_DAILY - 4.0, _DAILY + 4.0, 40.0, 100.0, 2.0, np.arange(1.0, 367.0)),
            id="fao56_eto",
        ),
    ],
)
def test_pet_uses_python_when_the_extension_predates_pet_kernels(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], Any]
) -> None:
    """An extension built before the PET kernels leaves the PET entry points on Python."""
    with np.errstate(all="ignore"):
        monkeypatch.setattr(eto, "_native", None)
        monkeypatch.setattr(pm_eto, "_native", None)
        expected = run()
        for module in (compute, eto, pm_eto):
            monkeypatch.setattr(module, "_native", SimpleNamespace())
        assert compute._native_float64(_DAILY)
        actual = run()
    np.testing.assert_array_equal(actual, expected)


def test_fire_dispatches_to_the_built_extension() -> None:
    native = conftest.import_native()
    assert fire_native._native is native


@pytest.mark.parametrize("layout", ["transposed", "broadcast_rows", "broadcast_columns"])
def test_fire_elementwise_layout_rejection_does_not_allocate_a_copy(layout: str) -> None:
    """An ineligible layout must not allocate a full-size array during the check."""
    values = np.arange(512.0)
    if layout == "transposed":
        array = np.arange(512 * 512.0).reshape(512, 512).T
    elif layout == "broadcast_rows":
        array = np.broadcast_to(values, (512, 512))
    else:
        array = np.broadcast_to(values[:, None], (512, 512))

    with np.errstate(all="ignore"):
        tracemalloc.start()
        try:
            block = fire_native._elementwise_block(array)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert block is None
    assert peak < array.nbytes // 2


@pytest.mark.parametrize(
    "array",
    [
        np.array(5.0),
        np.arange(12.0).reshape(3, 4),
        np.arange(24.0).reshape(3, 8)[:, ::2],
        np.arange(12.0).reshape(3, 4)[::-1, ::-1],
        np.broadcast_to(np.array(5.0), (3, 4)),
        np.arange(12.0).reshape(3, 1, 4),
    ],
    ids=["scalar", "contiguous", "strided", "reversed", "constant_broadcast", "singleton_axis"],
)
def test_fire_elementwise_compatible_layouts_remain_views(array: np.ndarray) -> None:
    with np.errstate(all="ignore"):
        block = fire_native._elementwise_block(array)
    assert block is not None
    assert block.shape == (array.size, 1)
    assert np.shares_memory(block, array)
    np.testing.assert_array_equal(block[:, 0], array.ravel())


def test_fire_python_recurrences_run_when_the_extension_is_absent() -> None:
    """Blocking the import leaves the fire recurrences on their Python steps."""
    code = """
import sys
sys.modules["climate_indices._native"] = None
import numpy as np
from climate_indices import fire
from climate_indices.fire import _native as fire_native
assert fire_native._native is None
days = 40
precipitation = np.zeros(days)
temperature = np.full(days, 22.0)
humidity = np.full(days, 40.0)
months = np.array([(day % 12) + 1 for day in range(days)])
assert np.isfinite(fire.kbdi(precipitation, temperature, 800.0)).all()
assert np.isfinite(fire.ffmc(temperature, humidity, np.full(days, 5.0), precipitation)).all()
dmc = fire.duff_moisture_code(temperature, humidity, precipitation, 40.0, months)
assert np.isfinite(dmc).all()
dc = fire.drought_code(temperature, precipitation, 40.0, months)
assert np.isfinite(dc).all()
combined = fire.cffwis(temperature, humidity, np.full(days, 5.0), precipitation, 40.0, months)
assert np.isfinite(np.asarray(combined.ffmc)).all()
assert np.isfinite(np.asarray(combined.dc)).all()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_flood_dispatches_to_the_built_extension() -> None:
    native = conftest.import_native()
    assert flood_native._native is native


def test_flood_python_implementations_run_when_the_extension_is_absent() -> None:
    """Blocking the import leaves every flood index on its Python implementation."""
    code = """
import sys
sys.modules["climate_indices._native"] = None
import numpy as np
from climate_indices import flood
from climate_indices.flood import _native as flood_native
assert flood_native._native is None
rain = np.arange(3 * 366.0) % 7 + np.repeat([0.0, 1.0, 2.5], 366)
with np.errstate(all="ignore"):
    pe = flood.effective_precipitation(rain, duration=30)
    assert np.isfinite(pe[29:]).all()
    np.testing.assert_allclose(pe[29], 83.34208470449167, rtol=1e-10)
    np.testing.assert_allclose(pe[-1], 171.2769955967101, rtol=1e-10)
    index = flood.edi(pe, 2000, 2001, 2002)
    assert np.isfinite(index[366:]).all()
    np.testing.assert_allclose(index[366], -0.9999999999999997, rtol=1e-10)
    np.testing.assert_allclose(index[-1], 0.9999999999999998, rtol=1e-10)
    fi = flood.flood_index(pe, 2000, 2000, 2002, year_start_month=1)
    assert np.isfinite(fi).sum() == 1069
    np.testing.assert_allclose(np.nansum(fi), -548.9394625270631, rtol=1e-10)
    result = flood.antecedent_precipitation_index(rain, 0.9, return_state=True)
np.testing.assert_allclose(result.values[:3], [0.0, 1.0, 2.9], rtol=1e-12)
np.testing.assert_allclose(result.values[-1], 56.30659181438638, rtol=1e-10)
np.testing.assert_allclose(result.state.api, result.values[-1], rtol=1e-12)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_python_implementation_runs_when_the_extension_is_absent() -> None:
    """Blocking the import leaves compute on its Python kernels, and SPI still runs.

    A subprocess keeps the blocked import from leaking into this interpreter.
    """
    code = """
import sys
sys.modules["climate_indices._native"] = None
import numpy as np
from climate_indices import compute
from climate_indices.drought import indices
assert compute._native is None
values = np.random.default_rng(0).gamma(2.0, 30.0, 360)
result = indices.spi(values, 3, indices.Distribution.gamma, 1990, 1990, 2019, compute.Periodicity.monthly)
assert np.isfinite(result[2:]).all() and np.isnan(result[:2]).all()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("backend", [None, SimpleNamespace()], ids=["absent", "stale"])
@pytest.mark.parametrize("kernel", ["gamma_ks_statistics", "empirical_transform"])
def test_distribution_helpers_keep_python_without_native_kernels(
    monkeypatch: pytest.MonkeyPatch, backend: Any, kernel: str
) -> None:
    monkeypatch.setattr(compute, "_native", backend)
    values = np.ones((40, 1))
    with np.errstate(all="ignore"):
        if kernel == "gamma_ks_statistics":
            result = compute._native_gamma_ks_statistics(values, np.ones(1), np.ones(1))
        else:
            result = empirical_family._native_rank(values, values, "probability")
    assert result is None


def test_eddi_uses_python_when_the_extension_predates_eddi_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    values = np.random.default_rng(0).uniform(50.0, 150.0, 360)
    with np.errstate(all="ignore"):
        monkeypatch.setattr(compute, "_native", None)
        expected = indices.eddi(values, 3, 1990, 1990, 2019, compute.Periodicity.monthly)
        monkeypatch.setattr(compute, "_native", SimpleNamespace())
        assert compute._native_float64(values)
        actual = indices.eddi(values, 3, 1990, 1990, 2019, compute.Periodicity.monthly)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kernel", ["tukey_probabilities", "hastings_inverse_normal"])
def test_eddi_propagates_errors_from_present_kernels(monkeypatch: pytest.MonkeyPatch, kernel: str) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("native kernel failed")

    monkeypatch.setattr(compute, "_native", SimpleNamespace(**{kernel: fail}))
    values = np.ones((2, 1))
    args = (values, values, np.zeros(1)) if kernel == "tukey_probabilities" else (values,)
    native_kernel = getattr(compute, f"_native_{kernel}")
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="native kernel failed"):
        native_kernel(*args)


def test_fire_uses_python_when_the_extension_predates_fire_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loaded extension without the fire kernels must fall back, not raise AttributeError."""
    days = 40
    precipitation = np.zeros(days)
    temperature = np.full(days, 22.0)
    humidity = np.full(days, 40.0)
    wind = np.full(days, 5.0)
    final_fall_dc = np.array([300.0])
    overwinter_precipitation = np.array([100.0])
    with np.errstate(all="ignore"):
        monkeypatch.setattr(fire_native, "_native", None)
        expected_ffmc = fire.ffmc(temperature, humidity, wind, precipitation)
        expected_kbdi = fire.kbdi(precipitation, temperature, 800.0)
        expected_isi = fire.initial_spread_index(np.asarray(expected_ffmc), wind)
        expected_spring = fire.overwinter_drought_code(final_fall_dc, overwinter_precipitation)
        monkeypatch.setattr(fire_native, "_native", SimpleNamespace())
        actual_ffmc = fire.ffmc(temperature, humidity, wind, precipitation)
        actual_kbdi = fire.kbdi(precipitation, temperature, 800.0)
        actual_isi = fire.initial_spread_index(np.asarray(actual_ffmc), wind)
        actual_spring = fire.overwinter_drought_code(final_fall_dc, overwinter_precipitation)
    np.testing.assert_array_equal(actual_ffmc, expected_ffmc)
    np.testing.assert_array_equal(actual_kbdi, expected_kbdi)
    np.testing.assert_array_equal(actual_isi, expected_isi)
    np.testing.assert_array_equal(actual_spring, expected_spring)


@pytest.mark.parametrize("oversized", ["initial_kbdi", "initial_wet_spell_precipitation"])
def test_kbdi_rejects_mismatched_seed_lengths(oversized: str) -> None:
    """A direct extension call must not silently drop an oversized seed array."""
    native = conftest.import_native()
    seeds = {"initial_kbdi": np.zeros(1), "initial_wet_spell_precipitation": np.zeros(1)}
    seeds[oversized] = np.zeros(2)
    with pytest.raises(ValueError, match=r"initial_wet_spell_precipitation has \d+ cells, expected \d+"):
        native.kbdi(
            precipitation_mm=np.zeros((2, 1)),
            maximum_temperature_celsius=np.zeros((2, 1)),
            mean_annual_precipitation_mm=np.full(1, 800.0),
            weather_valid=np.ones((2, 1), dtype=bool),
            static_valid=np.ones(1, dtype=bool),
            in_season=None,
            trailing_gap_days=np.zeros(1, dtype=np.int64),
            spin_up=0,
            nan_policy="propagate",
            max_gap_days=0,
            record=False,
            **seeds,
        )


def test_import_native_fails_instead_of_skipping_when_the_extension_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLIMATE_INDICES_REQUIRE_NATIVE=1 is what stops a broken native build from skipping the parity suite."""
    monkeypatch.setitem(sys.modules, "climate_indices._native", None)
    monkeypatch.setenv("CLIMATE_INDICES_REQUIRE_NATIVE", "1")
    with pytest.raises(ImportError):
        conftest.import_native()


def test_import_native_skips_when_the_extension_is_not_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "climate_indices._native", None)
    monkeypatch.delenv("CLIMATE_INDICES_REQUIRE_NATIVE", raising=False)
    with pytest.raises(pytest.skip.Exception):
        conftest.import_native()


@pytest.mark.parametrize(
    ("required", "outcome"),
    [(False, pytest.skip.Exception), (True, pytest.fail.Exception)],
    ids=["skips", "fails_when_native_is_required"],
)
def test_parity_helper_stops_visibly_when_a_warning_filter_keeps_python(
    monkeypatch: pytest.MonkeyPatch, required: bool, outcome: type[BaseException]
) -> None:
    """A RuntimeWarning error filter keeps dispatch on Python, which errstate cannot lift (#1783).

    Without the stop, the "Rust" run silently takes the Python path, the recorder stays empty and
    every kernel assertion fails without naming the warning policy. The stop happens before the run.
    """
    conftest.import_native()
    if required:
        monkeypatch.setenv("CLIMATE_INDICES_REQUIRE_NATIVE", "1")
    else:
        monkeypatch.delenv("CLIMATE_INDICES_REQUIRE_NATIVE", raising=False)
    runs: list[None] = []
    with warnings.catch_warnings():
        # what `-W error::RuntimeWarning` installs
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(outcome, match="keep native dispatch on Python"):
            conftest.rust_and_python(monkeypatch, compute, lambda: runs.append(None))
    assert runs == []


@pytest.mark.skipif(
    getattr(sys.flags, "context_aware_warnings", False),
    reason="context-aware warnings keep native dispatch on Python by design",
)
def test_parity_helper_runs_both_paths_under_the_default_warning_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stop is for a blocking policy only: a default policy must still reach the Rust kernels.

    The stop is a failure here, never a skip, so a helper that wrongly declines cannot pass as one.
    """
    conftest.import_native()
    monkeypatch.setenv("CLIMATE_INDICES_REQUIRE_NATIVE", "1")
    values = np.ones((30, 12))

    def run() -> Any:
        return compute.gamma_parameters(values, 1895, 1895, 1924, compute.Periodicity.monthly)

    with warnings.catch_warnings():
        # policy_allows() scans every filter, so an ambient `-W error::RuntimeWarning` must be cleared, not outvoted
        warnings.resetwarnings()
        _, _, calls = conftest.rust_and_python(monkeypatch, compute, run)
    assert "gamma_parameters" in calls


@pytest.mark.skipif(sys.version_info < (3, 14), reason="context-aware warnings require Python 3.14")
def test_context_aware_warning_filters_stay_on_python():
    """Routing, not parity: with context-aware warnings, dispatch stays on Python.

    It lives here rather than in test_native_parity.py so that module has no skip other
    than a missing extension, which the native CI legs turn into a failure, and the
    warning-policy stop in ``conftest.native_errstate``, which they turn into one too.
    """
    conftest.import_native()
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "context_aware_warnings=1",
            "-c",
            """
import sys
import warnings
import numpy as np
from climate_indices import compute, _native
assert sys.flags.context_aware_warnings
class NoNativeFit:
    def gamma_parameters(self, *args):
        raise AssertionError("native fit called")
compute._native = NoNativeFit()
with np.errstate(all="ignore"):
    assert not compute._native_float64(np.ones((30, 12)))
with warnings.catch_warnings(), np.errstate(divide="warn"):
    warnings.simplefilter("error", RuntimeWarning)
    try:
        compute.gamma_parameters(np.ones((30, 12)), 1895, 1895, 1924, compute.Periodicity.monthly)
    except RuntimeWarning as error:
        assert "divide by zero" in str(error)
    else:
        raise AssertionError("RuntimeWarning suppressed")
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
