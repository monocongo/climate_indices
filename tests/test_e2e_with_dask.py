"""Offline regression checks for the E2E teaching notebook.

The notebook is the authoritative artifact: these tests execute its code cells
against a tiny synthetic prepared store (located via CLIMATE_INDICES_E2E_DATA)
instead of importing a companion script.

Nothing here reaches the network. Optional backends are skipped when absent:
tests that write or reopen Zarr stores importorskip("zarr"), and the plot-cell
test importorskip("matplotlib").
"""

import ast
import json
import linecache
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback

from climate_indices import __version__, compute, exceptions
from climate_indices.drought import indices

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "zarr_dask_spi_spei.ipynb"

# The canonical data/calibration contract (matches data/e2e/manifest.json once
# scripts/prepare_e2e_inputs.py has generated it, and the notebook).
CANONICAL_YEARS = {"data_start_year": 1980, "cal_start_year": 1981, "cal_end_year": 2010}


def _indexed_code_cells() -> list[tuple[int, str]]:
    """Code-cell sources paired with their position in the notebook file."""
    notebook = json.loads(NOTEBOOK.read_text())
    return [
        (position, "".join(cell["source"]))
        for position, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
    ]


def _code_cells() -> list[str]:
    return [source for _, source in _indexed_code_cells()]


def _executable_cells() -> list[str]:
    # The Dask Client cell is execution mechanics out of scope here (#829) and
    # stays untested; local Dask falls back to the threaded scheduler without
    # it, so calculation-path coverage is unaffected. It runs only via
    # scripts/smoke_e2e_notebook.sh locally, since pytest is the single CI
    # owner of notebook execution (#917). The write cell's guarded
    # `client.close()` is skipped whenever no client exists in the namespace.
    # The plot cells are excluded from every test that reuses this list
    # because matplotlib isn't guaranteed present (e.g. the minimum-dependency
    # CI job); test_notebook_plot_cells_execute covers them separately, gated
    # on matplotlib being importable.
    return [source for source in _code_cells() if "dask.distributed" not in source and ".plot(" not in source]


def _cells_excluding_client() -> list[str]:
    return [source for source in _code_cells() if "dask.distributed" not in source]


def _exec_cells(namespace: dict, sources: list[str]) -> None:
    # Compile each cell under a per-cell pseudo-filename and expose its source
    # to linecache so a failing cell's traceback names the offending notebook
    # cell and shows its source. Counter consumption keeps duplicate sources
    # aligned with successive notebook positions.
    pending = Counter(sources)
    for position, source in _indexed_code_cells():
        if pending[source] < 1:
            continue
        pending[source] -= 1
        filename = f"{NOTEBOOK}:cell[{position}]"
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        exec(compile(source, filename, "exec"), namespace)
    if +pending:
        raise AssertionError(f"notebook cells not found in {NOTEBOOK}: {dict(+pending)}")


def _split_at_calculation(sources: list[str]) -> tuple[list[str], list[str]]:
    for index, source in enumerate(sources):
        if "open_zarr" in source:
            return sources[:index], sources[index:]
    raise AssertionError("calculation cells not found")


def _extract_pipeline_config_years(source: str) -> dict[str, int]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            assigns_config = any(
                isinstance(target, ast.Name) and target.id == "pipeline_config" for target in node.targets
            )
            if not assigns_config:
                continue
            years: dict[str, int] = {}
            for key, value in zip(node.value.keys, node.value.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in CANONICAL_YEARS
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, int)
                ):
                    years[str(key.value)] = value.value
            return years
    raise AssertionError("pipeline_config assignment not found")


def _publish_store(data_root: Path, ds: xr.Dataset) -> None:
    """Write a prepared store and manifest in the generations + current/ layout."""
    generation = data_root / "generations" / "synthetic"
    generation.mkdir(parents=True)
    chunked = ds.chunk({"time": -1, "lat": 1, "lon": 1})
    chunked.to_zarr(generation / "cache_prepared_input.zarr", zarr_format=2, consolidated=True)
    manifest = {
        "source_commit": "synthetic",
        "period": [str(ds.time.dt.strftime("%Y-%m-%d").values[0]), str(ds.time.dt.strftime("%Y-%m-%d").values[-1])],
        "calibration_period": [1981, 2010],
        "sources": {},
        "dimensions": dict(ds.sizes),
        "chunks": [ds.sizes["time"], 1, 1],
    }
    (generation / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # The preparation script links `current` relative to the data root, so mirror that contract.
    (data_root / "current").symlink_to(generation.relative_to(data_root), target_is_directory=True)


@pytest.fixture
def e2e_data(tmp_path, monkeypatch):
    """Synthetic prepared store: a 2x2 grid with one masked cell, 1980-2010 monthly."""
    pytest.importorskip("zarr")
    ds = _synthetic_dataset()
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    return tmp_path, ds


@pytest.fixture
def e2e_data_wide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, xr.Dataset]:
    """Synthetic prepared store with a 7x7 grid, so the 6x6 block search has four windows."""
    pytest.importorskip("zarr")
    # Mask the first row so the representative cell is off-diagonal and a lat/lon transposition shows.
    ds = _synthetic_dataset(cell_shape=(7, 7), periods=444, masked_cells=tuple((0, column) for column in range(7)))
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    return tmp_path, ds


@pytest.fixture(params=["MS", pd.offsets.MonthEnd()])
def e2e_data_any_calendar(request, tmp_path, monkeypatch):
    """Prepared store under each accepted calendar convention (month-start and month-end)."""
    pytest.importorskip("zarr")
    ds = _synthetic_dataset(time_freq=request.param)
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    return tmp_path, ds


def test_spi_fit_notebook_computes_on_prepared_sample(e2e_data, monkeypatch):
    """The fit audit runs offline, including when the plotting extra is absent."""
    monkeypatch.setattr(sys.modules[__name__], "NOTEBOOK", REPO_ROOT / "notebooks" / "check_spi_fit.ipynb")
    namespace = {}
    _exec_cells(namespace, _code_cells()[:2])

    for scale in (1, 3, 12):
        for distribution in (indices.Distribution.gamma, indices.Distribution.pearson):
            fit = namespace["fits"][scale, distribution].isel(lat=0, lon=0)
            pit = namespace["pits"][scale, distribution]
            assert fit.n_valid.sel(month=1).item() > 0
            assert np.isfinite(fit.ks_p_value.sel(month=1).item())
            assert fit.distribution_used.item() == distribution.value
            assert np.isfinite(pit.values).any()
            if scale == 1:
                assert fit.prob_zero.sel(month=5).item() > 0


def test_spi_fit_notebook_plots_on_prepared_sample(e2e_data, monkeypatch):
    """PIT histograms and fit maps execute from the shared prepared store."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sys.modules[__name__], "NOTEBOOK", REPO_ROOT / "notebooks" / "check_spi_fit.ipynb")
    previous_figures = set(plt.get_fignums())
    try:
        namespace = {}
        _exec_cells(namespace, _code_cells())
        figures = [plt.figure(number) for number in sorted(set(plt.get_fignums()) - previous_figures)]
        assert len(figures) == 3
        assert all(sum(cast(Any, patch).get_height() for patch in axis.patches) > 0 for axis in figures[0].axes)
        for figure in figures[1:]:
            assert all("January" in axis.get_title() for axis in figure.axes if axis.get_title())
            assert any(axis.collections for axis in figure.axes)
        fit_array = figures[1].axes[0].collections[0].get_array()
        assert fit_array is not None
        np.testing.assert_allclose(
            fit_array,
            namespace["fits"][1, indices.Distribution.gamma].ks_p_value.sel(month=1).values,
            equal_nan=True,
        )
        # A block-level Pearson fallback must not be plotted as a Pearson fit.
        namespace["fits"][1, indices.Distribution.pearson]["distribution_used"][0, 0] = "gamma"
        _exec_cells(namespace, _code_cells()[-1:])
        fallback_ks = plt.figure(sorted(set(plt.get_fignums()) - previous_figures)[-2])
        fallback_array = fallback_ks.axes[1].collections[0].get_array()
        assert fallback_array is not None
        assert np.ma.getmaskarray(fallback_array)[0, 0]
    finally:
        for number in set(plt.get_fignums()) - previous_figures:
            plt.close(number)


def test_distribution_suitability_notebook_runs_on_prepared_sample(
    e2e_data_wide: tuple[Path, xr.Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The suitability workflow executes offline: comparison, bootstrap, categories, PIT and concordance."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(
        sys.modules[__name__], "NOTEBOOK", REPO_ROOT / "notebooks" / "check_distribution_suitability.ipynb"
    )
    previous_figures = set(plt.get_fignums())
    try:
        namespace: dict[str, Any] = {}
        _exec_cells(namespace, _code_cells())
        _, fixture_ds = e2e_data_wide
        candidates = namespace["candidates"]
        shares = namespace["shares"]
        assert list(shares.columns) == [*candidates, "none"]
        np.testing.assert_allclose(shares.sum(axis=1), 1.0)
        # Every Timescale reports a headline share, so check each one. The sum above only
        # constrains the denominator, so the per-label counts below carry the rest.
        for scale in namespace["SCALES"]:
            comparison = namespace["comparisons"][scale]
            best = comparison["best"].values
            # A masked cell is not evaluable and leaves the denominator; its rows would
            # otherwise land in "none". Counting each candidate pins a misassigned share.
            evaluable = comparison["n"].values > 0
            counted = int(np.count_nonzero(evaluable))
            assert 0 < counted < best.size, f"fixture no longer mixes masked and land cells at scale {scale}"
            for label in [*candidates, "none"]:
                expected_share = np.count_nonzero((best == label) & evaluable) / counted
                assert shares.loc[scale, label] == pytest.approx(expected_share), (scale, label)
        assert np.isfinite(namespace["deltas"].to_numpy()).all(), namespace["deltas"]
        # The input-preparation cell is the part a reader copies, so check it against the
        # fixture store instead of the notebook's own variables.
        land = fixture_ds["precip"].notnull().any("time").values
        assert np.array_equal(namespace["land"], land)
        assert namespace["block_size"] == 6
        block = namespace["block_size"]
        fractions = [
            (float(land[r : r + block, c : c + block].mean()), r, c)
            for r in range(land.shape[0] - block + 1)
            for c in range(land.shape[1] - block + 1)
        ]
        _, expected_row, expected_col = max(fractions, key=lambda candidate: candidate[0])
        assert (namespace["block_row"], namespace["block_col"]) == (expected_row, expected_col)
        assert land[expected_row : expected_row + block, expected_col : expected_col + block].all()
        cell_row, cell_col = (int(index) for index in np.argwhere(land)[0])
        assert (namespace["row"], namespace["col"]) == (cell_row, cell_col)
        # The printed label and the plotted series must belong to the selected cell: a lat/lon
        # swap would otherwise pass, because it selects the same cell when the row equals the column.
        assert namespace["cell"] == {
            "lat": float(fixture_ds["lat"].values[cell_row]),
            "lon": float(fixture_ds["lon"].values[cell_col]),
        }
        assert namespace["series"]["lat"].item() == namespace["cell"]["lat"]
        assert namespace["series"]["lon"].item() == namespace["cell"]["lon"]
        selected = fixture_ds["wb"].isel(lat=cell_row, lon=cell_col)
        assert np.array_equal(namespace["water"].values, selected.values)
        assert namespace["threshold"] == pytest.approx(float(selected.sel(time=slice("1981", "2010")).quantile(0.2)))
        rejection = namespace["rejection"]
        assert list(rejection.columns) == ["KS naive", "KS bootstrap", "AD bootstrap"]
        assert rejection.index.tolist() == candidates
        assert np.isfinite(rejection.to_numpy()).all()
        # Recompute every rejection share from its p-values, so an all-zero summary cannot pass.
        boot = namespace["boot"]
        # Pin the bootstrap's reported settings, so a changed Timescale, draw count or seed fails here
        # instead of silently moving the headline evidence.
        for variable in (boot["ks_p_value_bootstrap"], boot["ad_p_value_bootstrap"]):
            assert variable.attrs["scale"] == "3"
            assert variable.attrs["climate_indices_gof_bootstrap_samples"] == "199"
            assert variable.attrs["climate_indices_rng_seed"] == "42"
        ks_naive = namespace["ks_naive"].values
        ks_bootstrap = namespace["ks_bootstrap"].values
        defined = np.isfinite(ks_bootstrap)
        ad_bootstrap = boot["ad_p_value_bootstrap"].values
        for position, label in enumerate(candidates):
            for column, values, mask in (
                ("KS naive", ks_naive[position], defined[position]),
                ("KS bootstrap", ks_bootstrap[position], defined[position]),
                ("AD bootstrap", ad_bootstrap[position], np.ones(defined.shape[1:], dtype=bool)),
            ):
                kept = mask & np.isfinite(values)
                expected_share = np.count_nonzero(values[kept] <= 0.05) / np.count_nonzero(kept)
                assert rejection.loc[label, column] == pytest.approx(expected_share), (label, column)
        assert (rejection[["KS bootstrap", "AD bootstrap"]].to_numpy() > 0).any(), "fixture now rejects nothing"
        assert len(namespace["top_two"]) == 2
        change = namespace["change"]
        assert set(change["share_changed"].dims) == {"lat", "lon"}
        # The printed share pools pairs; the map keeps the per-cell share.
        pooled = namespace["pooled"]
        confusion = pooled["confusion"].values
        assert float(pooled["share_changed"]) == pytest.approx(1.0 - np.trace(confusion) / confusion.sum())
        concordance = namespace["concordance"]
        # Overlap the runs independently of event_concordance's own matcher.
        time_axis = namespace["time"]

        def steps(runs: Any) -> np.ndarray:
            mask = np.zeros(time_axis.size, dtype=bool)
            for start, end in zip(runs.start_index, runs.end_index, strict=True):
                mask[start : end + 1] = True
            return mask

        index_runs = namespace["index_runs"]
        reference_runs = namespace["reference_runs"]
        index_steps = steps(index_runs)
        reference_steps = steps(reference_runs)
        expected_hits = sum(
            bool(index_steps[start : end + 1].any())
            for start, end in zip(reference_runs.start_index, reference_runs.end_index, strict=True)
        )
        expected_false_alarms = sum(
            not reference_steps[start : end + 1].any()
            for start, end in zip(index_runs.start_index, index_runs.end_index, strict=True)
        )
        expected_misses = int(reference_runs.start_index.size) - expected_hits
        assert (concordance.hits, concordance.misses) == (expected_hits, expected_misses)
        assert concordance.false_alarms == expected_false_alarms
        assert 0 < expected_hits < int(reference_runs.start_index.size), "fixture now matches every reference event"
        matched = int(index_runs.start_index.size) - expected_false_alarms
        assert concordance.pod == pytest.approx(expected_hits / (expected_hits + expected_misses))
        assert concordance.far == pytest.approx(expected_false_alarms / (expected_false_alarms + matched))
        assert concordance.csi == pytest.approx(
            expected_hits / (expected_hits + expected_misses + expected_false_alarms)
        )
        assert len(plt.get_fignums()) - len(previous_figures) == 4
        figures = [plt.figure(number) for number in sorted(set(plt.get_fignums()) - previous_figures)]
        # The category map plots the per-cell share, not the pooled number or another variable.
        mapped_array = figures[2].axes[0].collections[0].get_array()
        assert mapped_array is not None
        np.testing.assert_allclose(
            np.ma.filled(np.asarray(mapped_array, dtype=float), np.nan).ravel(),
            change["share_changed"].values.ravel(),
            equal_nan=True,
        )
        # The seasonal figure draws the SPEI and SPAI series, not one series twice.
        seasonal_lines = figures[3].axes[0].get_lines()
        np.testing.assert_allclose(
            np.asarray(seasonal_lines[0].get_ydata(), dtype=float),
            namespace["spei_seasonal"]["ks_p_value_naive"].values,
        )
        np.testing.assert_allclose(
            np.asarray(seasonal_lines[1].get_ydata(), dtype=float),
            namespace["spai_seasonal"]["ks_p_value_naive"].values,
        )
        # The probability and seasonal-PIT outputs are otherwise unread: a wrong distribution or a
        # swapped series would still produce two plausible-looking curves.
        cell_pit = namespace["spei_pit"].isel(lat=cell_row, lon=cell_col).values
        finite_pit = np.isfinite(cell_pit)
        assert finite_pit.any()
        assert ((cell_pit[finite_pit] >= 0.0) & (cell_pit[finite_pit] <= 1.0)).all()
        for seasonal in (namespace["spei_seasonal"], namespace["spai_seasonal"]):
            assert seasonal.sizes["month"] == 12
            assert np.isfinite(seasonal["ks_p_value_naive"].values).any()
        assert not np.array_equal(
            namespace["spei_seasonal"]["ks_p_value_naive"].values,
            namespace["spai_seasonal"]["ks_p_value_naive"].values,
            equal_nan=True,
        )
        # Secondary guard: pin the fixes that this fixture's values cannot distinguish (#1591 review).
        source = "\n".join(_code_cells())
        assert "share_below(ks_naive.where(defined))" in source
        assert "share_below(ks_bootstrap)" in source
        assert 'share_below(boot["ad_p_value_bootstrap"])' in source
        assert "np.where(valid, series.values, np.nan)" in source
        assert "np.where(valid, water.values, np.nan)" in source
    finally:
        for number in set(plt.get_fignums()) - previous_figures:
            plt.close(number)


def _synthetic_dataset(
    time_freq: str | pd.DateOffset = "MS",
    cell_shape: tuple[int, int] = (2, 2),
    periods: int = 372,
    masked_cells: tuple[tuple[int, int], ...] = ((0, 1),),
) -> xr.Dataset:
    """A small grid with masked cells and one meaningful zero, 1980-2010 monthly by default."""
    rng = np.random.default_rng(42)
    shape = (periods, *cell_shape)
    precip = rng.gamma(2, 40, shape).astype("float32")
    pet = rng.uniform(20, 100, shape).astype("float32")
    precip[100, 0, 0] = 0.0  # meaningful zero precipitation, distinct from missing
    for row_index, column_index in masked_cells:
        precip[:, row_index, column_index] = pet[:, row_index, column_index] = np.nan  # masked/missing cell
    ds = xr.Dataset(
        {
            "precip": (("time", "lat", "lon"), precip),
            "pet": (("time", "lat", "lon"), pet),
            "wb": (("time", "lat", "lon"), precip - pet),
        },
        coords={
            "time": pd.date_range("1980-01-01", periods=periods, freq=time_freq),
            "lat": [35.0 + index for index in range(cell_shape[0])],
            "lon": [-100.0 + index for index in range(cell_shape[1])],
        },
    )
    for name in ds:
        ds[name].attrs["units"] = "mm"
    ds["wb"].attrs["long_name"] = "Precipitation minus PET, monthly total"
    return ds


def test_pipeline_config_matches_canonical_contract():
    """Guards against reintroducing the stale 1990/1991-2020 configuration."""
    assert _extract_pipeline_config_years("\n".join(_code_cells())) == CANONICAL_YEARS


def test_notebook_uses_public_xarray_api():
    """Pins the #825 canonical path: public typed API, no hand-rolled map_blocks."""
    source = "\n".join(_code_cells())
    assert "map_blocks" not in source
    tree = ast.parse(source)
    public_imports = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "climate_indices"
        for alias in node.names
        if alias.name in {"spi", "spei"}
    }
    assert public_imports == {"spi", "spei"}


def test_notebook_spi_spei_stay_lazy_until_the_write(e2e_data, monkeypatch):
    """The typed API results stay Dask-backed until to_zarr materializes them."""
    namespace: dict = {}
    sources = _executable_cells()
    calculation_index = next(index for index, source in enumerate(sources) if "spi_da = spi(" in source)
    write_index = next(index for index, source in enumerate(sources) if "to_zarr" in source)
    _exec_cells(namespace, sources[:calculation_index])

    def fail_on_compute(*_args):
        pytest.fail("SPI/SPEI computed before the Zarr write")

    def stop_before_write(*_args, **_kwargs):
        raise RuntimeError("stopped before the Zarr write")

    # The write cell itself is executed too, with to_zarr stubbed out, so a
    # compute added to its prefix cannot slip past the guard.
    monkeypatch.setattr(xr.Dataset, "to_zarr", stop_before_write)
    with Callback(pretask=fail_on_compute), pytest.raises(RuntimeError, match="stopped before the Zarr write"):
        _exec_cells(namespace, sources[calculation_index : write_index + 1])
    assert namespace["spi_da"].chunks is not None
    assert namespace["spei_da"].chunks is not None
    assert namespace["spi_da"].dims == ("time", "lat", "lon")
    assert namespace["spei_da"].dims == ("time", "lat", "lon")


def test_notebook_demonstrates_split_time_rejection(e2e_data, capsys):
    """The split-`time` demo must trigger the guard, not silently skip its premise."""
    _exec_cells({}, _executable_cells())
    assert "rejected as expected" in capsys.readouterr().out


def test_notebook_spei_receives_pet_not_water_balance():
    """SPEI must consume actual PET; a pre-computed water balance is not accepted."""
    tree = ast.parse("\n".join(_code_cells()))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "spei"
    ]
    assert len(calls) == 1
    arguments = {keyword.arg: ast.dump(keyword.value) for keyword in calls[0].keywords}
    assert arguments["precips_mm"] == ast.dump(ast.parse('ds_calc["precip"]', mode="eval").body)
    assert arguments["pet_mm"] == ast.dump(ast.parse('ds_calc["pet"]', mode="eval").body)


def test_notebook_pipeline_end_to_end(e2e_data):
    data_root, ds = e2e_data
    namespace: dict = {}
    _exec_cells(namespace, _executable_cells())

    kwargs = {
        "scale": 3,
        "data_start_year": 1980,
        "calibration_year_initial": 1981,
        "calibration_year_final": 2010,
        "periodicity": compute.Periodicity.monthly,
    }
    with xr.open_zarr(data_root / "climate_indices_output.zarr", consolidated=True) as actual:
        # Every spatial cell, not just one representative series: valid cells
        # must match the direct stable API, all-missing cells must stay NaN.
        for lat in range(ds.sizes["lat"]):
            for lon in range(ds.sizes["lon"]):
                precip_series = ds.precip[:, lat, lon].values.copy()
                if np.isnan(precip_series).all():
                    assert actual.spi_3[:, lat, lon].isnull().all()
                    assert actual.spei_3[:, lat, lon].isnull().all()
                    continue
                expected_spi = indices.spi(precip_series, distribution=indices.Distribution.gamma, **kwargs)
                expected_spei = indices.spei(
                    precip_series,
                    ds.pet[:, lat, lon].values.copy(),
                    distribution=indices.Distribution.pearson,
                    **kwargs,
                )
                np.testing.assert_allclose(actual.spi_3[:, lat, lon], expected_spi, atol=1e-6)
                np.testing.assert_allclose(actual.spei_3[:, lat, lon], expected_spei, atol=1e-6)
        # scale - 1 leading values are unavailable at the 3-month Timescale.
        assert actual.spi_3[:2].isnull().all()
        assert actual.spei_3[:2].isnull().all()
        # Meaningful zero precipitation (index 100, land pixel) stays a real value, not NaN.
        assert np.isfinite(actual.spi_3[100, 0, 0])
        assert np.isfinite(actual.spei_3[100, 0, 0])
        # Coordinates and dimensions survive the write and reopen.
        assert dict(actual.sizes) == dict(ds.sizes)
        xr.testing.assert_equal(actual.time, ds.time)
        np.testing.assert_array_equal(actual.lat.values, ds.lat.values)
        np.testing.assert_array_equal(actual.lon.values, ds.lon.values)
        # The typed API computes in float64; the on-disk store must stay float32
        # (matching the float32 mm inputs) rather than silently doubling in size.
        assert actual.spi_3.dtype == np.float32
        assert actual.spei_3.dtype == np.float32

        # The public API's per-variable metadata must survive the write and reopen;
        # "periodicity" is added by the notebook so the Timescale unit is explicit.
        expected_metadata = {
            "spi_3": {
                "long_name": "Standardized Precipitation Index",
                "units": "dimensionless",
                "scale": 3,
                "distribution": "gamma",
                "calibration_year_initial": 1981,
                "calibration_year_final": 2010,
                "periodicity": "monthly",
                "climate_indices_version": __version__,
            },
            "spei_3": {
                "long_name": "Standardized Precipitation Evapotranspiration Index",
                "units": "dimensionless",
                "scale": 3,
                "distribution": "pearson",
                "calibration_year_initial": 1981,
                "calibration_year_final": 2010,
                "periodicity": "monthly",
                "climate_indices_version": __version__,
            },
        }
        for variable_name, expected_attrs in expected_metadata.items():
            attrs = actual[variable_name].attrs
            for key, value in expected_attrs.items():
                assert attrs.get(key) == value, f"{variable_name}.{key}"
            # CF defines no drought-index standard_name, so precipitation's
            # inherited precipitation_amount must not describe the result.
            assert "standard_name" not in attrs
            assert variable_name.split("_")[0].upper() in attrs["history"]
            assert __version__ in attrs["history"]
        assert "McKee" in actual.spi_3.attrs["references"]
        assert "Vicente-Serrano" in actual.spei_3.attrs["references"]


def test_notebook_reopens_saved_output_with_a_fresh_lazy_handle():
    """Diagnostics must select from the saved store, not the calculated dataset."""
    source = "\n".join(_code_cells())
    tree = ast.parse(source)
    out_ds_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "out_ds" for target in node.targets)
    )
    expected_open = ast.parse("xr.open_zarr(final_output_zarr, consolidated=True)", mode="eval").body
    assert ast.dump(out_ds_assignment.value) == ast.dump(expected_open)
    map_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "map_slices" for target in node.targets)
    )
    expected_map = ast.parse("map_slices = out_ds[[spi_name, spei_name]].sel(time=map_date).compute()").body[0]
    assert ast.dump(map_assignment) == ast.dump(expected_map)
    map_start = map_assignment.lineno
    assert not any(
        isinstance(node, ast.Name) and node.id == "ds_output" and node.lineno >= map_start for node in ast.walk(tree)
    )
    assert "out_ds.close()" in source


def test_reopened_output_is_lazy_and_independent_of_prepared_inputs(e2e_data):
    """Reopened results stay lazy and self-contained after the inputs are gone."""
    data_root, _ = e2e_data
    _exec_cells({}, _executable_cells())
    (data_root / "current").unlink()
    with xr.open_zarr(data_root / "climate_indices_output.zarr", consolidated=True) as reopened:
        assert reopened["spi_3"].chunks is not None
        assert reopened["spei_3"].chunks is not None
        selected = reopened["spi_3"].isel(time=-1, lat=0, lon=0).compute()
        assert np.isfinite(selected.item())


def test_rerun_replaces_previous_output(e2e_data):
    """A successful rerun replaces the previous completed output store."""
    data_root, _ = e2e_data
    output = data_root / "climate_indices_output.zarr"
    xr.Dataset({"stale": (("x",), [1.0])}).to_zarr(output, mode="w", zarr_format=2)
    _exec_cells({}, _executable_cells())
    with xr.open_zarr(output, consolidated=True) as actual:
        assert set(actual.data_vars) == {"spi_3", "spei_3"}


def test_notebook_rejects_overlapping_output_and_input(e2e_data):
    """Overlapping input/output/staging paths fail before anything is written."""
    data_root, _ = e2e_data
    output = data_root / "climate_indices_output.zarr"
    output.symlink_to(data_root / "current" / "cache_prepared_input.zarr", target_is_directory=True)
    cells = _executable_cells()
    with pytest.raises(exceptions.InvalidArgumentError, match="must not overlap"):
        _exec_cells({}, cells)
    assert output.is_symlink()


def test_notebook_missing_prepared_inputs_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    cells = _executable_cells()
    with pytest.raises(FileNotFoundError, match="prepare_e2e_inputs"):
        _exec_cells({}, cells)


def test_notebook_missing_manifest_is_actionable(e2e_data):
    data_root, _ = e2e_data
    (data_root / "current" / "manifest.json").unlink()
    cells = _executable_cells()
    with pytest.raises(FileNotFoundError, match="prepare_e2e_inputs"):
        _exec_cells({}, cells)


def test_notebook_rejects_stale_data_start_year(e2e_data):
    namespace: dict = {}
    setup, calculation = _split_at_calculation(_executable_cells())
    _exec_cells(namespace, setup)
    namespace["pipeline_config"].update({"data_start_year": 1990, "cal_start_year": 1990, "cal_end_year": 1991})
    with pytest.raises(exceptions.InvalidArgumentError) as exc_info:
        _exec_cells(namespace, calculation)
    # A failing cell must name its notebook position in the traceback (#917).
    assert ":cell[" in "".join(traceback.format_exception(exc_info.value))


def test_notebook_rejects_calibration_outside_data_range(e2e_data):
    namespace: dict = {}
    setup, calculation = _split_at_calculation(_executable_cells())
    _exec_cells(namespace, setup)
    namespace["pipeline_config"].update({"cal_end_year": 2020})
    with pytest.raises(exceptions.InvalidArgumentError):
        _exec_cells(namespace, calculation)


def test_notebook_rejects_manifest_calibration_mismatch(e2e_data):
    """Manifest provenance must agree with the notebook's Calibration Period."""
    data_root, _ = e2e_data
    manifest_path = data_root / "current" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["calibration_period"] = [1990, 2000]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    cells = _executable_cells()
    with pytest.raises(exceptions.InvalidArgumentError, match="Calibration Period"):
        _exec_cells({}, cells)


def test_notebook_rejects_partially_missing_cells(tmp_path, monkeypatch):
    pytest.importorskip("zarr")
    ds = _synthetic_dataset()
    ds["precip"].values[100, 0, 0] = np.nan
    ds["pet"].values[100, 0, 0] = np.nan
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    cells = _executable_cells()
    with pytest.raises(exceptions.InvalidArgumentError):
        _exec_cells({}, cells)


def test_notebook_rejects_mismatched_missingness(tmp_path, monkeypatch):
    pytest.importorskip("zarr")
    ds = _synthetic_dataset()
    ds["pet"].values[100, 0, 0] = np.nan  # PET missing where precip is present
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    cells = _executable_cells()
    with pytest.raises(exceptions.InvalidArgumentError):
        _exec_cells({}, cells)


def test_notebook_rejects_discontinuous_prepared_store(tmp_path, monkeypatch):
    pytest.importorskip("zarr")
    times = pd.date_range("1980-01-01", periods=372, freq="MS").delete(6)
    shape = (times.size, 1, 1)
    ds = xr.Dataset(
        {
            "precip": (("time", "lat", "lon"), np.ones(shape, dtype="float32")),
            "pet": (("time", "lat", "lon"), np.ones(shape, dtype="float32")),
        },
        coords={"time": times, "lat": [35.0], "lon": [-100.0]},
    )
    for name in ds:
        ds[name].attrs["units"] = "mm"
    _publish_store(tmp_path, ds)
    monkeypatch.setenv("CLIMATE_INDICES_E2E_DATA", str(tmp_path))
    cells = _executable_cells()
    with pytest.raises(exceptions.CoordinateValidationError, match="complete, chronological sequence"):
        _exec_cells({}, cells)


def test_failed_run_preserves_existing_output(e2e_data, monkeypatch):
    data_root, _ = e2e_data
    output = data_root / "climate_indices_output.zarr"
    sentinel = xr.Dataset({"old": (("x",), [1.0])})
    sentinel.to_zarr(output, mode="w", zarr_format=2)

    namespace: dict = {}
    sources = _executable_cells()
    write_index = next(i for i, source in enumerate(sources) if "to_zarr" in source)
    _exec_cells(namespace, sources[:write_index])

    def boom(*args, **kwargs):
        raise RuntimeError("simulated block failure")

    monkeypatch.setattr(xr.Dataset, "to_zarr", boom)
    with pytest.raises(RuntimeError, match="simulated block failure"):
        _exec_cells(namespace, sources[write_index : write_index + 1])
    monkeypatch.undo()
    with xr.open_zarr(output) as actual:
        xr.testing.assert_equal(actual, sentinel)
    assert not list(data_root.glob(f".{output.name}.staging-*"))


def test_interrupted_publish_restores_previous_output(e2e_data, monkeypatch):
    """A failed publish rename restores the previous output at its final path."""
    data_root, _ = e2e_data
    output = data_root / "climate_indices_output.zarr"
    sentinel = xr.Dataset({"old": (("x",), [1.0])})
    sentinel.to_zarr(output, mode="w", zarr_format=2)

    namespace: dict = {}
    sources = _executable_cells()
    write_index = next(i for i, source in enumerate(sources) if "to_zarr" in source)
    _exec_cells(namespace, sources[:write_index])

    original_rename = Path.rename

    def flaky_rename(self, target):
        if ".staging-" in self.name:
            raise RuntimeError("simulated crash during publish")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    with pytest.raises(RuntimeError, match="simulated crash during publish"):
        _exec_cells(namespace, sources[write_index : write_index + 1])
    monkeypatch.undo()

    backup = data_root / f".{output.name}.previous"
    assert output.exists(), "previous generation was not restored after an interrupted publish"
    assert not backup.exists()
    assert not list(data_root.glob(f".{output.name}.staging-*"))
    with xr.open_zarr(output) as actual:
        xr.testing.assert_equal(actual, sentinel)


def test_notebook_plot_cells_execute(e2e_data_any_calendar):
    """Map cells select valid persisted slices and retain scientific labels."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib.colors import to_rgba

    namespace: dict = {}
    _exec_cells(namespace, _cells_excluding_client())

    map_slices = namespace["map_slices"]
    assert dict(map_slices.sizes) == {"lat": 2, "lon": 2}
    assert namespace["selected_date"] == namespace["map_date"]
    for variable_name in (namespace["spi_name"], namespace["spei_name"]):
        assert map_slices[variable_name].chunks is None
        assert np.isnan(map_slices[variable_name].sel(lat=35.0, lon=-99.0).item())

    figure = namespace["fig"]
    expected_date = pd.Timestamp(namespace["map_date"]).strftime("%Y-%m-%d")
    scale = namespace["pipeline_config"]["scale"]
    try:
        map_axes = [axis for axis in figure.axes if axis.get_xlabel() == "Longitude (degrees east)"]
        assert len(map_axes) == 2
        for axis, index_label in zip(map_axes, ("SPI", "SPEI"), strict=True):
            assert axis.get_ylabel() == "Latitude (degrees north)"
            assert axis.get_title() == f"{index_label} | {scale}-month Timescale | {expected_date}"
            assert axis.collections[0].get_clim() == (-3.0, 3.0)
            assert axis.collections[0].colorbar.extend == "both"
            np.testing.assert_allclose(axis.collections[0].cmap.get_bad(), to_rgba(namespace["missing_color"]))

        colorbar_labels = {axis.get_ylabel() for axis in figure.axes if axis not in map_axes}
        assert colorbar_labels == {"SPI (dimensionless)", "SPEI (dimensionless)"}
    finally:
        namespace["plt"].close(figure)


def test_notebook_selected_location_and_guards(e2e_data):
    """A known cell resolves to stored coordinates; invalid and all-NaN cells are refused."""
    data_root, _ = e2e_data
    namespace: dict = {}
    _exec_cells(namespace, _executable_cells())
    select_grid_cell = namespace["select_grid_cell"]

    with xr.open_zarr(data_root / "climate_indices_output.zarr", consolidated=True) as reopened:
        series, actual_lat, actual_lon = select_grid_cell(reopened["spi_3"], 35.4, -99.7)
        assert (actual_lat, actual_lon) == (35.0, -100.0)
        assert series.dims == ("time",)
        assert series.attrs["scale"] == 3
        # scale - 1 leading values are unavailable at the 3-month Timescale.
        assert int(series.notnull().sum()) == series.size - 2

        # Out-of-domain and all-NaN selections are rejected, not plotted.
        with pytest.raises(ValueError, match="outside the grid domain"):
            select_grid_cell(reopened["spi_3"], 90.0, 0.0)
        with pytest.raises(ValueError, match="all NaN"):
            select_grid_cell(reopened["spi_3"], 35.0, -99.0)
