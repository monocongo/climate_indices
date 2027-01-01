# Tutorials

Tutorials teach the library end to end: start from nothing, follow the steps in
order, and finish with a working result. Begin with the quickstart, then open a
notebook when you want to see a workflow on a fuller example.

```{toctree}
:maxdepth: 1

quickstart
```

The notebook tutorials run from repository checkouts with a development
environment (`uv sync --group dev`) and a kernel started in `notebooks/`. Jupyter
is in the `dev` dependency group.

## Notebook tutorials

| Notebook | What it teaches | Data prerequisites | Approximate runtime | CI verification |
| --- | --- | --- | --- | --- |
| [xarray_getting_started] | Computing SPI from a labeled monthly precipitation series, and checking that coordinates and metadata survive the xarray adapter path | None; the notebook generates a synthetic series | Seconds | Executed by the `notebooks` CI job |
| [palmer_indices_xarray] | The Palmer bridge pattern: keep labeled xarray inputs at workflow boundaries, call `palmer.pdsi()` on values, then rewrap the outputs with coordinates and metadata | None; the notebook generates a synthetic series | Seconds | Executed by the `notebooks` CI job |
| [palmer_paper_companion] | The main result of the Palmer paper on one US climate division: PDSI, PHDI, PMDI and the Z-Index against NCEI's published values, the provenance record, the provisional months at the end of a record, and the effect of the calibration years | Committed nClimDiv extract for one division; no download or credentials | Less than a minute | Executed by the `notebooks` CI job with release 3.4.1, and by `tests/test_palmer_companion_notebook.py` with the current source |
| [eddi_xarray] | Computing EDDI from a labeled monthly PET series through the typed public API | None; the notebook generates a synthetic series | Seconds | Executed by the `notebooks` CI job |
| [icechunk_spi_spei] | The Icechunk interface end to end: write a prepared input repository, compute SPI-3 and SPEI-3 from a committed snapshot, commit the results, and verify them against the NumPy API | None; the notebook generates a synthetic repository (needs the optional `icechunk` extra, Python 3.12 or later) | Seconds | Executed by the `notebooks` CI job |
| [zarr_dask_spi_spei] | The end-to-end workflow: prepared Zarr → inspect and validate → compute SPI/SPEI with Dask → write Zarr → reopen → maps and time series | Prepared sample store; generate it once with `uv run --group dev scripts/prepare_e2e_inputs.py` (about 15 MB downloaded on the first run, then cached under the git-ignored `data/e2e/`) | About 15 seconds once the store is prepared | Executed by `tests/test_e2e_with_dask.py` in the core test suite, not the notebook job (#917); the notebook's `dask.distributed` client cell runs only through `scripts/smoke_e2e_notebook.sh` locally (#829) |
| [check_spi_fit] | Compare gamma and Pearson SPI-1/3/12 using PIT histograms, January KS p-value maps, and probability-of-zero maps | Same prepared nClimGrid sample; a central crop is used for speed | Depends on crop and machine | Executed offline on a synthetic prepared store by `tests/test_e2e_with_dask.py` |
| [check_distribution_suitability] | Choose an SPEI distribution: AICc shares for gamma, Pearson, log-logistic and GEV at Timescales 3/6/12/24, then at SPEI-3 the bootstrap goodness of fit, category change, seasonal PIT against SPAI, and a labelled demonstration concordance | Same prepared nClimGrid sample; the full grid is compared and the bootstrap runs on a 6x6 land block | About 20 seconds once the store is prepared | Executed offline on a synthetic prepared store by `tests/test_e2e_with_dask.py` (matplotlib required) |
| [fire_weather_demo] | The fire-weather family (KBDI, CFFWIS, Fosberg FFWI, HDW) over a CONUS subset, plus an SPI-3/EDDI-3 baseline for the 2020 fire season | Prepared ERA5 subset; generate it once with `uv run --group dev scripts/prepare_fire_demo_inputs.py` (multi-gigabyte download into the git-ignored `data/fire-demo/`, about half an hour on the first run) | Notebook execution not tracked; preparation is about 30 minutes | Not executed in CI |
| [flood_event_brisbane_2011] | I_F, API, and the SPI wet tail on gridded daily precipitation around the January 2011 Brisbane and Lockyer Valley flood event, with the flood-potential-not-flooding caveat | NOAA PSL CPC daily precipitation; the notebook downloads the 33 yearly subsets itself on the first run (about 250 KB each) and caches them under the git-ignored `data/flood-demo/` | Seconds with the cache; a few minutes on the first run | Not executed in CI; run `scripts/smoke_flood_demo_notebook.sh` locally |
| [energy_demo] | ERA5 wind and degree-day transforms, SREPI, standardized demand, an explicitly normalized SRLI proxy, events, and sampled-cell maps for the January 2017 European cold spell | Committed six-hourly ERA5 cache for twelve cells over 1991–2020; no download or credentials | Less than a minute on the development machine | Executed by the documentation doctest build and the offline core regression test |
| [reliability_demo] | IEEE Std 1366 distribution reliability indices (SAIFI, SAIDI, CAIDI, MAIFI_E, MAIFI, ASAI) from an interruption record, including classification, momentary-event grouping, undefined metrics, and reporting-period exposure | Committed five-record synthetic fixture under `tests/fixture/reliability/`; no download or credentials | Seconds | Executed by the documentation doctest build |

The `notebooks` CI job executes five notebooks on every pull request targeting
`main`; changes that break them fail CI. Four run in the workflow step
`Execute 3.0.0 notebooks`. The Palmer companion runs in a step of its own with
release 3.4.1, the version that it describes. The Zarr/Dask notebook is verified by the core test
suite instead, apart from its local-only Dask client cell; the fit-audit and
distribution-suitability notebooks also run against an offline test store in
that suite. The fire-weather and flood-event demos are manual examples that no
CI job runs.

### Execute the cached energy notebook

Open [energy_demo] for the tutorial, maps, source attribution, and CDS API
instructions. The notebook uses illustrative demand and capacity assumptions,
not actual generation or load. It uses a wind-only production proxy; it does
not reproduce the C3S energy-indicator product.

The documentation gate executes the notebook below through `nbclient`, using
only the committed cache. This runs during `sphinx-build -b doctest`, including
in CI. The HTML build, including Read the Docs, links to the notebook; it does
not execute it. No notebook parser or duplicate tutorial source is required.

```{testcode} energy-notebook
:hide:

from pathlib import Path
import climate_indices
import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

repository = Path(climate_indices.__file__).resolve().parents[2]
notebook_path = repository / "notebooks" / "energy_demo.ipynb"
notebook = nbformat.read(notebook_path, as_version=4)
# Ignore external kernelspecs; use ipykernel from Sphinx's Python environment.
manager = AsyncKernelManager(kernel_spec_manager=KernelSpecManager(kernel_dirs=[]))
client = NotebookClient(
    notebook, km=manager, timeout=180, kernel_name="python3",
    resources={"metadata": {"path": str(notebook_path.parent)}},
)
executed = client.execute(cleanup_kc=True)
assert all(cell.execution_count is not None for cell in executed.cells if cell.cell_type == "code")
```

### Execute the reliability example notebook

Open [reliability_demo] for the worked example from an interruption record to
the result object. The notebook reads the committed synthetic fixture and needs
no download, credentials, or network access. These are distribution-reliability
indices, not resilience metrics; the notebook restates that boundary.

```{testcode} reliability-notebook
:hide:

from pathlib import Path
import climate_indices
import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

repository = Path(climate_indices.__file__).resolve().parents[2]
notebook_path = repository / "notebooks" / "reliability_demo.ipynb"
notebook = nbformat.read(notebook_path, as_version=4)
# Ignore external kernelspecs; use ipykernel from Sphinx's Python environment.
manager = AsyncKernelManager(kernel_spec_manager=KernelSpecManager(kernel_dirs=[]))
client = NotebookClient(
    notebook, km=manager, timeout=180, kernel_name="python3",
    resources={"metadata": {"path": str(notebook_path.parent)}},
)
executed = client.execute(cleanup_kc=True)
assert all(cell.execution_count is not None for cell in executed.cells if cell.cell_type == "code")
```

## Unmaintained notebooks

The notebooks below are not maintained against the current API, and no CI job
executes them. Their data prerequisites differ and are listed per row; several
expect local files that are not in the repository.

| Notebook | What it covers | Data prerequisites | Approximate runtime | Coverage |
| --- | --- | --- | --- | --- |
| [concurrent_shared_memory_example] | Sharing a large array across worker processes with `multiprocessing.shared_memory` | None; synthetic arrays | Not tracked | Not executed; standalone concurrency demo |
| [generate_fitting_parameters_nclimgrid] | Pre-computing SPI gamma fitting parameters for a gridded nClimGrid dataset | A local `nclimgrid_lowres_prcp.nc` at an absolute path | Not tracked | Not executed; local-data workflow notes |
| [muitprocess_spi_nclimgrid] | Gridded SPI from shared-memory multiprocessing over nClimGrid | A local `nclimgrid_lowres_prcp.nc` at an absolute path | Not tracked | Not executed; local-data workflow notes |
| [spi_simple] | Comparing loop-based SPI implementations over an nClimGrid grid | A local `nclimgrid_lowres_prcp.nc` at an absolute path | Not tracked | Not executed and imports removed internals; may not run |
| [visualize_precip_spi] | Mapping CHIRPS precipitation and SPI with cartopy | Local CHIRPS NetCDF files at absolute paths | Not tracked | Not executed; local-data plotting notes |

Runtimes are not tracked because no CI job executes these notebooks.

See {doc}`troubleshooting` for the Zarr/Dask workflow's setup and failure modes,
{doc}`xarray_migration` for the xarray stability guarantees, and
[ADR-0003](https://github.com/monocongo/climate_indices/blob/main/docs/adr/0003-dask-time-dimension-single-chunk.md)
for the single-time-chunk correctness constraint.

[xarray_getting_started]: https://github.com/monocongo/climate_indices/blob/main/notebooks/xarray_getting_started.ipynb
[palmer_indices_xarray]: https://github.com/monocongo/climate_indices/blob/main/notebooks/palmer_indices_xarray.ipynb
[palmer_paper_companion]: https://github.com/monocongo/climate_indices/blob/main/notebooks/palmer_paper_companion.ipynb
[eddi_xarray]: https://github.com/monocongo/climate_indices/blob/main/notebooks/eddi_xarray.ipynb
[icechunk_spi_spei]: https://github.com/monocongo/climate_indices/blob/main/notebooks/icechunk_spi_spei.ipynb
[zarr_dask_spi_spei]: https://github.com/monocongo/climate_indices/blob/main/notebooks/zarr_dask_spi_spei.ipynb
[check_spi_fit]: https://github.com/monocongo/climate_indices/blob/main/notebooks/check_spi_fit.ipynb
[check_distribution_suitability]: https://github.com/monocongo/climate_indices/blob/main/notebooks/check_distribution_suitability.ipynb
[fire_weather_demo]: https://github.com/monocongo/climate_indices/blob/main/notebooks/fire_weather_demo.ipynb
[flood_event_brisbane_2011]: https://github.com/monocongo/climate_indices/blob/main/notebooks/flood_event_brisbane_2011.ipynb
[energy_demo]: https://github.com/monocongo/climate_indices/blob/main/notebooks/energy_demo.ipynb
[reliability_demo]: https://github.com/monocongo/climate_indices/blob/main/notebooks/reliability_demo.ipynb
[concurrent_shared_memory_example]: https://github.com/monocongo/climate_indices/blob/main/notebooks/concurrent_shared_memory_example.ipynb
[generate_fitting_parameters_nclimgrid]: https://github.com/monocongo/climate_indices/blob/main/notebooks/generate_fitting_parameters_nclimgrid.ipynb
[muitprocess_spi_nclimgrid]: https://github.com/monocongo/climate_indices/blob/main/notebooks/muitprocess_spi_nclimgrid.ipynb
[spi_simple]: https://github.com/monocongo/climate_indices/blob/main/notebooks/spi_simple.ipynb
[visualize_precip_spi]: https://github.com/monocongo/climate_indices/blob/main/notebooks/visualize_precip_spi.ipynb
