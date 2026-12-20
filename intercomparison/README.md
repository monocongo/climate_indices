# Intercomparison harness

Runs comparator implementations of one index on identical inputs, each in its own environment,
and records what each one did. Design and decisions: [`docs/research/reference-papers/harness-design.md`](../docs/research/reference-papers/harness-design.md)
(REFIMPL-08, [#1610](https://github.com/monocongo/climate_indices/issues/1610)).

This directory is excluded from the sdist and the wheel and adds no dependency to the package.
CI runs only the offline tests, `tests/test_intercomparison_*.py`; the runs below are manual.

## Rerun the slice (gamma SPI-3, division 0101, `climate_indices`, `xclim` and `spei`)

```bash
uv sync --extra test        # the repository environment: climate_indices, zarr, jsonschema
uv run python intercomparison/run.py --division 0101 --study intercomparison/studies/refimpl-08-slice
```

Use an empty study directory or one with existing harness output. The driver replaces the previous
manifest and bulk output. Do not use the same study directory for concurrent runs.

One command per environment (each reads `<request.json>` and writes `<out_dir>/result.json`). The slice driver runs
every row but `standard_precip` and R `SPEI`, which are explained below the table:

| Environment | Command |
| --- | --- |
| `climate_indices` (repository env) | `uv run python intercomparison/adapters/climate_indices_adapter.py run <request.json> <out_dir>` |
| `xclim` 1.0.0 (own locked env; SPI, SPEI and PET, [details](adapters/xclim/README.md)) | `uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/adapter.py run <request.json> <out_dir>` |
| `spei` (Vonk) 0.8.3 (own locked env; SPI and SPEI, [details](adapters/vonk_spei/README.md)) | `uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/adapter.py run <request.json> <out_dir>` |
| `standard_precip` 2.0.0 (own locked env; SPI and SPEI, not in the slice: [details](adapters/standard_precip/README.md)) | `uv run --locked --project intercomparison/adapters/standard_precip python intercomparison/adapters/standard_precip/adapter.py run <request.json> <out_dir>` |
| R `SPEI` 1.8.1 (own container; SPI, SPEI and PET, not in the slice: [details](adapters/r_spei/README.md)) | `python intercomparison/adapters/r_spei/adapter.py run <request.json> <out_dir>`, after building the image |

The first run of each isolated Python adapter builds its own `.venv` under `intercomparison/adapters/<adapter>/` from its `uv.lock`
(Python 3.12, network needed). `standard_precip` is not in the slice because the slice request names the Thom closed-form
estimator, which it does not have, and it refuses the request; [`slice_ml.py`](adapters/standard_precip/slice_ml.py) runs
the slice's input through it and `xclim` with a maximum-likelihood request instead. R `SPEI` refuses the same estimator;
its fixture `spi_slice_0101_gamma_ubpwm` runs the slice's input with unbiased PWMs.

## Outputs

| Path | Committed | What |
| --- | --- | --- |
| `studies/<study>/manifest.json` | yes | inputs, positions requested, and per implementation the version, effective method, software, platform, wall time, warnings and output SHA-256 |
| `studies/<study>/store.zarr` | no | array `values`, dims (implementation, unit, time) |
| `studies/<study>/work/` | no | the request, the input CSV, and each adapter's `result.json` and series |

For this committed slice, a rerun on the same inputs, at the `harness` commit the manifest records, from a clean tree (`git_dirty` false), on the platform and with the Python and package versions it records, reproduces every `output_sha256` and `checksum_sha256`. Other platforms or NumPy and SciPy versions can change the last bits of a float, and so a hash; compare with a tolerance there. Wall time, platform and `created` are recorded metadata that may differ. A dirty manifest cannot be reproduced from its metadata.
Validate a manifest with `manifest.schema.json`.

## Inputs

| Path | Committed | What |
| --- | --- | --- |
| `inputs/<tier>/provenance.json` | yes | where the tier's inputs came from, and what they do not cover |
| `inputs/<tier>/checksums.json` | yes | per-subset file count and SHA-256 |
| `inputs/t1b/series/*.csv` | yes | monthly station records, rebuilt by `t1b_stations.py`; terms in `inputs/t1b/provenance.json` |
| `inputs/t2/<subset>/provenance.json` | yes | source, terms and one digest for each T2 subset; the data are not committed, and `t2_regional.py verify` checks a copy |
| `inputs/t3/selection.json` | yes | the cells of `T3/global-sample` and each stratum's eligible count and area; `t3_global_sample.py` rebuilds the arrays, which are not committed |
| `inputs/global-scpdsi/sources.json` | yes | URL, size, SHA-256 and retrieval time of each downloaded REFIMPL-47 input (CRU TS 4.10 `pre` and `pet`, the CRU scPDSI product); for the Webb et al. (2000) soil field, not yet downloaded, its URL and the SHA-256 ORNL DAAC publishes; the study pins the same digests |

Here `checksum_sha256` is not the single-directory hash that [`tests/fixture/README.md`](../tests/fixture/README.md) defines: it covers a sorted `shasum` listing of every input file, by repository-relative path. For T1b the listing is by file name, taken inside `inputs/t1b/series/`. `docs/research/reference-papers/inputs.md` gives both recipes. T2 records a file digest and a values digest, which `t2_regional.py` checks. T3 and T4 record content digests, which their scripts define.

## Synthetic inputs (T0)

`synthetic.py` (REFIMPL-11, [#1613](https://github.com/monocongo/climate_indices/issues/1613)) generates the truth and stress cases
from `inputs/t0/grid.json`. The arrays are not committed; [inputs.md](../docs/research/reference-papers/inputs.md) gives the grid,
the rounding rule and the limits of the oracle baseline.

```bash
uv run python intercomparison/synthetic.py write intercomparison/inputs/t0/work   # truth/ and stress/ .npy files
uv run python intercomparison/synthetic.py manifest                              # rewrite inputs/t0/manifest.json (about a minute)
```

A change to the grid or the generator changes `manifest.json` and, for `grid.json`, the checksum in `inputs/t0/provenance.json`.
`tests/test_intercomparison_synthetic.py` regenerates every case and compares its digest, on Linux and macOS in CI.

## Provider adapters (Earth Engine and Climate Engine)

REFIMPL-15, [#1617](https://github.com/monocongo/climate_indices/issues/1617). Both run in the repository environment and
take a request whose `inputs` are empty, because the provider holds the data. Access, units, terms and credentials:
[`docs/earthengine-climate-engine.md`](../docs/earthengine-climate-engine.md).

```bash
uv run --extra earthengine python intercomparison/adapters/gridmet_drought_adapter.py run <request.json> <out_dir>
uv run --extra earthengine python intercomparison/adapters/climate_engine_adapter.py run <request.json> <out_dir>
```

| Adapter | Indices | Positions | Outputs per point `n` | Credential on a cache miss |
| --- | --- | --- | --- | --- |
| `gridmet_drought` | SPI, SPEI, EDDI | `scale` (1, 3, 6, 12 months), `bbox`, `points`, `pentad_shift_days` (0-4) | `drought_p<n>` (one pentad a month) and monthly `precipitation_p<n>`, `reference_et_p<n>`, `alfalfa_et_p<n>` in mm | `EE_PROJECT` and Earth Engine authentication |
| `climate_engine` | SPI, SPEI, EDDI | `accumulation_days`, `points`, `calibration_years`, `comparison_years`, `distribution` (`nonparametric`), `request_cap` | `<index>_p<n>`, at the dates the provider returns | `CE_API_KEY` |

`pentad_shift_days` 0 is the pilot's rule, the last pentad stamped on or before each month end; another value reads each
stamp as that many days later. Which one matches the product's window, and what footprint a Climate Engine point reduces,
are open in [#1570](https://github.com/monocongo/climate_indices/issues/1570); `grid_cells` in the `gridmet_drought`
result gives the cell centres to request.

**Call budget.** A request carries at most two coordinates, one variable and one accumulation (about 93-129 s each). The
planner prints how many requests are cached and how many it will send, and refuses a plan over `request_cap` before
sending any. The cap counts HTTP attempts, so retries spend it. The API allows 200 requests an hour, 300 a day and 3,000 a
month; the cap is per run.

**Cache.** `intercomparison/cache/` (git-ignored), keyed by the SHA-256 of the request, without the key. Provider
responses are never committed, and neither are an adapter's output series, which are provider values: point `out_dir`
outside the repository or under `studies/<study>/work/`. The products are live: a result records the Earth Engine asset
revision, or the Climate Engine fetch date, and a SHA-256 over the values read. A cached value stays as first read
until its file leaves the cache. Earth Engine also checks the request and grid coordinates on a cache hit. If an older
Earth Engine cache file fails this check, move it out of the cache before you read the product again.

To reproduce the pilot's reference A (its bounding box) and reference B (its three points) through the adapters, 24
Climate Engine requests on an empty cache and none afterwards:

```bash
uv run --extra earthengine python intercomparison/studies/refimpl-15-providers/reproduce.py
```

It writes derived figures to `intercomparison/studies/refimpl-15-providers/reproduction.json` and exits 1 on a difference over 1e-10 from
the committed `pilot-metrics.json`.

## Metrics

`metrics.py` implements the measures of the [evaluation protocol](../docs/research/reference-papers/protocol.md)
(REFIMPL-16, [#1618](https://github.com/monocongo/climate_indices/issues/1618)): one function per row of its Measure reference,
each naming its row. It needs NumPy and SciPy only. `write_metrics` and `read_metrics` validate a results document against
`metrics.schema.json` and need `jsonschema`; build each entry with `record`. JSON `null` stands for an undefined (NaN)
value and the string `"inf"` or `"-inf"` for an infinity. Load it the way `run.py` loads `contract.py`:

```python
import sys

sys.path.insert(0, "intercomparison")
import metrics

metrics.difference_class(
    [0.0, -0.5], [0.05, -0.4]
)  # {"class": <one of the protocol's difference classes>, "d": max|a - b|}
```

To recompute the Earth Engine pilot's reference A figures through these measures (pooled pairs, the eleven-class scale and
the pilot's `lower_inclusive` rule), with Earth Engine credentials as the pilot documents:

```bash
uv run --extra earthengine scripts/earthengine_climate_engine_pilot.py --check-metrics-library
```

It writes nothing. It fails if the library and the pilot's own `comparison_metrics` disagree on the same arrays, and prints
each figure's difference from the committed `pilot-metrics.json` (a new collection revision moves those, not the library).
