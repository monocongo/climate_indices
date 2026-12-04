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
every row but `standard_precip`, which is explained below the table:

| Environment | Command |
| --- | --- |
| `climate_indices` (repository env) | `uv run python intercomparison/adapters/climate_indices_adapter.py run <request.json> <out_dir>` |
| `xclim` 1.0.0 (own locked env; SPI, SPEI and PET, [details](adapters/xclim/README.md)) | `uv run --locked --project intercomparison/adapters/xclim python intercomparison/adapters/xclim/adapter.py run <request.json> <out_dir>` |
| `spei` (Vonk) 0.8.3 (own locked env; SPI and SPEI, [details](adapters/vonk_spei/README.md)) | `uv run --locked --project intercomparison/adapters/vonk_spei python intercomparison/adapters/vonk_spei/adapter.py run <request.json> <out_dir>` |
| `standard_precip` 2.0.0 (own locked env; SPI and SPEI, not in the slice: [details](adapters/standard_precip/README.md)) | `uv run --locked --project intercomparison/adapters/standard_precip python intercomparison/adapters/standard_precip/adapter.py run <request.json> <out_dir>` |

The first run of each adapter builds its own `.venv` under `intercomparison/adapters/<adapter>/` from its `uv.lock`
(Python 3.12, network needed). `standard_precip` is not in the slice because the slice request names the Thom closed-form
estimator, which it does not have, and it refuses the request; [`slice_ml.py`](adapters/standard_precip/slice_ml.py) runs
the slice's input through it and `xclim` with a maximum-likelihood request instead.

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

Here `checksum_sha256` is not the single-directory hash that [`tests/fixture/README.md`](../tests/fixture/README.md) defines: it covers a sorted `shasum` listing of every input file, by repository-relative path. For T1b the listing is by file name, taken inside `inputs/t1b/series/`. `docs/research/reference-papers/inputs.md` gives both recipes.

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

metrics.difference_class([0.0, -0.5], [0.05, -0.4])  # {"class": <one of the protocol's difference classes>, "d": max|a - b|}
```

To recompute the Earth Engine pilot's reference A figures through these measures (pooled pairs, the eleven-class scale and
the pilot's `lower_inclusive` rule), with Earth Engine credentials as the pilot documents:

```bash
uv run --extra earthengine scripts/earthengine_climate_engine_pilot.py --check-metrics-library
```

It writes nothing. It fails if the library and the pilot's own `comparison_metrics` disagree on the same arrays, and prints
each figure's difference from the committed `pilot-metrics.json` (a new collection revision moves those, not the library).
