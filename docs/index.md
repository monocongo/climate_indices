[![Build](https://github.com/monocongo/climate_indices/workflows/tests/badge.svg)](https://github.com/monocongo/climate_indices/actions)
[![Coverage](https://coveralls.io/repos/github/monocongo/climate_indices/badge.svg?branch=main)](https://coveralls.io/github/monocongo/climate_indices?branch=main)
[![Quality](https://api.codacy.com/project/badge/Grade/48563cbc37504fc6aa72100370e71f58)](https://www.codacy.com/app/monocongo/climate_indices?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=monocongo/climate_indices&amp;utm_campaign=Badge_Grade)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-green.svg)](https://opensource.org/licenses/BSD-3-Clause)
![Python | 3.11-3.15](https://img.shields.io/badge/Python-3.11--3.15-blue?logo=python)

# Climate Indices in Python

`climate_indices` implements published methods for drought, fire weather,
flood potential, and energy. It also computes power-system reliability
indices and compound-hazard statistics. Most index functions accept NumPy
arrays and Dask-backed xarray grids. See the {doc}`project-overview` for
the methods, inputs, and evidence behind each family.

Start with the section that matches what you need.

```{toctree}
:maxdepth: 1

tutorials
how-to
reference
explanation
```

:::{note}
**Upgrading to 3.0.0?** 3.0.0 ships breaking changes to daily xarray calendar
alignment, the NumPy gridded input shape guard, the PCI February calculation,
periodicity argument validation, and the gamma probability of zero. See {doc}`deprecations/api-changes` for what each
one changes and how to adapt, and
[CHANGELOG.md](https://github.com/monocongo/climate_indices/blob/main/CHANGELOG.md)
for the full release history.
:::

## Versions

| Component | Version | Support |
| --- | --- | --- |
| `climate_indices` (Python) | {sub-ref}`release` | Python 3.11–3.15 |
| `climate-indices` (Rust crate) | 0.1.1 | Rust 1.85 or later |

This documentation uses the Python version from `pyproject.toml`, shown above.
See [PyPI](https://pypi.org/project/climate-indices/) for published Python releases.
The Rust crate follows its own `0.x` track, independent of the Python distribution
version; see its
[changelog](https://github.com/monocongo/climate_indices/blob/main/crates/climate-indices/CHANGELOG.md)
for published versions.
