# Deployment Guide

## Docker Deployment

### Building the Container
```bash
docker build -t climate_indices:X.Y.Z .
```

### Running the Container
```bash
docker run -v "$(pwd)/data:/data" climate_indices:X.Y.Z \
    --index spi \
    --periodicity monthly \
    --scales 6 \
    --netcdf_precip /data/precip.nc \
    --var_name_precip prcp \
    --calibration_start_year 1981 \
    --calibration_end_year 2010 \
    --output_file_base /data/spi
```

### Dockerfile Overview
```dockerfile
# Multi-stage build
FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock hatch_build.py ./
COPY README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY docs/licensing.md ./docs/licensing.md
COPY src/ ./src/
RUN uv sync --frozen --no-dev

FROM python:3.14-slim
RUN apt-get update && apt-get install -y libhdf5-dev libnetcdf-dev
COPY --from=builder /app/.venv /app/.venv
COPY src/ ./src/
USER climate  # Non-root user
ENTRYPOINT ["python", "-m", "climate_indices"]
```

## CI/CD Pipelines

### 1. Unit Tests Workflow (`unit-tests-workflow.yml`)

**Trigger**: Pull requests to `main`, pushes to `main`, merge groups, a weekly
schedule (Mondays), and manual dispatch

**Core test matrix** (`pytest -n auto`, split across two jobs):
- `test` (every event): ubuntu-latest on Python 3.11, 3.12, 3.13, 3.14, and 3.15,
  plus macOS on 3.14
  (the 3.15 leg builds `pyyaml`, `numcodecs`, `h5py` and `lz4` from source until they ship cp315 wheels)
- `test-full` (everything except pull requests): macOS on Python 3.11

`uv.lock` resolves three dependency stacks (3.11; 3.12 through 3.14, which
install identical packages; and 3.15, which moves to numpy 2.5 and scipy 1.18),
yet interpreter behavior differs, so a pull request still exercises every
supported minor on Linux. Together the two jobs cover every supported Python on
Linux and, on macOS, the minimum and the newest Python whose dependencies all
ship wheels (3.14), and `tests/test_release_integrity.py` enforces that the two never
overlap and never drop a supported version.

Single-owner jobs run once per event: `lint` (ruff, ty), `docs`, `validation`
(3.12), `meta` (repo checks, 3.11), `test-minimum-deps` (3.11), `notebooks`,
`security-audit`, and `docker` (builds the image and runs its `--help`).

Three Rust jobs run on every event next to the pure-Python legs: `rust` (cargo
fmt, clippy, and tests), `test-native` (the core suite with the extension built and
`CLIMATE_INDICES_REQUIRE_NATIVE=1`, on Linux 3.11, 3.14 and 3.15 and macOS 3.14, a subset of the `test` legs), and
`native-wheel` (maturin wheels at Python 3.11 and 3.14 on Linux and macOS, plus a
Windows 3.14 smoke build, each installed and checked outside the checkout). They
validate wheels but publish nothing. The `test-native` 3.11 and 3.14 legs also
install the `aws` extra, so the raster tests run there. See `docs/architecture.md`
§ *Optional Rust Backend*.

**Steps** (each test leg):
1. Checkout code
2. Setup Python and uv
3. Install dependencies: `uv sync --locked --dev --no-build` (wheels only; no
   source builds). The Linux 3.15 leg is the exception: it installs `libhdf5-dev` and
   runs `uv sync --locked --dev`, building `pyyaml`, `numcodecs`, `h5py` and `lz4`
   from source
4. Run core tests: `pytest -n auto` (validation and repo checks are excluded;
   their own jobs run them)

### 2. Release Workflow (`release.yml`)

**Trigger**: Git tag push (vX.Y.Z)

**Steps**:
1. Checkout the tagged commit
2. Validate exact `vX.Y.Z` tag format
3. Run linting, formatting checks, type checking, tests, release integrity
   tests, and security audit
4. Validate the tag version matches `pyproject.toml`
5. Build the pure-Python distribution with `python -m build`
   - Wheel: `climate_indices-X.Y.Z-py3-none-any.whl`
   - Source dist: `climate_indices-X.Y.Z.tar.gz`
6. Build the five binary wheels that carry `climate_indices._native` with maturin:
   manylinux\_2\_28 x86-64 and aarch64, macOS arm64 and x86-64, and Windows x86-64.
   They are abi3 (`cp311-abi3-*`), so each one installs on every supported Python
   (3.11 through 3.15); musllinux is not published
7. Validate package metadata: `twine check dist/*`
8. Install the artifacts outside the checkout: `wheel-check` installs each platform
   wheel on the platform it was built for, asserts pip prefers it over the pure wheel,
   and asserts SPI dispatches to the Rust kernels; `no-rust-install` installs the pure
   wheel with `cargo` and `rustc` removed from `PATH`, rebuilds the sdist, and runs the
   core suite against the installed package on Python 3.11 and 3.14
9. Publish every artifact to PyPI using trusted publishing (OIDC, no `PYPI_API_TOKEN`)
10. Create the GitHub Release
11. `release` environment requires manual approval before publish

**Release Process**:
```bash
# 1. Merge a release PR that updates pyproject.toml and CHANGELOG.md
# 2. After approval, tag from main
git switch main
git pull --ff-only origin main
git tag -a vX.Y.Z -m "Release vX.Y.Z"
git push origin vX.Y.Z

# 3. GitHub Actions automatically:
#    - Runs validation
#    - Builds packages
#    - Runs twine checks
#    - Uploads to PyPI (trusted publishing)
#    - Creates the GitHub Release
```

### 3. Benchmarks Workflow (`benchmarks.yml`)

**Trigger**: Pull requests targeting `main`, manual dispatch

**Steps**:
1. Checkout code
2. Setup Python and uv
3. Install dependencies: `uv sync --group dev`
4. Run benchmarks, excluding the flood file, on the pure-Python paths: `pytest -m benchmark --benchmark-enable --ignore=tests/test_benchmark_flood.py --benchmark-json=benchmark-results.json --benchmark-columns=mean,stddev,rounds`
5. Install the Rust toolchain and build the extension: `maturin develop --release --locked`
6. Run the flood benchmarks, Rust against Python, with `CLIMATE_INDICES_REQUIRE_NATIVE=1`; results go to `flood-benchmark-results.json`
7. Store both result files as an artifact
8. Compare both result files against baseline when `.benchmarks/baseline.json` exists

**Benchmark Results**:
- Stored in GitHub Actions artifacts
- JSON format for historical tracking
- Regression detection via comparison

## PyPI Distribution

### Package Metadata
- **Name**: `climate_indices`
- **Version**: Defined in `pyproject.toml`
- **License**: BSD 3-Clause
- **Python**: >=3.11,<3.16

### Installation
```bash
# From PyPI, with the optional Rust backend where a platform wheel is published
pip install climate_indices

# With uv
uv pip install climate_indices

# Specific version
pip install "climate_indices==X.Y.Z"
```

Linux x86-64 and aarch64 (manylinux_2_28, so glibc 2.28 or newer), macOS arm64 and Intel,
and Windows x86-64 have a wheel that contains the optional Rust acceleration backend;
every other platform, including a Linux system with older glibc, installs the
pure-Python `py3-none-any` wheel, and every computation then runs the Python
implementation. Both are the same version and the same public API. Force the pure wheel
on a platform that has a binary wheel, or build it from the sdist:
```bash
pip install --no-binary climate_indices climate_indices
```
Check which backend is installed with `python -c "import climate_indices._native"`: the
import fails only when the extension is absent, which is not an error
(ADR-0018 in `docs/adr/`).

### Package Contents
**Included**:
- `src/climate_indices/` - All source code
- `LICENSE` contains the primary BSD 3-Clause license.
- `THIRD_PARTY_NOTICES.md` contains the third-party notices and license texts.
- `docs/licensing.md` contains the licensing history and original NOAA public-domain notice.
- `README.md` - Package description

Source distributions retain the listed legal-document paths.
Wheels store all three legal documents under `<distribution>.dist-info/licenses/`,
preserving their relative paths, including `docs/licensing.md`.

The binary wheels add the compiled extension (`climate_indices/_native.abi3.so`, or
`_native.pyd` on Windows); the `py3-none-any` wheel and the sdist contain only the
`_native.pyi` type stub, so both install and run without a Rust toolchain.

**Excluded** (defined in `pyproject.toml`):
- `tests/` - Test suite
- `docs/` - Documentation source, except the legal document `docs/licensing.md`
- `notebooks/` - Jupyter notebooks
- `.github/` - CI/CD workflows
- `.venv/` - Virtual environment
- Cache directories

### Build Configuration
```toml
[build-system]
requires = ["hatchling>=1.27.0"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
exclude = ["tests/", "docs/", "notebooks/"]

# Builds the published platform wheels and, for developers, `maturin develop`
[tool.maturin]
manifest-path = "crates/climate-py/Cargo.toml"
python-source = "src"
module-name = "climate_indices._native"
```

## ReadTheDocs Deployment

### Documentation Hosting
- **URL**: [https://climate-indices.readthedocs.io/](https://climate-indices.readthedocs.io/)
- **Source**: `docs/*.md` (Sphinx)
- **Build**: Automatic on push to `main`
- **Versions**: Tracks git tags

### Build Configuration
```python
# docs/conf.py
project = "climate_indices"
# version and release are read from pyproject.toml

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages',
    'myst_parser',
]

# Markdown is the only page source format (RST retired in 3.0.0)
source_suffix = ".md"
```

## Dependency Management

### Lockfile (uv.lock)
- **Purpose**: Reproducible builds
- **Update**: `uv lock` (run after pyproject.toml changes)
- **Commit**: Yes, commit to repository

### Dependency Groups
```toml
[project]
# Core runtime dependencies
dependencies = [
    "scipy>=1.15.3",
    "xarray>=2025.8.0",
    "dask>=2025.7.0",
    "structlog>=24.1.0",
]

[dependency-groups]
dev = [
    "pytest>=8.4.1",
    "ruff>=0.12.7",
    "ty>=1.1.0",
]
```

## Monitoring and Observability

### Structured Logging

Importing `climate_indices` leaves the application's logging settings intact.
Call `configure_logging()` to add a standard error handler and set the root
level. Existing console handlers can produce duplicate output.

```{testsetup} deployment-logging
import logging

_root = logging.getLogger()
_previous_level = _root.level
_previous_handlers = _root.handlers[:]
```

```{testcode} deployment-logging
from climate_indices import configure_logging
import logging

configure_logging(
    log_format="json",  # For log aggregators
    log_level=logging.INFO,
)
```

```{testcode} deployment-logging
:hide:

import logging

_root_logger = logging.getLogger()
assert _root_logger.level == logging.INFO
assert type(_root_logger.handlers[-1].formatter.processors[-1]).__name__ == "JSONRenderer"
```

```{testcleanup} deployment-logging
from climate_indices.logging_config import _reset_logging_for_testing

_root.handlers = _previous_handlers
_root.setLevel(_previous_level)
_reset_logging_for_testing()
```

Logs go to standard error; redirect it to write them to a file.

### Performance Metrics
- Memory usage monitoring via `check_large_array_memory()`
- Logged in structured format

### Coverage Tracking
- **Service**: No external upload step in current GitHub Actions workflows
- **Target**: >90% line coverage
- **Verification**: Enforced via test suite execution in CI

---

See {doc}`architecture` for system design and {doc}`development-guide` for local development setup.
