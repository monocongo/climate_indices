# How to contribute

Thanks for helping improve `climate_indices`. Keep contributions focused,
tested, and easy to review.

## Development workflow

This project uses trunk-based development. `main` is the trunk and should always
be releasable.

1. Start from an updated `main`:
   ```bash
   git switch main
   git pull --ff-only origin main
   ```
2. Create a short-lived branch:
   ```bash
   git switch -c feature/<short-topic>
   ```
3. Make focused changes with tests and docs when needed.
4. Run local validation.
5. Open a pull request into `main`.
6. The maintainer merges after review and passing CI. Contributors and coding
   agents open PRs but never merge them.

Use these branch prefixes:

- `feature/<topic>` for user-visible features
- `fix/<topic>` for bug fixes
- `docs/<topic>` for documentation-only changes
- `chore/<topic>` for maintenance
- `perf/<topic>` for performance work
- `refactor/<topic>` for behavior-preserving restructuring
- `test/<topic>` for test-only changes
- `ci/<topic>` for workflow changes
- `hotfix/<topic>` for urgent release fixes

Avoid long-lived `release/*` branches. Maintenance branches for older supported
versions require maintainer approval.

## Coding conventions

We optimize for readability and scientific reproducibility:

- Indent using four spaces.
- Use underscores instead of camelCase.
- Prefer explicit, descriptive names over abbreviations.
- Keep changes scoped to one issue or topic.
- Do not mix functional changes with unrelated whitespace cleanup.
- Add type hints and Google-style docstrings for public functions.
- Add tests for new behavior and bug fixes.

## Fire-weather scope

`climate_indices` accepts meteorological and climatological fire-weather
indices; operational fire-danger and fire-behavior modeling is out of scope.
The exact boundary, the criteria for a future `fire_weather_indices` sibling
repository, and concrete in-scope and out-of-scope examples are in
[the fire subsystem design](docs/design/fire-subsystem.md#scope-and-boundary).
Point an out-of-scope proposal there rather than dismissing it: it is a
candidate for that sibling, not a rejection on merit.

## Flood and wet-extreme scope

`climate_indices` accepts meteorological and climatological wetness indices;
hydrologic and hydraulic modeling, inundation mapping, and flood-frequency
analysis of discharge are out of scope. The ETCCDI precipitation extremes
(Rx1day, Rx5day, R95pTOT) are also out of scope because `xclim` already
implements them. The exact boundary, the five criteria for a future sibling
repository, and the WAP/SWAP and snowmelt exclusions are in
[the flood subsystem design](docs/design/flood-subsystem.md#scope-and-boundary).
Point an out-of-scope proposal there rather than dismissing it: until the
criteria are met, it is a candidate for that sibling, not a rejection on merit.

## Energy scope

`climate_indices` accepts the climate-driven component of energy supply and
demand — degree days, hub-height wind, capacity factors, and standardized energy
indices — not calibrated demand or generation models, wind bias adjustment, or
spatial aggregation to administrative units. The exact boundary, the five
criteria for a future sibling repository, and the no-new-dependency rule are in
[the energy subsystem design](docs/design/energy-subsystem.md#scope-and-boundary).
The degree-day and wind-profile formulas deliberately overlap with `xclim`.
The PV transform uses the reference configuration in
[#1176](https://github.com/monocongo/climate_indices/issues/1176).
`xclim`, `pvlib`, and `windpowerlib` remain documented alternatives and validation
references, not dependencies. Point an out-of-scope proposal there rather than
dismissing it: it is a candidate for that sibling, not a rejection on merit.

## Power-system reliability scope

`climate_indices` accepts deterministic power-distribution reliability indices
computed from an outage or interruption record plus a served-customer count:
SAIFI, SAIDI, CAIDI, MAIFI and MAIFI_E, ASAI, and outage counts.
The scope also includes a seeded Monte Carlo path over supplied component data,
with series and parallel aggregation only. Network topology resolution and
customer connectivity, AC/DC power flow, protection coordination and
recloser-sequence modelling, cascading-failure and
weather-to-failure models, restoration and crew dispatch, regulatory report
formats, and annualization of partial periods are out of scope. The exact
boundary, the module and unit conventions, the sustained/momentary threshold,
and the MAIFI flavour are in
[ADR-0026](docs/adr/0026-reliability-module-api-and-conventions.md).

A separate repository becomes justified when two or more of these are true:

1. An implementation requires resolving network topology or customer
   connectivity.
2. An implementation requires AC or DC power flow, protection coordination, or
   recloser-sequence modelling.
3. The reliability code exceeds roughly 30 percent of the package's source
   volume.
4. Reliability-specific dependencies would be forced on all `climate_indices`
   users.
5. The release cadence needs to diverge.

Until two hold, an out-of-scope reliability proposal is a candidate for that
sibling, not a rejection on merit.

## Documentation audience

Everything on the published site is for users and contributors of the shipped
library, and every page under `docs/` is either published or internal:

- **Published** pages serve exactly one reader need: tutorial (learning),
  how-to guide (doing a job), reference (looking something up), or
  explanation (understanding). Markdown sources are enabled, but pages join
  the site as tickets wire them into navigation and links; a published page
  not yet wired in stays in `exclude_patterns` so it cannot render
  half-linked.
- **Internal** pages are working notes — agent guidance, design and planning
  scratch, research — that stay in the repository without being published.

The split exists so the site teaches one version of the truth. Working notes
move with the code, are addressed to maintainers, and would otherwise reach
readers as competing instructions. Because a Markdown suffix publishes every
page it can find, pages are excluded by path in `docs/conf.py`
(`exclude_patterns`), not by convention: internal pages are never built into
the site. A published page stays excluded until it is wired into navigation: a
link to an excluded page fails the warnings-as-errors build, and the
release-integrity test rejects a published page parked in a hidden toctree, so
publishing a page and adding it to its section toctree happen together. When a
page is added or moves
between audiences, update that exclusion list and this section in the same
change.

Current assignments (the context map and validation status live at the
repository root — `CONTEXT-MAP.md`, `VALIDATION.md` — and the core-library
vocabulary at `src/climate_indices/CONTEXT.md`):

- Router: `docs/index.md` (the homepage routes into the four sections below)
- Tutorial: `docs/tutorials.md`, `docs/quickstart.md`
- How-to guide: `docs/how-to.md`, `docs/workflow-examples.md`,
  `docs/choosing-parameters.md`, `docs/writing-outputs.md`,
  `docs/standardized-hydrologic-indices.md`,
  `docs/hydropower-precipitation-proxy.md`, `docs/compound-hazards.md`,
  `docs/earthengine-climate-engine.md`, `docs/troubleshooting.md`,
  `docs/xarray_migration.md`, `docs/performance.md`,
  `docs/development-guide.md`, `docs/contribution-guide.md`,
  `docs/deployment-guide.md`, `docs/release-process.md`
- Reference: `docs/reference.md`, `docs/release-notes-*.md`, `docs/algorithm-reference.md`,
  `docs/rust-numerical-contract.md`, `docs/data_requirements.md`, `docs/error-reference.md`, `docs/deprecations/`,
  `docs/xarray_compatibility.md`,
  `docs/research/nclimgrid-acquisition-and-redistribution.md` (the
  troubleshooting guide sends readers there for source provenance and
  attribution),
  `src/climate_indices/CONTEXT.md`, `VALIDATION.md`
- Explanation: `docs/explanation.md`, `docs/algorithms.md`,
  `docs/wildfire_applications.md`, `docs/flood_applications.md`,
  `docs/energy_applications.md`, `docs/reliability_applications.md`,
  `docs/licensing.md`, `docs/adr/`
  (including the approved reliability design in ADR-0026),
  `docs/ai-assisted-development.md`,
  `docs/algorithm_refs/`, `docs/architecture.md`,
  `docs/project-overview.md`, `docs/floating_point_best_practices.md`,
  `docs/pre-registration.md`
- Internal: `docs/agent/`, `docs/audits/`, `docs/design/`,
  `docs/research/fire-indices-cli-approach.md`,
  `docs/research/interactive-climate-explorer-landscape.md`,
  `docs/research/dri-wrcc-scpdsi-assessment.md`,
  `docs/research/flood-oracle-survey.md`,
  `docs/research/energy-oracle-survey.md`,
  `docs/research/chm-drought-recipe-audit.md`,
  `docs/research/import-cycle-investigation.md`,
  `docs/research/earthengine-climate-engine-pilot.md`,
  `docs/research/maifi-event-grouping.md`,
  `docs/research/major-event-day-conventions.md`,
  `docs/research/reference-papers/`,
  `docs/explorer/`, `docs/architecture-deepening-review-*.md`,
  `docs/ai-assisted-development-report-*.md`, `docs/release-story-notes.md`,
  `docs/test_fixture_management.md`, `CONTEXT-MAP.md`
- Published URL-retention orphan: `docs/pypi_release.md` (`orphan: true`; kept
  only so the previously published `pypi_release.html` URL resolves)

Build infrastructure (`docs/conf.py`, `docs/Makefile`, `docs/make.bat`,
`docs/_static/`, `docs/_templates/`) is not page content and is outside this
split.

### Markdown authoring conventions

Every page source is a Markdown file under `docs/`, rendered by Sphinx through
MyST-Parser (`docs/conf.py` sets `source_suffix = ".md"`, so an RST file left in
the tree is silently absent from the site). The conventions a page has to
follow to build:

- **Directives** use the fenced form: admonitions as `:::{note}` / `:::{warning}`,
  block directives as ```` ```{list-table} ```` / ```` ```{toctree} ````.
  reStructuredText directives and roles (`.. note::`, `:doc:`) do not render in
  Markdown — they stay as literal text — so a page that still carries one is an
  unfinished conversion.
- **Autodoc** stays inside `{eval-rst}` blocks, because autodoc emits
  reStructuredText and MyST would otherwise render the generated markup
  literally.
- **Cross-links**: `` {doc}`troubleshooting` `` links another published page by
  its source path (no suffix); domain roles such as
  `` {func}`climate_indices.drought.palmer.pdsi` `` resolve through autodoc, so they
  have to name a module path the reference page documents — an unresolved role
  renders as plain code and does not fail the gate. Section links use heading
  anchors (`#some-heading`, provided by `myst_heading_anchors`), and a page
  that is published to the site links repository-root files by absolute GitHub
  URL, since they are not Sphinx source documents.
- **Runnable examples**: examples the docs gate executes are `testsetup`,
  `testcode`, `doctest`, and `testcleanup` blocks; the build runs
  `sphinx-build -b doctest` and fails on a failing example. Shell commands go
  in fenced ```` ```bash ```` blocks, which are not executed.

### Architecture decision records

`docs/adr/` is published, so each record must distinguish implemented code from
approved designs. Readers must be able to tell whether named symbols exist in
the library. Every record therefore opens with a `## Status` line naming its standing:

- `Approved for implementation` — the maintainer approved the design, but some
  or all of its implementation is pending. Identify unimplemented APIs and link
  their tracking issues. Update the implementation status as those issues land.
  Promote the record to `Accepted` when the described implementation exists.
- `Accepted` — the record describes the code as it is. Use this for implemented
  decisions, not approval of future APIs.
- `Amended` — the decision stands, but the record's text needed correcting: a
  symbol was renamed, a module became a package, a deferral completed, or a claim
  the code contradicts. Correct the detail in place and name what moved it — the
  change and its commit or issue — or, when the text was never accurate, the code
  that contradicts it. An amendment corrects names and facts and keeps the
  reasoning that led to the decision legible; it does not rewrite it.
- `Superseded by ADR-NNNN` — a newer record replaces this one in whole. Leave the
  superseded text as written and name the replacing record.

A record whose stale name is corrected without a status is the failure this
convention exists to prevent: a reader cannot tell a past decision from a
present-tense claim. A change that makes an existing record stale updates its
text and its status together.

## Local validation

Run the checks that CI expects before opening a PR:

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run --locked ty check
uv run pytest
```

For changes under `crates/` or to the native dispatch in `src/climate_indices/compute.py`,
also run the Rust gate listed in [`AGENTS.md`](AGENTS.md) (cargo fmt, clippy, docs, and test,
plus the native parity tests with the extension built). The porting checklist in
[`docs/development-guide.md`](docs/development-guide.md#porting-a-kernel-to-rust)
walks through adding a kernel.

Everything else is pure Python: `uv sync --group dev` and the four checks above need
no Rust toolchain, and without one the native parity suites skip rather than fail.
That skip is a false green for a change to a ported kernel, so install the toolchain
and build the extension before relying on those tests. Both are a one-time,
two-command step for someone who has never used Rust:
[Install the Rust toolchain](docs/development-guide.md#install-the-rust-toolchain).

For documentation changes, run the published-docs gate locally:

```bash
uv run --extra docs sphinx-build -E -b html -W --keep-going docs docs/_build/html
uv run --extra docs sphinx-build -E -b doctest docs docs/_build/doctest
```

If your change touches release automation or packaging, also run:

```bash
uv run pytest tests/test_release_integrity.py
```

## Pull request expectations

Before submitting:

- Tests pass locally.
- Formatting, linting, and type checking pass.
- Documentation is updated when behavior or workflows change.
- The PR targets `main`.
- The PR description explains what changed and links related issues.
- No unrelated files are included.
- No AI/tool attribution in commit messages or PR/MR descriptions — no
  `Co-Authored-By: Claude...`, `Claude-Session:`, "Generated with Claude
  Code", or similar. Attribute authorship to the human author only, even if
  a tool's own template or session reminder suggests otherwise.

If a reviewer asks for changes, push follow-up commits to the same branch. You
do not need to close and recreate the PR.

## Releases

Releases are maintainer-owned and tag-based. Contributors should not create or
push release tags unless explicitly approved. See
[`docs/release-process.md`](docs/release-process.md) for the maintainer runbook.
