# Cross-cutting index patterns are verified by behavior, not source greps

## Status

Amended for [#1759](https://github.com/monocongo/climate_indices/issues/1759):
ty replaced mypy as the type checker, so the overload checks this record relies on
run under `uv run --locked ty check`. Three `percentage_of_normal` overloads
suppress ty's `inconsistent-overload-implementation` check, because a decorator
translates their legacy keywords before the implementation binds.

v2.4.0 shipped NFR-PATTERN-COVERAGE — 42 compliance points, seven indices × six
canonical patterns — checked by `tests/test_pattern_compliance.py`. That suite
asserted on source text (`"calculation_started" in source`), AST node counts
(`@overload` decorator counts), and the contents of the test suite itself
(`"test_spi_" in test_property_based.py`). Those are lint/process assertions, not
behavior: they fail for more than one reason, they break on any rename that
preserves behavior, and they ran in every version/distro job until #938 narrowed
them to a single meta job. The six patterns
remain the package's cross-cutting contract; how it is verified changed.

## Decision

`tests/test_pattern_compliance.py` is deleted as a pytest suite. Nothing replaces
the source-text, AST-count, or test-file-content assertions: "the source contains
this string" is not evidence about the public API, and the #908 epic's testing
decisions forbid asserting log prose and private call order.

The 42-point NFR list is preserved here for audit. Seven indices, six patterns:

| Index | Source function | CF registry key | `typed_public_api` name |
| --- | --- | --- | --- |
| SPI | `indices.spi` | `spi` | `spi` |
| SPEI | `indices.spei` | `spei` | `spei` |
| PET Thornthwaite | `eto.eto_thornthwaite` | `pet_thornthwaite` | `pet_thornthwaite` |
| PET Hargreaves | `eto.eto_hargreaves` | `pet_hargreaves` | `pet_hargreaves` |
| PNP | `indices.percentage_of_normal` | `percentage_of_normal` | `percentage_of_normal` |
| PCI | `indices.pci` | `pci` | `pci` |
| Palmer | `palmer.pdsi` | per-output keys (`pdsi`, `phdi`, `pmdi`, `z_index`) | `pdsi` — returns an `xr.Dataset` of the four outputs (#1016); scPDSI stays NumPy-only |

Patterns: xarray adapter, `typed_public_api` overloads, CF metadata registry
entry, structlog lifecycle logging, structured exceptions, property-based tests.

Each pattern is now verified as follows:

| Pattern | Verification |
| --- | --- |
| xarray adapter | `tests/test_typed_public_api.py`, `tests/test_xarray_adapter.py`, `tests/test_xarray_equivalence.py`, `tests/test_pci_xarray.py`, `tests/test_pnp_xarray.py` — DataArray in, DataArray out, values equal the NumPy path; `tests/test_spatial_kernel.py::TestSpatialPalmerKernel` covers `pdsi`'s Dataset output |
| `typed_public_api` overloads | `tests/test_typed_public_api.py` exercises the NumPy and DataArray overloads for SPI and SPEI; `tests/test_pci_xarray.py` and `tests/test_pnp_xarray.py` exercise the PCI and PNP DataArray paths; the PET typed wrappers are exercised for callability only, in `tests/test_release_integrity.py`. `uv run --locked ty check` rejects an overload set whose implementation is inconsistent, and the `assert_type()` calls in that file fail if an overload for SPI, SPEI, KBDI, or HWDI is deleted or reordered (#916). Overload sets without `assert_type()` coverage (EDDI, PNP, PCI, percentage-of-normal, the PET wrappers, `pdsi`) are still not caught — ty only checks overloads that exist, and the deleted suite's AST count for "every index declares at least two" is deliberately not replaced |
| CF metadata registry | `tests/test_cf_metadata.py` (keys and required fields); `tests/test_xarray_adapter.py` asserts registry metadata lands on output DataArrays |
| structlog lifecycle logging | `tests/test_observability.py` asserts `calculation_started`/`calculation_completed` are emitted with index context for SPI, SPEI, PNP, PET, PCI, ETo Hargreaves, EDDI, Palmer PDSI, and Palmer scPDSI, asserts the all-missing early-return paths complete, and asserts `calculation_failed` on the failure paths. These assert emitted events, not source text. Palmer's `calculation_failed` event carries only `duration_ms`, with no error context; that pre-existing divergence is not asserted. The #915 consolidation absorbed the two suites this row previously named |
| structured exceptions | `tests/test_exceptions.py` (hierarchy and catchability) plus the per-index `InvalidArgumentError` assertions in `tests/test_input_validation.py`, `tests/test_indices.py`, and `tests/test_eto.py` |
| property-based tests | `tests/test_property_based.py` (Hypothesis) is itself the evidence; the suite is run, not grepped |

Two conventions the deleted suite's data recorded, restated accurately: PET
lifecycle logging is emitted by the `indices.pet()` wrapper rather than
`eto.eto_thornthwaite()` itself, and Palmer's xarray path is PDSI-only:
`climate_indices.pdsi()` landed in #1016 under ADR-0011 and returns a Dataset of
the four standard outputs, while scPDSI stays NumPy-only. The deleted suite's
comment describing a manual `palmer_xarray` wrapper described a TODO in
`palmer.py`, not an implementation; ADR-0001's separate-decision requirement was
met by ADR-0011.

## Consequences

- A behavior-preserving rename or refactor no longer fails `uv run pytest`.
- Pattern coverage is asserted where it matters: ty for overload consistency,
  the xarray and CF-metadata suites for the API surface, Hypothesis for numeric
  properties.
- No test fails when a new index omits a pattern. The CF-metadata contract gets a
  single table-driven owner in #912/#913; that is the mechanism intended to keep
  new indices honest, not a cross-product tripwire.
- The `INDICES` mapping above is the audit reference for the 42 points. The
  v2.4.0 CHANGELOG's pointer to `tests/test_pattern_compliance.py` is a historical
  record of what shipped in that release, not a live reference.
