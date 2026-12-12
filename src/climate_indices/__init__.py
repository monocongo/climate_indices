"""Python tools for drought, fire weather, flood potential, energy, and power-system reliability."""

from importlib.metadata import PackageNotFoundError, version

from climate_indices import drought, energy, fire, flood
from climate_indices.cf_metadata_registry import CF_METADATA, CFAttributes
from climate_indices.drought.pm_eto import HumidityInputs, RadiationInputs
from climate_indices.exceptions import (
    BetaFeatureWarning,
    ClimateIndicesDeprecationWarning,
    ClimateIndicesError,
    ClimateIndicesWarning,
    InputAlignmentWarning,
    emit_deprecation_warning,
)
from climate_indices.flood import edi
from climate_indices.logging_config import configure_logging
from climate_indices.typed_public_api import (
    eddi,
    fit_diagnostics,
    pci,
    pdsi,
    percentage_of_normal,
    pet_hargreaves,
    pet_penman_monteith,
    pet_thornthwaite,
    spai,
    spei,
    spi,
    standardized_index,
)
from climate_indices.validation import (
    InputType,
    detect_input_type,
)
from climate_indices.xarray_adapter import (
    xarray_adapter,
)

try:
    __version__ = version("climate_indices")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "__version__",
    "BetaFeatureWarning",
    "CF_METADATA",
    "CFAttributes",
    "ClimateIndicesDeprecationWarning",
    "ClimateIndicesError",
    "ClimateIndicesWarning",
    "configure_logging",
    "InputAlignmentWarning",
    "InputType",
    "HumidityInputs",
    "RadiationInputs",
    "detect_input_type",
    "drought",
    "eddi",
    "edi",
    "emit_deprecation_warning",
    "energy",
    "fire",
    "fit_diagnostics",
    "flood",
    "pci",
    "pdsi",
    "percentage_of_normal",
    "pet_hargreaves",
    "pet_penman_monteith",
    "pet_thornthwaite",
    "spai",
    "spei",
    "spi",
    "standardized_index",
    "validation",
    "xarray_adapter",
]
