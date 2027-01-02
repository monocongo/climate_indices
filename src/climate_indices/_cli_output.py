"""One output path for the CLI: attributes from the CF registry, atomic writes.

Both CLI backends -- the shared-memory NumPy route and the xarray route -- write
through ``write_netcdf_atomic`` here. The shared-memory route also builds its
variable attributes with ``build_index_attrs``: they come from
:data:`climate_indices.cf_metadata_registry.CF_METADATA` (and its Declared Output
Range) through the same ``build_output_attrs`` layering the xarray adapters use, so
a CLI output carries the registry's long name, units, references and range plus the
library version, the provenance record, and a history entry. (The xarray route already stamped those attrs in its adapter.)
Writes go beside the target and replace it only once the whole file is on disk,
so a failed computation cannot leave a hollow file where an earlier output was.

Experimental, opt-in packing (``--pack``): ``choose_netcdf_encoding``
stores each floating-point data variable as scaled int16 when its values fit,
float32 otherwise, compressed either way. Without it the output encoding is xarray's default.
"""

from __future__ import annotations

import importlib.util
import os
import tempfile
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from climate_indices.cf_metadata_registry import registry_attributes
from climate_indices.logging_config import get_logger
from climate_indices.xarray_adapter import build_output_attrs

_logger = get_logger(__name__)

# int16 packing: 32767 steps either side of zero, the minimum reserved as fill
_INT16_MAX = 32767
_INT16_FILL = -32768

# encoding keys inherited from a previously opened file that would override the
# packing chosen here, e.g. an old int16 ``scale_factor`` applied to widened data
_STALE_ENCODING_KEYS = ("dtype", "scale_factor", "add_offset", "_FillValue", "missing_value")

# compression filters that netCDF4 can write and h5netcdf cannot, or not with every h5py build (szip)
_NETCDF4_ONLY_FILTERS = ("szip", "bzip2", "blosc", "zstd")


def build_index_attrs(
    source: xr.DataArray,
    cf_key: str,
    *,
    index_name: str,
    calculation_metadata: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build output attributes from the registry entry, with its Declared Output Range, for a CLI index output.

    :param source: the input the index was computed from, for provenance
    :param cf_key: the ``CF_METADATA`` entry naming the output convention
    :param index_name: display name recorded in the history entry
    :param calculation_metadata: parameters recorded in the history entry
    :param extra: attributes that override the registry entry, e.g. SPI's zero handling
    :param inputs: every input by role, for the provenance record; snapshots
        taken before unit normalization keep the source's own units
    :param parameters: the kernel's effective arguments, for the provenance record
    :return: the output variable's attributes
    """
    attrs = build_output_attrs(
        source,
        registry_attributes(cf_key),
        calculation_metadata,
        index_name=index_name,
        inputs=inputs,
        parameters=parameters,
        interface="cli",
    )
    if extra:
        attrs.update(extra)
    return attrs


def _chunksizes(variable: xr.Variable) -> tuple[int, ...] | None:
    """
    The on-disk chunk sizes for ``variable``, clamped to its shape.

    A ``chunksizes`` already in the encoding (copied from the input by
    ``--chunksizes input``) wins over the Dask chunks, which keeps the layout
    the user asked for; otherwise the first Dask chunk along each dimension.
    """
    chunks = variable.encoding.get("chunksizes")
    if not chunks and variable.chunks is not None:
        chunks = tuple(dim_chunks[0] for dim_chunks in variable.chunks)
    if not chunks or len(chunks) != variable.ndim or 0 in variable.shape:
        return None
    return tuple(min(chunk, length) for chunk, length in zip(chunks, variable.shape, strict=True))


def _store_bounds_in_storage_units(dataset: xr.Dataset, encoding: Mapping[Hashable, Mapping[str, Any]]) -> None:
    """Rewrite each variable's valid bounds in its stored dtype and units, in place.

    CF readers apply the bounds to stored values before decoding them.
    """
    for name, options in encoding.items():
        attrs = dataset[name].attrs
        for bound in ("valid_min", "valid_max", "valid_range"):
            if bound not in attrs:
                continue
            value = np.asarray(attrs[bound])
            if options["dtype"] == "int16":
                code = np.rint((value - options["add_offset"]) / options["scale_factor"])
                value = np.clip(code, -_INT16_MAX, _INT16_MAX)
            attrs[bound] = value.astype(options["dtype"])


def choose_netcdf_encoding(
    dataset: xr.Dataset,
    *,
    scale: float = 1e-4,
    complevel: int = 4,
) -> dict[Hashable, dict[str, Any]]:
    """
    Choose the NetCDF encoding of each floating-point data variable.

    A variable whose every finite value satisfies ``abs(value) <= 32767 * scale``
    is packed as int16 with ``scale_factor=scale``; anything else, including a
    variable holding +/-inf, is stored as float32. An all-NaN variable packs as
    int16 (it is only fill values). Each floating-point data variable gets an
    explicit encoding, and the encoding keys inherited from an opened file that
    would conflict with it are cleared from ``dataset`` so none leak into the
    write. Other data variables and coordinates keep their own encodings.
    Dask-backed variables are ranged together in one pass.

    Args:
        dataset: The Dataset about to be written; its floating-point data
            variables' stale encoding keys are removed in place.
        scale: The int16 packing step.
        complevel: The zlib compression level.

    Returns:
        The ``encoding`` argument for ``Dataset.to_netcdf``.
    """
    names = [name for name, variable in dataset.data_vars.items() if np.issubdtype(variable.dtype, np.floating)]
    # NaN -> 0 so an all-NaN variable ranges as zero; +/-inf survives and fails the limit.
    # An empty variable cannot be reduced, so it is left out and ranges as zero too.
    sized = [name for name in names if dataset[name].size]
    largest = abs(dataset[sized]).fillna(0.0).max().compute()
    limit = _INT16_MAX * scale

    encoding: dict[Hashable, dict[str, Any]] = {}
    packed: list[Hashable] = []
    unpacked: list[Hashable] = []
    for name in names:
        variable = dataset.variables[name]
        for key in _STALE_ENCODING_KEYS:
            variable.encoding.pop(key, None)

        chosen: dict[str, Any]
        if float(largest.get(name, 0.0)) <= limit:
            packed.append(name)
            chosen = {
                "dtype": "int16",
                "scale_factor": scale,
                "add_offset": 0.0,
                "_FillValue": _INT16_FILL,
            }
        else:
            unpacked.append(name)
            chosen = {"dtype": "float32", "_FillValue": np.nan}
        chosen.update(zlib=True, complevel=complevel)
        if (chunksizes := _chunksizes(variable)) is not None:
            chosen["chunksizes"] = chunksizes
        encoding[name] = chosen

    _logger.info("netcdf_packing", int16=packed, float32=unpacked)
    return encoding


def hdf5_engine() -> Literal["h5netcdf", "netcdf4"]:
    """The HDF5-backed xarray engine to pin: h5netcdf, or netcdf4 where h5py does not import (Python 3.15)."""
    try:
        importlib.import_module("h5py")
    except ImportError:
        # with neither library, the h5netcdf error is the one the troubleshooting guide explains
        return "netcdf4" if importlib.util.find_spec("netCDF4") else "h5netcdf"
    return "h5netcdf"


def _drop_unwritable_compression(obj: xr.Dataset | xr.DataArray, engine: str | None) -> None:
    """Clear, in place, the compression of each coordinate that ``engine`` cannot write.

    A coordinate keeps the encoding of the input file, which can name a filter that only the reader knows.
    """
    # No engine can write these two: xarray passes netCDF4 "blosc" without the compressor that it
    # requires, and "unknown" is the name that h5py gives a filter that it reads through an HDF5 plugin.
    unwritable = {"blosc", "unknown"}
    # without netCDF4, xarray's own choice is h5netcdf
    if engine == "h5netcdf" or (engine is None and importlib.util.find_spec("netCDF4") is None):
        unwritable.update(_NETCDF4_ONLY_FILTERS)
    for coordinate in obj.coords.values():
        encoding = coordinate.encoding
        # depending on the reader and its version, a flag per filter, a name, or both
        filters = {name for name in _NETCDF4_ONLY_FILTERS if encoding.get(name)} | {encoding.get("compression")}
        if filters & unwritable:
            for key in (*_NETCDF4_ONLY_FILTERS, "complevel", "compression", "compression_opts"):
                encoding.pop(key, None)


def write_netcdf_atomic(
    obj: xr.Dataset | xr.DataArray,
    output_file: str,
    *,
    engine: Literal["netcdf4", "scipy", "h5netcdf"] | None = None,
    pack: bool = False,
) -> None:
    """Write ``obj`` to ``output_file``, replacing it only once fully written.

    Args:
        obj: The Dataset or DataArray to write; a DataArray must be named.
        output_file: The NetCDF file to write.
        engine: The NetCDF engine, or None to let xarray choose; packing needs
            an HDF5-backed one, defaulting to ``hdf5_engine()``.
        pack: Store the floating-point data variables compressed, as int16
            where they fit and float32 otherwise (see
            ``choose_netcdf_encoding``); experimental.
    """
    output_path = Path(output_file)
    # A unique temporary per write: two CLI processes writing the same target
    # must not replace or delete each other's in-progress file.
    file_descriptor, temporary_file = tempfile.mkstemp(
        dir=output_path.parent, prefix=f"{output_path.name}.", suffix=".tmp"
    )
    os.close(file_descriptor)
    try:
        if pack:
            # xarray's own choice can be a writer that rejects zlib (scipy), so name one that accepts it
            engine = engine or hdf5_engine()
        obj = obj.copy(deep=False)
        _drop_unwritable_compression(obj, engine)
        if pack:
            dataset = obj.to_dataset() if isinstance(obj, xr.DataArray) else obj
            encoding = choose_netcdf_encoding(dataset)
            _store_bounds_in_storage_units(dataset, encoding)
            dataset.to_netcdf(temporary_file, engine=engine, encoding=encoding)
        else:
            obj.to_netcdf(temporary_file, engine=engine)
        Path(temporary_file).replace(output_file)
    except BaseException:
        Path(temporary_file).unlink(missing_ok=True)
        raise
