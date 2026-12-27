"""Compare the calls in the documentation's examples with the functions they name (#1996)."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import climate_indices
from climate_indices.drought import indices

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_MODULES = {"climate_indices": climate_indices, "indices": indices}
# Match NumPy-named first arguments so overloaded climate_indices.* calls cannot pass via the xarray overload.
_NUMPY_ARG_NAMES = re.compile(r"^(?:values|.*_array|.*_values)$")
# Match xarray/pandas variable names passed directly to NumPy-only indices.* calls (including multiline and commented examples).
_XARRAY_IN_INDICES_CALL = re.compile(r"\bindices\.\w+\(\s*(?:ds\[[^\]]*\]|ds|da|da_\w+|\w+_da|\w+_series)\s*(?=[,)])")


def _resolve_module(module_name: str) -> Any | None:
    """Import a ``climate_indices`` module by dotted name, returning ``None`` if it cannot be imported."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _resolve_imported_symbol(module_name: str, attr_name: str) -> Any:
    """Resolve an imported ``climate_indices`` symbol or submodule, returning ``None`` if missing."""
    module = _resolve_module(module_name)
    if module is None:
        return None
    target = getattr(module, attr_name, None)
    if target is not None:
        return target
    return _resolve_module(f"{module_name}.{attr_name}")


def _documented_calls_from_text(text: str) -> list[tuple[int, ast.Call, Callable[..., Any] | None]]:
    """Return each ``climate_indices`` call in Python fences with its 1-based line number and target callable."""
    blocks: list[tuple[int, ast.Module]] = []
    modules: dict[str, Any | None] = dict(_MODULES)
    imported: dict[str, Callable[..., Any] | None] = {}

    for block in re.finditer(r"```python\n(.*?)\n```", text, re.DOTALL):
        first_line = text.count("\n", 0, block.start(1))
        tree = ast.parse(block.group(1))
        blocks.append((first_line, tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "climate_indices" or alias.name.startswith("climate_indices."):
                        if alias.asname:
                            modules[alias.asname] = _resolve_module(alias.name)
                        elif "." not in alias.name:
                            modules[alias.name] = _resolve_module(alias.name)
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (node.module == "climate_indices" or node.module.startswith("climate_indices."))
            ):
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    if local_name in _MODULES and alias.asname is None:
                        continue
                    target = _resolve_imported_symbol(node.module, alias.name)
                    if inspect.ismodule(target):
                        modules[local_name] = target
                    else:
                        imported[local_name] = target if callable(target) else None

    calls: list[tuple[int, ast.Call, Callable[..., Any] | None]] = []
    for first_line, tree in blocks:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in modules
            ):
                module = modules[node.func.value.id]
                target = getattr(module, node.func.attr, None) if module is not None else None
                calls.append((first_line + node.lineno, node, target if callable(target) else None))
            elif isinstance(node.func, ast.Name) and node.func.id in imported:
                calls.append((first_line + node.lineno, node, imported[node.func.id]))
    return calls


def _documented_calls(page: str) -> list[tuple[int, ast.Call, Callable[..., Any] | None]]:
    """Return each ``climate_indices`` call on ``page`` with its line number and resolved callable."""
    return _documented_calls_from_text((_DOCS / page).read_text(encoding="utf-8"))


def _looks_like_numpy_first_arg(call: ast.Call) -> bool:
    """Return True when the first positional argument clearly names a NumPy array rather than a DataArray."""
    if not call.args:
        return False
    first = call.args[0]
    if isinstance(first, ast.Name):
        return bool(_NUMPY_ARG_NAMES.match(first.id))
    if isinstance(first, ast.Attribute) and first.attr == "values":
        return True
    if isinstance(first, ast.Call) and isinstance(first.func, ast.Attribute) and first.func.attr == "to_numpy":
        return True
    return False


def _is_xarray_overload(candidate: Callable[..., Any]) -> bool:
    """Return True when an overload's first parameter annotation targets ``DataArray``."""
    params = list(inspect.signature(candidate).parameters.values())
    if not params:
        return False
    return "DataArray" in str(params[0].annotation)


def _accepts(function: Callable[..., Any], call: ast.Call) -> bool:
    """Tell if one of the function's signatures takes the call's arguments.

    Argument unpacking hides arguments from this check, and a repeated keyword is a SyntaxError that ``ast.parse``
    lets through, so neither is accepted.
    """
    keywords = {keyword.arg: None for keyword in call.keywords if keyword.arg is not None}
    if len(keywords) < len(call.keywords) or any(isinstance(arg, ast.Starred) for arg in call.args):
        return False

    overloads = typing.get_overloads(inspect.unwrap(function))
    candidates: list[Callable[..., Any]] = list(overloads) if overloads else [function]
    if overloads and _looks_like_numpy_first_arg(call):
        numpy_candidates = [c for c in overloads if not _is_xarray_overload(c)]
        if numpy_candidates:
            candidates = numpy_candidates

    for candidate in candidates:
        signature = inspect.signature(candidate)
        try:
            signature.bind(*call.args, **keywords)
        except TypeError:
            continue
        return True
    return False


@pytest.mark.parametrize("page", ["error-reference.md", "troubleshooting.md"])
def test_documented_calls_match_the_signature(page: str) -> None:
    """No example leaves out a required argument, passes an unknown one, or names a missing function."""
    calls = _documented_calls(page)
    assert calls, f"found no calls in {page}"

    rejected = []
    for line, call, target in calls:
        if target is None:
            rejected.append(f"{page}:{line}: unknown callable in {ast.unparse(call)}")
        elif not _accepts(target, call):
            rejected.append(f"{page}:{line}: {ast.unparse(call)}")

    assert not rejected, "calls that do not match the signature:\n" + "\n".join(rejected)


@pytest.mark.parametrize("page", ["error-reference.md", "troubleshooting.md"])
def test_no_xarray_or_pandas_passed_to_numpy_indices(page: str) -> None:
    """No example (including multiline or commented WRONG snippets) passes xarray/pandas variables to ``indices.*``."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    offenders = [
        f"{page}:{text.count(chr(10), 0, match.start()) + 1}: {match.group()}"
        for match in _XARRAY_IN_INDICES_CALL.finditer(text)
    ]
    assert not offenders, "xarray/pandas inputs passed to indices.*:\n" + "\n".join(offenders)


@pytest.mark.parametrize(
    ("target", "expression", "accepted"),
    [
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6, distribution=d)", True),
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6)", False),
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6, distribution=d, typo=1)", False),
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6, scale=12, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6, **{})", False),
        (climate_indices.spi, "climate_indices.spi(precip_da, scale=6, distribution=d, **options)", False),
        (climate_indices.spi, "climate_indices.spi(*arguments, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_array, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_da.values, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_series.to_numpy(), scale=6, distribution=d)", False),
        (
            climate_indices.spi,
            "climate_indices.spi(precip_array, scale=6, distribution=d, data_start_year=1980, "
            "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)",
            True,
        ),
        (indices.spi, "indices.spi(precip_da, scale=6, distribution=d)", False),
        (
            indices.spi,
            "indices.spi(precip_array, scale=6, distribution=d, data_start_year=1980, "
            "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)",
            True,
        ),
    ],
)
def test_check_rejects_calls_that_fail(target: Callable[..., Any], expression: str, accepted: bool) -> None:
    """Missing, repeated, unknown, unpacked, and NumPy-missing-required calls are rejected."""
    call = ast.parse(expression, mode="eval").body
    assert isinstance(call, ast.Call)
    assert _accepts(target, call) is accepted


def test_documented_calls_extracts_line_numbers_direct_imports_and_missing_attrs() -> None:
    """Extraction reports exact 1-based line numbers, direct imports, aliased modules, and missing attributes."""
    markdown = (
        "# Example\n"
        "\n"
        "```python\n"
        "import climate_indices as ci\n"
        "import climate_indices.drought.indices as idx\n"
        "import climate_indices.nonexistent as bad_mod\n"
        "from climate_indices import spi, nonexistent_import\n"
        "from climate_indices.drought import indices as idx_from\n"
        "from climate_indices.xarray_adapter import pet_thornthwaite\n"
        "spi(precip_da, scale=6, distribution=d)\n"
        "ci.spi(precip_da, scale=6)\n"
        "idx.spi(precip_array, scale=6)\n"
        "idx_from.spi(precip_array, scale=6)\n"
        "bad_mod.spi(precip_da, scale=6)\n"
        "nonexistent_import(precip_da, scale=6)\n"
        "indices.nonexistent_fn(x)\n"
        "```\n"
        "\n"
        "```python\n"
        "pet_thornthwaite(temp_da, latitude=40.0)\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert [(line, ast.unparse(call), target is not None) for line, call, target in calls] == [
        (10, "spi(precip_da, scale=6, distribution=d)", True),
        (11, "ci.spi(precip_da, scale=6)", True),
        (12, "idx.spi(precip_array, scale=6)", True),
        (13, "idx_from.spi(precip_array, scale=6)", True),
        (14, "bad_mod.spi(precip_da, scale=6)", False),
        (15, "nonexistent_import(precip_da, scale=6)", False),
        (16, "indices.nonexistent_fn(x)", False),
        (20, "pet_thornthwaite(temp_da, latitude=40.0)", True),
    ]
    _, missing_dist_call, ci_spi = calls[1]
    assert ci_spi is climate_indices.spi
    assert not _accepts(ci_spi, missing_dist_call)


@pytest.mark.parametrize(
    ("snippet", "matched"),
    [
        ("indices.spi(precip_da, scale=6)", True),
        ("indices.spi(\n    precip_da,\n    scale=6,\n)", True),
        ("indices.spi(ds['precipitation'], scale=6)", True),
        ("# result = indices.spi(precip_series, ...)", True),
        ("indices.spi(precip_da.values, scale=6)", False),
        ("indices.spi(precip_series.to_numpy(), scale=6)", False),
    ],
)
def test_xarray_in_indices_guard_handles_multiline_and_numpy_conversions(snippet: str, matched: bool) -> None:
    """The indices.* guard catches multiline/indexed xarray inputs while allowing .values/.to_numpy()."""
    assert bool(_XARRAY_IN_INDICES_CALL.search(snippet)) is matched
