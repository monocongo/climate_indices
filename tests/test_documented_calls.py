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
_NUMPY_MODULES = frozenset({"np", "numpy"})
# NumPy calls that construct a plain ndarray even when given DataArray arguments (unlike ufuncs such as np.log).
_NUMPY_OUTPUT_FUNCS = frozenset(
    {
        "arange",
        "array",
        "asanyarray",
        "asarray",
        "empty",
        "fromfile",
        "full",
        "genfromtxt",
        "linspace",
        "load",
        "loadtxt",
        "ones",
        "where",
        "zeros",
    }
)
# Match NumPy-named first arguments so overloaded climate_indices.* calls cannot pass via the xarray overload.
_NUMPY_ARG_NAMES = re.compile(r"^(?:values|arr|array|.*_array|.*_arr|.*_values|.*_np)$")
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


def _is_numeric_constant(expr: ast.expr) -> bool:
    """Return True when ``expr`` is a numeric literal (optionally signed)."""
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_numeric_constant(expr.operand)
    return (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, (int, float, complex))
        and not isinstance(expr.value, bool)
    )


def _looks_like_numpy_expr(expr: ast.expr, numpy_vars: frozenset[str] = frozenset()) -> bool:
    """Return True when ``expr`` names or constructs a NumPy array rather than an xarray ``DataArray``."""
    if isinstance(expr, ast.Name):
        return expr.id in numpy_vars or bool(_NUMPY_ARG_NAMES.match(expr.id))
    if isinstance(expr, ast.Attribute) and expr.attr == "values":
        return True
    if isinstance(expr, ast.Subscript):
        return _looks_like_numpy_expr(expr.value, numpy_vars)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _looks_like_numpy_expr(expr.operand, numpy_vars)
    if isinstance(expr, ast.BinOp) and isinstance(
        expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    ):
        left_np = _looks_like_numpy_expr(expr.left, numpy_vars)
        right_np = _looks_like_numpy_expr(expr.right, numpy_vars)
        return (left_np and (right_np or _is_numeric_constant(expr.right))) or (
            right_np and _is_numeric_constant(expr.left)
        )
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if expr.func.attr == "to_numpy":
            return True
        if (
            isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in _NUMPY_MODULES
            and expr.func.attr in _NUMPY_OUTPUT_FUNCS
        ):
            return True
        if (
            isinstance(expr.func.value, ast.Attribute)
            and isinstance(expr.func.value.value, ast.Name)
            and expr.func.value.value.id in _NUMPY_MODULES
            and expr.func.value.attr == "random"
        ):
            return True
    return False


def _collect_calls_in_expr(
    node: ast.AST,
    first_line: int,
    modules: dict[str, Any | None],
    imported: dict[str, Callable[..., Any] | None],
    numpy_vars: frozenset[str],
    out: list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]],
) -> None:
    """Append ``climate_indices`` calls found inside an expression tree."""
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        if (
            isinstance(child.func, ast.Attribute)
            and isinstance(child.func.value, ast.Name)
            and child.func.value.id in modules
        ):
            module = modules[child.func.value.id]
            target = getattr(module, child.func.attr, None) if module is not None else None
            out.append((first_line + child.lineno, child, target if callable(target) else None, numpy_vars))
        elif isinstance(child.func, ast.Name) and child.func.id in imported:
            out.append((first_line + child.lineno, child, imported[child.func.id], numpy_vars))


def _collect_calls_in_stmts(
    stmts: list[ast.stmt],
    first_line: int,
    modules: dict[str, Any | None],
    imported: dict[str, Callable[..., Any] | None],
    numpy_vars: set[str],
    out: list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]],
) -> None:
    """Walk statements in order, tracking NumPy-assigned variable names within the fence."""
    for stmt in stmts:
        snapshot = frozenset(numpy_vars)
        if isinstance(stmt, ast.Assign):
            _collect_calls_in_expr(stmt.value, first_line, modules, imported, snapshot, out)
            is_np = _looks_like_numpy_expr(stmt.value, snapshot)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if is_np:
                        numpy_vars.add(target.id)
                    else:
                        numpy_vars.discard(target.id)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                _collect_calls_in_expr(stmt.value, first_line, modules, imported, snapshot, out)
                is_np = _looks_like_numpy_expr(stmt.value, snapshot)
                if isinstance(stmt.target, ast.Name):
                    if is_np:
                        numpy_vars.add(stmt.target.id)
                    else:
                        numpy_vars.discard(stmt.target.id)
        else:
            for field_name, field_value in ast.iter_fields(stmt):
                if field_name in {"body", "orelse", "finalbody"} and isinstance(field_value, list):
                    _collect_calls_in_stmts(field_value, first_line, modules, imported, numpy_vars, out)
                elif field_name == "handlers" and isinstance(field_value, list):
                    for handler in field_value:
                        if isinstance(handler, ast.ExceptHandler):
                            _collect_calls_in_stmts(handler.body, first_line, modules, imported, numpy_vars, out)
                elif isinstance(field_value, ast.AST):
                    _collect_calls_in_expr(field_value, first_line, modules, imported, snapshot, out)
                elif isinstance(field_value, list):
                    for item in field_value:
                        if isinstance(item, ast.AST):
                            _collect_calls_in_expr(item, first_line, modules, imported, snapshot, out)


def _documented_calls_from_text(
    text: str,
) -> list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]]:
    """Return each ``climate_indices`` call in Python fences with its line number, callable, and NumPy variable names."""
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

    calls: list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]] = []
    for first_line, tree in blocks:
        _collect_calls_in_stmts(tree.body, first_line, modules, imported, set(), calls)
    return calls


def _documented_calls(page: str) -> list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]]:
    """Return each ``climate_indices`` call on ``page`` with its line number, callable, and NumPy variable names."""
    return _documented_calls_from_text((_DOCS / page).read_text(encoding="utf-8"))


def _first_arg_expr(call: ast.Call, first_param_name: str | None) -> ast.expr | None:
    """Return the first positional argument, or the matching keyword argument when passed by name."""
    if call.args:
        return call.args[0]
    if first_param_name is None:
        return None
    for keyword in call.keywords:
        if keyword.arg == first_param_name:
            return keyword.value
    return None


def _is_xarray_overload(candidate: Callable[..., Any]) -> bool:
    """Return True when an overload's first parameter annotation targets ``DataArray``."""
    params = list(inspect.signature(candidate).parameters.values())
    if not params:
        return False
    return "DataArray" in str(params[0].annotation)


def _accepts(
    function: Callable[..., Any],
    call: ast.Call,
    numpy_vars: frozenset[str] = frozenset(),
) -> bool:
    """Tell if one of the function's signatures takes the call's arguments.

    Argument unpacking hides arguments from this check, and a repeated keyword is a SyntaxError that ``ast.parse``
    lets through, so neither is accepted.
    """
    keywords = {keyword.arg: None for keyword in call.keywords if keyword.arg is not None}
    if len(keywords) < len(call.keywords) or any(isinstance(arg, ast.Starred) for arg in call.args):
        return False

    overloads = typing.get_overloads(inspect.unwrap(function))
    candidates: list[Callable[..., Any]] = list(overloads) if overloads else [function]
    if overloads:
        first_params = list(inspect.signature(overloads[0]).parameters)
        first_arg = _first_arg_expr(call, first_params[0] if first_params else None)
        if first_arg is not None and _looks_like_numpy_expr(first_arg, numpy_vars):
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
    for line, call, target, numpy_vars in calls:
        if target is None:
            rejected.append(f"{page}:{line}: unknown callable in {ast.unparse(call)}")
        elif not _accepts(target, call, numpy_vars):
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
        (climate_indices.spi, "climate_indices.spi(precip_arr, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_np, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(np.array([1.0, 2.0]), scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(np.where(mask_da, 1.0, 0.0), scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(np.log(precip_da), scale=6, distribution=d)", True),
        (climate_indices.spi, "climate_indices.spi(np.add(precip_array, precip_da), scale=6, distribution=d)", True),
        (climate_indices.spi, "climate_indices.spi(precip_array * 2, scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_array[:120], scale=6, distribution=d)", False),
        (climate_indices.spi, "climate_indices.spi(precip_array + precip_da, scale=6, distribution=d)", True),
        (climate_indices.spi, "climate_indices.spi(values=precip_array, scale=6, distribution=d)", False),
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
    assert [(line, ast.unparse(call), target is not None) for line, call, target, _ in calls] == [
        (10, "spi(precip_da, scale=6, distribution=d)", True),
        (11, "ci.spi(precip_da, scale=6)", True),
        (12, "idx.spi(precip_array, scale=6)", True),
        (13, "idx_from.spi(precip_array, scale=6)", True),
        (14, "bad_mod.spi(precip_da, scale=6)", False),
        (15, "nonexistent_import(precip_da, scale=6)", False),
        (16, "indices.nonexistent_fn(x)", False),
        (20, "pet_thornthwaite(temp_da, latitude=40.0)", True),
    ]
    _, missing_dist_call, ci_spi, numpy_vars = calls[1]
    assert ci_spi is climate_indices.spi
    assert not _accepts(ci_spi, missing_dist_call, numpy_vars)


def test_documented_calls_tracks_block_numpy_assignments_for_unmatched_names() -> None:
    """A NumPy-assigned variable with an arbitrary name is restricted to NumPy overloads until reassigned."""
    markdown = (
        "```python\n"
        "import numpy as np\n"
        "import xarray as xr\n"
        "import climate_indices\n"
        "precip = np.load('monthly_precip.npy')\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "precip = xr.DataArray(precip, dims=['time'])\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert len(calls) == 2
    _, numpy_call, numpy_target, numpy_vars = calls[0]
    _, xarray_call, xarray_target, xarray_vars = calls[1]
    assert numpy_target is climate_indices.spi
    assert xarray_target is climate_indices.spi
    assert "precip" in numpy_vars
    assert "precip" not in xarray_vars
    assert not _accepts(numpy_target, numpy_call, numpy_vars)
    assert _accepts(xarray_target, xarray_call, xarray_vars)


def test_documented_calls_preserves_numpy_provenance_through_array_operations() -> None:
    """Arithmetic and indexing preserve NumPy provenance while mixed NumPy/DataArray arithmetic yields a DataArray."""
    markdown = (
        "```python\n"
        "import numpy as np\n"
        "import climate_indices\n"
        "precip = np.load('monthly_precip.npy')\n"
        "precip = precip * 2\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "precip = precip[:120]\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "precip = precip + precip_da\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert len(calls) == 3
    (_, scaled_call, scaled_target, scaled_vars) = calls[0]
    (_, sliced_call, sliced_target, sliced_vars) = calls[1]
    (_, mixed_call, mixed_target, mixed_vars) = calls[2]
    assert scaled_target is climate_indices.spi
    assert sliced_target is climate_indices.spi
    assert mixed_target is climate_indices.spi
    assert "precip" in scaled_vars
    assert "precip" in sliced_vars
    assert "precip" not in mixed_vars
    assert not _accepts(scaled_target, scaled_call, scaled_vars)
    assert not _accepts(sliced_target, sliced_call, sliced_vars)
    assert _accepts(mixed_target, mixed_call, mixed_vars)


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
