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
# Match xarray/pandas names passed first to indices.* where the AST does not see the call, such as in a comment.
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


def _discard_target_names(target: ast.AST, numpy_vars: set[str]) -> None:
    """Remove any variable names bound by an assignment, loop, or ``with`` target."""
    if isinstance(target, ast.Name):
        numpy_vars.discard(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            _discard_target_names(element, numpy_vars)
    elif isinstance(target, ast.Starred):
        _discard_target_names(target.value, numpy_vars)


def _loop_entry_vars(
    loop: ast.For | ast.AsyncFor | ast.While,
    modules: dict[str, Any | None],
    imported: dict[str, Callable[..., Any] | None],
    incoming: set[str],
) -> set[str]:
    """Return the names that can hold a NumPy array when an iteration of ``loop`` starts, not only the first one."""
    entry = set(incoming)
    while True:
        after = set(entry)
        if not isinstance(loop, ast.While):
            _discard_target_names(loop.target, after)
        _collect_calls_in_stmts(loop.body, 0, dict(modules), dict(imported), after, [])
        if after <= entry:
            return entry
        entry |= after


def _collect_calls_in_stmts(
    stmts: list[ast.stmt],
    first_line: int,
    modules: dict[str, Any | None],
    imported: dict[str, Callable[..., Any] | None],
    numpy_vars: set[str],
    out: list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]],
) -> None:
    """Walk statements in order, tracking imports and NumPy-assigned variable names within the fence."""
    for stmt in stmts:
        snapshot = frozenset(numpy_vars)
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            _update_imports(stmt, modules, imported)
        elif isinstance(stmt, ast.Assign):
            _collect_calls_in_expr(stmt.value, first_line, modules, imported, snapshot, out)
            for target in stmt.targets:
                _collect_calls_in_expr(target, first_line, modules, imported, snapshot, out)
            is_np = _looks_like_numpy_expr(stmt.value, snapshot)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if is_np:
                        numpy_vars.add(target.id)
                    else:
                        numpy_vars.discard(target.id)
                else:
                    _discard_target_names(target, numpy_vars)
        elif isinstance(stmt, ast.AnnAssign):
            _collect_calls_in_expr(stmt.target, first_line, modules, imported, snapshot, out)
            _collect_calls_in_expr(stmt.annotation, first_line, modules, imported, snapshot, out)
            if stmt.value is not None:
                _collect_calls_in_expr(stmt.value, first_line, modules, imported, snapshot, out)
                is_np = _looks_like_numpy_expr(stmt.value, snapshot)
                if isinstance(stmt.target, ast.Name):
                    if is_np:
                        numpy_vars.add(stmt.target.id)
                    else:
                        numpy_vars.discard(stmt.target.id)
        elif isinstance(stmt, ast.If):
            _collect_calls_in_expr(stmt.test, first_line, modules, imported, snapshot, out)
            body_vars = set(numpy_vars)
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, body_vars, out)
            orelse_vars = set(numpy_vars)
            _collect_calls_in_stmts(stmt.orelse, first_line, modules, imported, orelse_vars, out)
            numpy_vars.clear()
            numpy_vars.update(body_vars | orelse_vars)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            try_vars = set(numpy_vars)
            handler_entry: set[str] = set()
            for body_stmt in stmt.body:
                handler_entry |= try_vars  # the names a handler sees if body_stmt raises
                _collect_calls_in_stmts([body_stmt], first_line, modules, imported, try_vars, out)
            branch_states: list[set[str]] = []
            for handler in stmt.handlers:
                if handler.type is not None:
                    _collect_calls_in_expr(handler.type, first_line, modules, imported, snapshot, out)
                handler_vars = set(handler_entry)
                if handler.name is not None:
                    handler_vars.discard(handler.name)
                _collect_calls_in_stmts(handler.body, first_line, modules, imported, handler_vars, out)
                branch_states.append(handler_vars)
            else_vars = set(try_vars)
            if stmt.orelse:
                _collect_calls_in_stmts(stmt.orelse, first_line, modules, imported, else_vars, out)
            branch_states.append(else_vars)
            merged = set().union(*branch_states)
            if stmt.finalbody:
                _collect_calls_in_stmts(stmt.finalbody, first_line, modules, imported, merged, out)
            numpy_vars.clear()
            numpy_vars.update(merged)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in stmt.decorator_list:
                _collect_calls_in_expr(decorator, first_line, modules, imported, snapshot, out)
            _collect_calls_in_expr(stmt.args, first_line, modules, imported, snapshot, out)
            if stmt.returns is not None:
                _collect_calls_in_expr(stmt.returns, first_line, modules, imported, snapshot, out)
            param_names = {
                arg.arg
                for arg in (
                    *stmt.args.posonlyargs,
                    *stmt.args.args,
                    *stmt.args.kwonlyargs,
                    *(arg for arg in (stmt.args.vararg, stmt.args.kwarg) if arg is not None),
                )
            }
            local_vars = set(numpy_vars) - param_names
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, local_vars, out)
            numpy_vars.discard(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            for decorator in stmt.decorator_list:
                _collect_calls_in_expr(decorator, first_line, modules, imported, snapshot, out)
            for base in stmt.bases:
                _collect_calls_in_expr(base, first_line, modules, imported, snapshot, out)
            for keyword in stmt.keywords:
                _collect_calls_in_expr(keyword, first_line, modules, imported, snapshot, out)
            class_vars = set(numpy_vars)
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, class_vars, out)
            numpy_vars.discard(stmt.name)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _collect_calls_in_expr(stmt.iter, first_line, modules, imported, snapshot, out)
            _collect_calls_in_expr(stmt.target, first_line, modules, imported, snapshot, out)
            incoming = set(numpy_vars)
            body_vars = _loop_entry_vars(stmt, modules, imported, incoming)
            _discard_target_names(stmt.target, body_vars)
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, body_vars, out)
            orelse_vars = incoming | body_vars
            _collect_calls_in_stmts(stmt.orelse, first_line, modules, imported, orelse_vars, out)
            numpy_vars.clear()
            numpy_vars.update(incoming | body_vars | orelse_vars)
        elif isinstance(stmt, ast.While):
            incoming = set(numpy_vars)
            body_vars = _loop_entry_vars(stmt, modules, imported, incoming)
            _collect_calls_in_expr(stmt.test, first_line, modules, imported, frozenset(body_vars), out)
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, body_vars, out)
            orelse_vars = incoming | body_vars
            _collect_calls_in_stmts(stmt.orelse, first_line, modules, imported, orelse_vars, out)
            numpy_vars.clear()
            numpy_vars.update(incoming | body_vars | orelse_vars)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                item_snapshot = frozenset(numpy_vars)
                _collect_calls_in_expr(item.context_expr, first_line, modules, imported, item_snapshot, out)
                if item.optional_vars is not None:
                    _collect_calls_in_expr(item.optional_vars, first_line, modules, imported, item_snapshot, out)
                    _discard_target_names(item.optional_vars, numpy_vars)
            _collect_calls_in_stmts(stmt.body, first_line, modules, imported, numpy_vars, out)
        elif isinstance(stmt, ast.Match):
            _collect_calls_in_expr(stmt.subject, first_line, modules, imported, snapshot, out)
            incoming = set(numpy_vars)
            branch_states = []
            has_wildcard = False
            for case in stmt.cases:
                if case.guard is not None:
                    _collect_calls_in_expr(case.guard, first_line, modules, imported, snapshot, out)
                if case.guard is None and isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None:
                    has_wildcard = True
                case_vars = set(incoming)
                _collect_calls_in_stmts(case.body, first_line, modules, imported, case_vars, out)
                branch_states.append(case_vars)
            if not has_wildcard:
                branch_states.append(incoming)
            numpy_vars.clear()
            numpy_vars.update(set().union(*branch_states))
        else:
            _collect_calls_in_expr(stmt, first_line, modules, imported, snapshot, out)
            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    _discard_target_names(target, numpy_vars)


def _update_imports(
    node: ast.Import | ast.ImportFrom,
    modules: dict[str, Any | None],
    imported: dict[str, Callable[..., Any] | None],
) -> None:
    """Update ``climate_indices`` module and symbol bindings from one import statement."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "climate_indices" or alias.name.startswith("climate_indices."):
                if alias.asname:
                    modules[alias.asname] = _resolve_module(alias.name)
                    imported.pop(alias.asname, None)
                elif "." not in alias.name:
                    modules[alias.name] = _resolve_module(alias.name)
                    imported.pop(alias.name, None)
            else:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                modules.pop(local_name, None)
                imported.pop(local_name, None)
    elif node.module is not None:
        if node.module == "climate_indices" or node.module.startswith("climate_indices."):
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                if local_name in _MODULES and alias.asname is None:
                    modules[local_name] = _MODULES[local_name]
                    imported.pop(local_name, None)
                    continue
                target = _resolve_imported_symbol(node.module, alias.name)
                if inspect.ismodule(target):
                    modules[local_name] = target
                    imported.pop(local_name, None)
                else:
                    imported[local_name] = target if callable(target) else None
                    modules.pop(local_name, None)
        else:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                modules.pop(local_name, None)
                imported.pop(local_name, None)


def _documented_calls_from_text(
    text: str,
) -> list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]]:
    """Return each ``climate_indices`` call in Python fences with its line number, callable, and NumPy variable names."""
    modules: dict[str, Any | None] = dict(_MODULES)
    imported: dict[str, Callable[..., Any] | None] = {}
    calls: list[tuple[int, ast.Call, Callable[..., Any] | None, frozenset[str]]] = []

    for block in re.finditer(r"```python\n(.*?)\n```", text, re.DOTALL):
        first_line = text.count("\n", 0, block.start(1))
        tree = ast.parse(block.group(1))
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


def _is_numpy_only_indices_target(target: Callable[..., Any]) -> bool:
    """Return True when ``target`` is a NumPy-only function from ``climate_indices.drought.indices``."""
    return getattr(inspect.unwrap(target), "__module__", None) == indices.__name__


def _array_arg_exprs(target: Callable[..., Any], call: ast.Call) -> list[ast.expr]:
    """Return the expressions ``call`` passes to the parameters of ``target`` annotated ``np.ndarray``."""
    params = inspect.signature(target).parameters
    exprs = dict(zip(params, call.args, strict=False)) | {k.arg: k.value for k in call.keywords if k.arg is not None}
    return [expr for name, expr in exprs.items() if name in params and params[name].annotation == "np.ndarray"]


def _xarray_in_numpy_indices_offenders(text: str, page: str = "<text>") -> list[str]:
    """Find ``indices`` calls with an array input not recognised as NumPy, and xarray/pandas names in commented calls."""
    offenders: list[str] = []
    checked: set[tuple[int, int]] = set()
    for line, call, target, numpy_vars in _documented_calls_from_text(text):
        if target is None or not _is_numpy_only_indices_target(target):
            continue
        checked.add((line, call.col_offset))
        if not all(_looks_like_numpy_expr(arg, numpy_vars) for arg in _array_arg_exprs(target, call)):
            offenders.append(f"{page}:{line}: {ast.unparse(call)}")
    for match in _XARRAY_IN_INDICES_CALL.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        line_start = text.rfind("\n", 0, match.start()) + 1
        column = len(text[line_start : match.start()].encode())  # ast counts columns in UTF-8 bytes
        if (line, column) not in checked:
            offenders.append(f"{page}:{line}: {match.group()}")
    return offenders


@pytest.mark.parametrize("page", ["error-reference.md", "troubleshooting.md"])
def test_no_xarray_or_pandas_passed_to_numpy_indices(page: str) -> None:
    """Each array input to ``indices`` is recognised as NumPy, and no commented call names an xarray/pandas object."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    offenders = _xarray_in_numpy_indices_offenders(text, page)
    assert not offenders, "inputs to indices.* not recognised as NumPy:\n" + "\n".join(offenders)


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


def test_documented_calls_collects_calls_in_assignment_targets_and_annotations() -> None:
    """Calls nested in assignment targets and annotated assignment annotations are collected."""
    markdown = (
        "```python\n"
        "import climate_indices\n"
        "climate_indices.spi(precip_da, scale=6)[:] = 0\n"
        "result: climate_indices.spi(precip_da, scale=6) = 0\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert [(line, ast.unparse(call)) for line, call, _, _ in calls] == [
        (3, "climate_indices.spi(precip_da, scale=6)"),
        (4, "climate_indices.spi(precip_da, scale=6)"),
    ]
    for _, call, target, numpy_vars in calls:
        assert target is climate_indices.spi
        assert not _accepts(target, call, numpy_vars)


def test_documented_calls_isolates_alternative_branches_and_nested_scopes() -> None:
    """Alternative branches, exception handlers, and function/class bodies do not pollute sibling or outer state."""
    markdown = (
        "```python\n"
        "import numpy as np\n"
        "import climate_indices\n"
        "precip = precip_da\n"
        "if use_numpy:\n"
        "    precip = np.load('monthly.npy')\n"
        "else:\n"
        "    result = climate_indices.spi(precip, scale=6, distribution=d)\n"
        "```\n"
        "\n"
        "```python\n"
        "import numpy as np\n"
        "import climate_indices\n"
        "precip = precip_da\n"
        "try:\n"
        "    precip = np.load('monthly.npy')\n"
        "except FileNotFoundError:\n"
        "    precip = np.zeros(120)\n"
        "except ValueError:\n"
        "    result = climate_indices.spi(precip, scale=6, distribution=d)\n"
        "```\n"
        "\n"
        "```python\n"
        "import numpy as np\n"
        "import climate_indices\n"
        "precip = precip_da\n"
        "def helper():\n"
        "    precip = np.load('monthly.npy')\n"
        "    climate_indices.spi(precip, scale=6, distribution=d)\n"
        "async def async_helper():\n"
        "    precip = np.zeros(120)\n"
        "class Box:\n"
        "    precip = np.ones(120)\n"
        "climate_indices.spi(precip, scale=6, distribution=d)\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert len(calls) == 4
    (_, else_call, else_target, else_vars) = calls[0]
    (_, except_call, except_target, except_vars) = calls[1]
    (_, helper_call, helper_target, helper_vars) = calls[2]
    (_, outer_call, outer_target, outer_vars) = calls[3]

    assert else_target is climate_indices.spi
    assert except_target is climate_indices.spi
    assert helper_target is climate_indices.spi
    assert outer_target is climate_indices.spi

    assert "precip" not in else_vars
    assert _accepts(else_target, else_call, else_vars)
    assert "precip" not in except_vars
    assert _accepts(except_target, except_call, except_vars)
    assert "precip" in helper_vars
    assert not _accepts(helper_target, helper_call, helper_vars)
    assert "precip" not in outer_vars
    assert _accepts(outer_target, outer_call, outer_vars)


def test_documented_calls_resolves_each_fence_before_later_alias_rebinding() -> None:
    """Later fences rebinding module or function aliases do not overwrite earlier fences' resolved calls."""
    markdown = (
        "```python\n"
        "import climate_indices as ci\n"
        "from climate_indices import spi\n"
        "ci.spi(precip_da, scale=6, distribution=d)\n"
        "spi(precip_da, scale=6, distribution=d)\n"
        "```\n"
        "\n"
        "```python\n"
        "import climate_indices.drought.indices as ci\n"
        "from climate_indices.drought.indices import spi\n"
        "ci.spi(precip_array, scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "spi(precip_array, scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "```\n"
    )
    calls = _documented_calls_from_text(markdown)
    assert len(calls) == 4
    assert [target for _, _, target, _ in calls] == [
        climate_indices.spi,
        climate_indices.spi,
        indices.spi,
        indices.spi,
    ]
    for _, call, target, numpy_vars in calls:
        assert target is not None
        assert _accepts(target, call, numpy_vars)


@pytest.mark.parametrize(
    ("code", "accepted"),
    [
        pytest.param(
            "import climate_indices as ci\nci.spi(precip_da, scale=6)\nimport numpy as ci\nci.spi(x)\n",
            [False],
            id="alias-rebound-later-in-the-fence",
        ),
        pytest.param(
            "precip = precip_da\n"
            "try:\n"
            "    precip = np.zeros(120)\n"
            "    raise ValueError('later failure')\n"
            "except ValueError:\n"
            "    climate_indices.spi(precip, scale=6, distribution=d)\n",
            [False],
            id="handler-sees-assignment-completed-before-the-exception",
        ),
        pytest.param(
            "precip = precip_da\n"
            "for path in paths:\n"
            "    climate_indices.spi(precip, scale=6, distribution=d)\n"
            "    precip = np.load(path)\n",
            [False],
            id="for-body-reassigned-for-the-next-iteration",
        ),
        pytest.param(
            "precip = precip_da\n"
            "for path in paths:\n"
            "    climate_indices.spi(precip, scale=6, distribution=d)\n"
            "precip = np.load('monthly.npy')\n",
            [True],
            id="reassigned-only-after-the-loop",
        ),
        pytest.param(
            "while climate_indices.spi(precip, scale=6, distribution=d):\n"
            "    climate_indices.spi(precip, scale=6, distribution=d)\n"
            "    precip = later\n"
            "    later = latest\n"
            "    latest = np.zeros(120)\n",
            [False, False],
            id="while-condition-and-body-after-chained-reassignment",
        ),
    ],
)
def test_documented_calls_follow_statement_order(code: str, accepted: list[bool]) -> None:
    """Each call is checked with the imports and NumPy names that can be in force when it runs."""
    calls = _documented_calls_from_text(f"```python\n{code}```\n")
    assert [
        target is not None and _accepts(target, call, numpy_vars) for _, call, target, numpy_vars in calls
    ] == accepted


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


def test_xarray_in_indices_guard_catches_aliased_and_direct_numpy_imports() -> None:
    """The input guard flags xarray/pandas inputs passed via aliased modules or direct imports of NumPy-only targets."""
    markdown = (
        "```python\n"
        "import climate_indices as ci\n"
        "from climate_indices.drought import indices as idx\n"
        "from climate_indices.drought.indices import spi\n"
        "ci.spi(precip_da, scale=6, distribution=d)\n"
        "idx.spi(precip_da, scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "idx.spi(values=precip_da, scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "spi(ds['precipitation'], scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "idx.spi(precip_da.values, scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "spi(precip_series.to_numpy(), scale=6, distribution=d, data_start_year=1980, "
        "calibration_year_initial=1980, calibration_year_final=2010, periodicity=p)\n"
        "# result = indices.spi(precip_series, scale=6)\n"
        "```\n"
    )
    offenders = _xarray_in_numpy_indices_offenders(markdown, "example.md")
    assert [entry.split(":", 2)[:2] for entry in offenders] == [
        ["example.md", "6"],
        ["example.md", "7"],
        ["example.md", "8"],
        ["example.md", "11"],
    ]


@pytest.mark.parametrize(
    ("code", "offending_lines"),
    [
        pytest.param(
            "precip_xr = xr.open_dataset('precip.nc')['prcp']\nindices.spi(precip_xr, scale=6)\n",
            ["3"],
            id="xarray-under-an-unlisted-name",
        ),
        pytest.param("indices.spei(precip_array, pet_xr, scale=6)\n", ["2"], id="xarray-in-the-second-array-argument"),
        pytest.param("indices.spei(precip_array, pet_mm=pet_array, scale=6)\n", [], id="numpy-in-both-array-arguments"),
        pytest.param(
            "da = np.asarray(precip_da)\nindices.spi(da, scale=6)  # not indices.spi(precip_da, scale=6)\n",
            ["3"],
            id="converted-name-passes-but-the-comment-does-not",
        ),
        pytest.param(
            "da = np.asarray(precip_da)\nunit = 'µm'; indices.spi(da, scale=6)\n",
            [],
            id="converted-name-after-a-non-ascii-character",
        ),
    ],
)
def test_indices_guard_accepts_only_recognised_numpy_inputs(code: str, offending_lines: list[str]) -> None:
    """Array arguments need a NumPy origin whatever their name, and the regex leaves calls checked by the AST alone."""
    offenders = _xarray_in_numpy_indices_offenders(f"```python\n{code}```\n", "example.md")
    assert [entry.split(":", 2)[1] for entry in offenders] == offending_lines
