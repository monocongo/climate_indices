"""Compare the calls in the documentation's examples with the functions they name (#1996)."""

from __future__ import annotations

import ast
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
# stands for the arguments that an example leaves out with ``...``
_OMITTED = "__omitted__"


def _documented_calls(page: str) -> list[tuple[int, ast.Call]]:
    """Return each ``climate_indices.<name>()`` and ``indices.<name>()`` call on the page with its line number."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    calls = []
    for block in re.finditer(r"```python\n(.*?)\n```", text, re.DOTALL):
        first_line = text.count("\n", 0, block.start(1))
        # ``f(x, scale=1, ...)`` is not valid Python, so write the omitted arguments as ``**__omitted__``
        code = block.group(1).replace(", ...)", f", **{_OMITTED})")
        for node in ast.walk(ast.parse(code)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in _MODULES
            ):
                calls.append((first_line + node.lineno, node))
    return calls


def _accepts(function: Callable[..., Any], call: ast.Call) -> bool:
    """Tell if one of the function's signatures takes the call's arguments.

    Only the ``...`` of an example may stand for missing arguments. Any other unpacking hides the arguments from this
    check, and a repeated keyword is a SyntaxError that ``ast.parse`` lets through, so neither is accepted.
    """
    written = [keyword for keyword in call.keywords if ast.unparse(keyword) != f"**{_OMITTED}"]
    shortened = len(written) < len(call.keywords)
    keywords = {keyword.arg: None for keyword in written if keyword.arg is not None}
    if len(keywords) < len(written) or any(isinstance(arg, ast.Starred) for arg in call.args):
        return False
    # the xarray signature, with fewer required arguments, is an overload
    for candidate in typing.get_overloads(inspect.unwrap(function)) or [function]:
        signature = inspect.signature(candidate)
        bind = signature.bind_partial if shortened else signature.bind
        try:
            bind(*call.args, **keywords)
        except TypeError:
            continue
        return True
    return False


@pytest.mark.parametrize("page", ["error-reference.md", "troubleshooting.md"])
def test_documented_calls_match_the_signature(page: str) -> None:
    """No example leaves out a required argument or passes an unknown one."""
    calls = _documented_calls(page)
    assert calls, f"found no calls in {page}"

    rejected = [
        f"{page}:{line}: {ast.unparse(call)}"
        for line, call in calls
        if not _accepts(getattr(_MODULES[call.func.value.id], call.func.attr), call)
    ]

    assert not rejected, "calls that do not match the signature:\n" + "\n".join(rejected)


@pytest.mark.parametrize(
    ("arguments", "accepted"),
    [
        ("x, scale=6, distribution=d", True),
        (f"x, scale=6, **{_OMITTED}", True),
        ("x, scale=6", False),
        ("x, scale=6, distribution=d, typo=1", False),
        (f"x, typo=1, **{_OMITTED}", False),
        ("x, scale=6, scale=12, distribution=d", False),
        ("x, scale=6, **{}", False),
        ("x, scale=6, distribution=d, **options", False),
        ("*arguments, scale=6, distribution=d", False),
    ],
)
def test_check_rejects_calls_that_fail(arguments: str, accepted: bool) -> None:
    """A repeated, unknown or missing argument is rejected, and so is one hidden by unpacking."""
    call = ast.parse(f"climate_indices.spi({arguments})", mode="eval").body
    assert isinstance(call, ast.Call)
    assert _accepts(climate_indices.spi, call) is accepted
