"""Run the weekly-to-monthly recipes in the documentation (#1991, #1993)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices import spi
from climate_indices.drought import indices

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_WEEKLY_TOTAL = 7.0  # 1 mm on every day

# the names that each page imports before its recipe
_IMPORTED_EARLIER: dict[str, dict[str, Any]] = {
    "troubleshooting.md": {},
    "xarray_migration.md": {"spi": spi, "Distribution": indices.Distribution},
}


def _weekly_record() -> xr.DataArray:
    """Steady rain in weeks that end on Sunday, with one NaN week and one absent week.

    The record starts and ends in the middle of a month, and does not start in January.
    Both weeks without data cross the end of a month, so a wrong fill method moves the gap.
    """
    time = pd.date_range("1979-02-11", "2021-12-12", freq="W-SUN")
    weekly = xr.DataArray(np.full(time.size, _WEEKLY_TOTAL), dims="time", coords={"time": time}, attrs={"units": "mm"})
    weekly = weekly.where(weekly.time != np.datetime64("2012-07-01"))
    return weekly.sel(time=weekly.time != np.datetime64("2015-03-01"))


def _run_recipe(page: str, weekly: xr.DataArray, changes: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute the page's weekly recipe on ``weekly``, with ``changes`` to its text, and return its variables."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    recipes = [block for block in re.findall(r"```python\n(.*?)\n```", text, re.DOTALL) if "weekly" in block]
    assert len(recipes) == 1, f"expected one weekly recipe in {page}, found {len(recipes)}"
    recipe = recipes[0]
    for old, new in (changes or {}).items():
        assert recipe.count(old) == 1, f"expected {old!r} once in the weekly recipe in {page}"
        recipe = recipe.replace(old, new)
    namespace: dict[str, Any] = {"da": weekly, **_IMPORTED_EARLIER[page]}
    exec(compile(recipe, page, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("page", _IMPORTED_EARLIER)
def test_weekly_recipe_gives_calendar_month_totals(page: str) -> None:
    """Steady rain gives each month its own length; a month without all its data gives NaN."""
    recipe = _run_recipe(page, _weekly_record())

    monthly = recipe["da_monthly"]
    expected = monthly.time.dt.days_in_month.astype(float)
    incomplete = ["1979-01", "1979-02", "2012-06", "2012-07", "2015-02", "2015-03", "2021-12"]
    expected = expected.where(~monthly.time.dt.strftime("%Y-%m").isin(incomplete))
    assert monthly.sizes["time"] == 516
    np.testing.assert_allclose(monthly.values, expected.values, rtol=1e-12)
    assert recipe["result"].sizes["time"] == 516


@pytest.mark.parametrize("page", _IMPORTED_EARLIER)
def test_weekly_recipe_with_dates_on_the_first_day(page: str) -> None:
    """The documented ``method="ffill"`` gives the same months when the dates mark the first day."""
    last_day = _weekly_record()
    first_day = last_day.assign_coords(time=last_day.time - np.timedelta64(6, "D"))

    monthly = _run_recipe(page, first_day, {'method="bfill"': 'method="ffill"'})["da_monthly"]

    xr.testing.assert_allclose(monthly, _run_recipe(page, last_day)["da_monthly"])


def test_weekly_recipe_for_weekly_means() -> None:
    """The documented changes for weekly means keep a steady value; an incomplete month stays NaN."""
    page = "troubleshooting.md"
    weekly = _weekly_record()

    means = _run_recipe(page, weekly, {"da / 7": "da", ".sum(": ".mean("})["da_monthly"]

    totals = _run_recipe(page, weekly)["da_monthly"]
    np.testing.assert_allclose(means.values, totals.where(totals.isnull(), _WEEKLY_TOTAL).values, rtol=1e-12)
