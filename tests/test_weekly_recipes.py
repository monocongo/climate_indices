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


def _run_recipe(page: str, weekly: xr.DataArray) -> dict[str, Any]:
    """Execute the page's weekly recipe on ``weekly`` and return its variables."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    recipes = [block for block in re.findall(r"```python\n(.*?)\n```", text, re.DOTALL) if "weekly" in block]
    assert len(recipes) == 1, f"expected one weekly recipe in {page}, found {len(recipes)}"
    namespace: dict[str, Any] = {
        "da": weekly,
        "indices": indices,
        "spi": spi,
        "Distribution": indices.Distribution,
    }
    exec(compile(recipes[0], page, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("page", ["troubleshooting.md", "xarray_migration.md"])
def test_weekly_recipe_gives_calendar_month_totals(page: str) -> None:
    """Steady rain gives each month its own length; a month without all its data gives NaN."""
    # weeks end on Sunday; the record starts and ends in the middle of a month
    time = pd.date_range("1979-01-14", "2021-12-12", freq="W-SUN")
    weekly = xr.DataArray(np.full(time.size, _WEEKLY_TOTAL), dims="time", coords={"time": time}, attrs={"units": "mm"})
    weekly = weekly.where(weekly.time != np.datetime64("2012-07-15"))
    weekly = weekly.sel(time=weekly.time != np.datetime64("2015-03-15"))

    recipe = _run_recipe(page, weekly)

    monthly = recipe["da_monthly"]
    expected = monthly.time.dt.days_in_month.astype(float)
    incomplete = np.array(["1979-01-01", "2012-07-01", "2015-03-01", "2021-12-01"], dtype="datetime64[ns]")
    expected = expected.where(~monthly.time.isin(incomplete))
    assert monthly.sizes["time"] == 516
    np.testing.assert_allclose(monthly.values, expected.values, rtol=1e-12)
    assert recipe["result"].sizes["time"] == 516
