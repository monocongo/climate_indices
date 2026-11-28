"""Run the example of xclim's ``standardized_precipitation_index`` docstring as written (issue 1614).

A provenance record, not part of the adapter or of CI. The data file is xclim's test data and is not
committed; README.md has its address, its SHA-256 and how to run this. The calls are the docstring's
of xclim 1.0.0; only the data path is supplied.

    python docstring_example.py <nrcan_canada_daily_pr_1990.nc, readable by this environment>
"""

from __future__ import annotations

import json
import sys

import numpy as np
import xarray as xr
from xclim.compute import standardized_precipitation_index
from xclim.compute.stats import standardized_index_fit_params


def main(path_to_pr_file: str) -> dict[str, object]:
    ds = xr.open_dataset(path_to_pr_file)
    pr = ds.pr
    cal_start, cal_end = "1990-05-01", "1990-08-31"
    spi_3 = standardized_precipitation_index(
        pr, freq="MS", window=3, dist="gamma", method="ML", cal_start=cal_start, cal_end=cal_end
    )
    params = standardized_index_fit_params(
        pr.sel(time=slice(cal_start, cal_end)),
        freq="MS",
        window=3,
        dist="gamma",
        method="ML",
        zero_inflated=True,
    )
    spi_3_fitted = standardized_precipitation_index(pr, params=params)
    return {
        "spi_3_shape": dict(spi_3.sizes),
        "spi_3_finite": int(np.isfinite(spi_3).sum()),
        "spi_3_size": int(spi_3.size),
        "spi_3_fitted_finite": int(np.isfinite(spi_3_fitted).sum()),
        "spi_3_equals_spi_3_fitted": bool(np.array_equal(spi_3.values, spi_3_fitted.values, equal_nan=True)),
        "params_finite": int(np.isfinite(params).sum()),
        "params_size": int(params.size),
        "params_calibration_period": list(params.attrs["calibration_period"]),
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2))
