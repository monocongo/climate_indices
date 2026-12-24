//! Thornthwaite and Hargreaves PET kernels, mirroring `climate_indices.drought.eto`.
//!
//! Both kernels are ports of the Python reference implementation, which stays
//! the parity oracle: the same operation order, the same libm call sites, and
//! the same NaN propagation as NumPy. Validation, warnings, reshaping, and
//! truncation stay in the Python package.
//!
//! Licensing: derived from PyETo (<https://github.com/woodcrafty/PyETo>) through
//! `drought/eto.py`. PyETo's BSD-3-Clause text is retained in this crate's LICENSE.
//! Copyright (c) 2015, Mark Richards.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};

use crate::ClimateError;

/// Days of each calendar month, for non-leap and leap years, as `drought/eto.py` has them.
const MONTH_DAYS_NONLEAP: [f64; 12] = [
    31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0,
];
const MONTH_DAYS_LEAP: [f64; 12] = [
    31.0, 29.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0,
];

/// Solar constant [MJ m-2 min-1] (FAO-56 Eq 21).
const SOLAR_CONSTANT: f64 = 0.0820;

/// `np.clip` for one value: NaN in, NaN out (Rust's `f64::clamp` returns a bound).
fn numpy_clip(value: f64, minimum: f64, maximum: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else if value < minimum {
        minimum
    } else if value > maximum {
        maximum
    } else {
        value
    }
}

/// Solar declination, the port of `climate_indices.drought.eto._solar_declination` (FAO-56 Eq 24).
fn solar_declination(day_of_year: f64) -> f64 {
    0.409 * (((2.0 * PI / 365.0) * day_of_year) - 1.39).sin()
}

/// Sunset hour angle, the port of `climate_indices.drought.eto._sunset_hour_angle` (FAO-56 Eq 25).
fn sunset_hour_angle(latitude_radians: f64, solar_declination_radians: f64) -> f64 {
    let cosine = -latitude_radians.tan() * solar_declination_radians.tan();
    numpy_clip(cosine, -1.0, 1.0).acos()
}

/// Mean daylight hours of each calendar month, the port of
/// `climate_indices.drought.eto._monthly_mean_daylight_hours`: one row per month, one column per cell.
fn monthly_mean_daylight_hours(latitude_radians: ArrayView1<'_, f64>, leap: bool) -> Array2<f64> {
    let month_days = if leap {
        MONTH_DAYS_LEAP
    } else {
        MONTH_DAYS_NONLEAP
    };
    let cells = latitude_radians.len();
    let mut means = Array2::<f64>::zeros((12, cells));
    let mut day_of_year = 1.0;
    for (month, days_in_month) in month_days.iter().enumerate() {
        for _ in 0..(*days_in_month as usize) {
            let declination = solar_declination(day_of_year);
            for cell in 0..cells {
                means[(month, cell)] +=
                    (24.0 / PI) * sunset_hour_angle(latitude_radians[cell], declination);
            }
            day_of_year += 1.0;
        }
        for cell in 0..cells {
            means[(month, cell)] /= *days_in_month;
        }
    }
    means
}

/// Thornthwaite (1948) monthly PET, the port of `climate_indices.drought.eto.eto_thornthwaite`.
///
/// `monthly_temps_celsius` is (years, 12, cells) with negative temperatures
/// already clamped to zero, `latitude_radians` carries one latitude per cell,
/// and `leap_years` one flag per year. The result has the input shape.
///
/// # Numerical contract
///
/// This evaluates Thornthwaite's (1948) temperature and daylight formula in
/// mm/month. Each cell's heat index sums the powers of its 12 monthly
/// temperatures, averaged over all input years with NaNs excluded. There is
/// no separate Calibration Period. Months run from January through December;
/// the supplied leap flags select month lengths and daily daylight averages.
/// Solar geometry uses FAO-56 equations 24-25 with a 365-day denominator,
/// including in leap years, and clips the sunset cosine to `[-1, 1]`.
///
/// The caller must supply non-negative temperatures in degrees C and valid
/// latitudes in radians; this kernel does not clamp temperatures or validate
/// physical ranges. A missing temperature remains NaN at that position.
/// A month with no non-NaN temperature makes the cell's heat index and all
/// its outputs NaN. A zero heat index also yields NaN, not zero PET.
/// Zero temperature yields zero PET when the other terms are finite and the
/// heat index is positive. Shape mismatches return `ClimateError::ShapeMismatch`;
/// empty year or cell axes return the corresponding empty output.
///
/// See the Measured accuracy section of [`crate`], registry entry
/// `thornthwaite` in `tests/parity_registry.py`, and
/// `tests/test_native_pet_parity.py::test_thornthwaite_all_zero_temperatures`.
/// Registry measurements compare full workflow outputs, not isolated kernel
/// errors or an independent scientific reference.
///
/// # Example
///
/// ```
/// use climate_indices::eto::thornthwaite;
/// use ndarray::{Array1, Array3};
///
/// // One year, twelve months, one cell, with temperatures already clamped at
/// // zero and every missing calendar position already inserted.
/// let temps = Array3::from_shape_fn((1, 12, 1), |(_, month, _)| {
///     12.0 + 12.0 * ((month as f64 - 6.0) * std::f64::consts::PI / 6.0).cos()
/// });
/// let latitude = Array1::from_elem(1, 33.4_f64.to_radians());
/// let leap_years = Array1::from_elem(1, false);
/// let pet_mm = thornthwaite(temps.view(), latitude.view(), leap_years.view())?;
/// assert_eq!(pet_mm.dim(), (1, 12, 1));
/// assert!(pet_mm[[0, 6, 0]] > pet_mm[[0, 0, 0]]);
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn thornthwaite(
    monthly_temps_celsius: ArrayView3<'_, f64>,
    latitude_radians: ArrayView1<'_, f64>,
    leap_years: ArrayView1<'_, bool>,
) -> Result<Array3<f64>, ClimateError> {
    let (years, months, cells) = monthly_temps_celsius.dim();
    for (argument, actual, expected) in [
        ("months", months, 12usize),
        ("latitude_radians", latitude_radians.len(), cells),
        ("leap_years", leap_years.len(), years),
    ] {
        if actual != expected {
            return Err(ClimateError::ShapeMismatch {
                argument,
                expected,
                actual,
            });
        }
    }

    // monthly means over the year axis, NaN-ignoring as np.nanmean is, and the heat
    // index they accumulate into
    let mut heat_index = Array1::<f64>::zeros(cells);
    for month in 0..months {
        for cell in 0..cells {
            let (mut sum, mut count) = (0.0_f64, 0_usize);
            for year in 0..years {
                let value = monthly_temps_celsius[(year, month, cell)];
                if !value.is_nan() {
                    sum += value;
                    count += 1;
                }
            }
            let mean = if count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            };
            heat_index[cell] += (mean / 5.0).powf(1.514);
        }
    }

    // Thornthwaite's exponent, per cell
    let mut exponent = Array1::<f64>::zeros(cells);
    for cell in 0..cells {
        let index = heat_index[cell];
        exponent[cell] =
            6.75e-07 * index.powf(3.0) - 7.71e-05 * index.powf(2.0) + 1.792e-02 * index + 0.49239;
    }

    // mean daylight hours of each calendar month, for non-leap and leap years
    let daylight_nonleap = monthly_mean_daylight_hours(latitude_radians, false);
    let daylight_leap = monthly_mean_daylight_hours(latitude_radians, true);

    let mut pet = Array3::<f64>::from_elem((years, months, cells), f64::NAN);
    for year in 0..years {
        let (month_days, daylight) = if leap_years[year] {
            (&MONTH_DAYS_LEAP, &daylight_leap)
        } else {
            (&MONTH_DAYS_NONLEAP, &daylight_nonleap)
        };
        for month in 0..months {
            let month_length = month_days[month] / 30.0;
            for cell in 0..cells {
                let mean_daylight_hours = daylight[(month, cell)] / 12.0;
                let ratio = 10.0 * monthly_temps_celsius[(year, month, cell)] / heat_index[cell];
                pet[(year, month, cell)] =
                    16.0 * mean_daylight_hours * month_length * ratio.powf(exponent[cell]);
            }
        }
    }
    Ok(pet)
}

/// Hargreaves (1985) daily PET, the port of `climate_indices.drought.eto.eto_hargreaves`.
///
/// The three daily blocks are (time, cells) in year-major 366-day order and
/// `latitude_radians` carries one latitude per cell. Rows that no day of the
/// year reaches stay NaN, the way the Python result's padded rows do.
///
/// # Numerical contract
///
/// This evaluates Hargreaves (1985), FAO-56 equation 52, as
/// `0.0023 * (Tmean + 17.8) * sqrt(Tmax - Tmin) * 0.408 * Ra`, in mm/day.
/// Temperatures use degrees C; latitudes use radians. Equal-shaped
/// `(time, cells)` blocks start on January 1 and repeat every 366 positions;
/// a trailing partial year is evaluated without padding. FAO-56 equations
/// 21, 23-25 compute extraterrestrial radiation `Ra` with a 365-day
/// astronomical denominator, even for position 366. No dates are inferred.
///
/// NaN temperatures or latitude yield NaN at affected positions. An inverted
/// temperature range yields NaN; an equal range yields zero for finite
/// remaining terms. Results are not floored at zero, so a sufficiently low
/// mean temperature can give negative PET. The caller validates physical
/// ranges and inserts any missing calendar positions. Shape mismatches return
/// `ClimateError::ShapeMismatch`; empty time or cell axes return empty arrays.
///
/// See the Measured accuracy section of [`crate`], registry entry
/// `hargreaves` in `tests/parity_registry.py`, and
/// `tests/test_native_pet_parity.py::test_hargreaves_inverted_and_equal_temperatures`.
/// Registry measurements compare full workflow outputs, not isolated kernel
/// errors or an independent scientific reference.
///
/// # Example
///
/// ```
/// use climate_indices::eto::hargreaves;
/// use ndarray::{Array1, Array2};
///
/// // The daily layout is one year of 366 rows, as if every year were a leap year.
/// let tmin = Array2::from_shape_fn((366, 1), |(day, _)| {
///     8.0 + 4.0 * (day as f64 / 366.0 * std::f64::consts::TAU).sin()
/// });
/// let tmax = &tmin + 12.0;
/// let tmean = (&tmin + &tmax) / 2.0;
/// let latitude = Array1::from_elem(1, 33.4_f64.to_radians());
/// let pet_mm = hargreaves(tmin.view(), tmax.view(), tmean.view(), latitude.view())?;
/// assert_eq!(pet_mm.dim(), (366, 1));
/// assert!(pet_mm.iter().all(|value| *value > 0.0));
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn hargreaves(
    daily_tmin_celsius: ArrayView2<'_, f64>,
    daily_tmax_celsius: ArrayView2<'_, f64>,
    daily_tmean_celsius: ArrayView2<'_, f64>,
    latitude_radians: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, ClimateError> {
    let (time, cells) = daily_tmean_celsius.dim();
    if daily_tmin_celsius.dim() != (time, cells) {
        return Err(ClimateError::ShapeMismatch {
            argument: "daily_tmin_celsius",
            expected: time * cells,
            actual: daily_tmin_celsius.len(),
        });
    }
    if daily_tmax_celsius.dim() != (time, cells) {
        return Err(ClimateError::ShapeMismatch {
            argument: "daily_tmax_celsius",
            expected: time * cells,
            actual: daily_tmax_celsius.len(),
        });
    }
    if latitude_radians.len() != cells {
        return Err(ClimateError::ShapeMismatch {
            argument: "latitude_radians",
            expected: cells,
            actual: latitude_radians.len(),
        });
    }

    let mut pet = Array2::<f64>::from_elem((time, cells), f64::NAN);
    for day_of_year in 1..=366 {
        let declination = solar_declination(day_of_year as f64);

        // FAO-56 Eq 23: inverse relative distance between earth and sun
        let inverse_relative_distance =
            1.0 + 0.033 * ((2.0 * PI / 365.0) * day_of_year as f64).cos();
        let scale = ((24.0 * 60.0) / PI) * SOLAR_CONSTANT * inverse_relative_distance;

        for cell in 0..cells {
            let latitude = latitude_radians[cell];
            let sunset = sunset_hour_angle(latitude, declination);

            // FAO-56 Eq 21: extraterrestrial radiation
            let extraterrestrial = scale
                * (sunset * latitude.sin() * declination.sin()
                    + latitude.cos() * declination.cos() * sunset.sin());

            // the rows of this day of the year: one per whole year, plus the row of
            // a trailing partial year once the day is reached
            let mut row = day_of_year - 1;
            while row < time {
                pet[(row, cell)] = 0.0023
                    * (daily_tmean_celsius[(row, cell)] + 17.8)
                    * (daily_tmax_celsius[(row, cell)] - daily_tmin_celsius[(row, cell)]).powf(0.5)
                    * 0.408
                    * extraterrestrial;
                row += 366;
            }
        }
    }
    Ok(pet)
}
