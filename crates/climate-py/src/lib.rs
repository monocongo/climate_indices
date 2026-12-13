//! PyO3/NumPy bindings that expose `climate-indices` as `climate_indices._native`.
//!
//! This is the only crate that knows about Python. It converts arrays and
//! errors at the boundary and holds no climate algorithm of its own; the
//! Python package decides when to call it and falls back to its pure-Python
//! implementation when the extension is not installed. Inputs must already be
//! float64 arrays; occurrence masks use bool and indices use int64. Extraction
//! fails with `TypeError` rather than casting.

use numpy::ndarray::{Array, Array1, Array2, CowArray, Dimension, ShapeBuilder};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use climate_indices::fire::{DayLength, KbdiCell};
use climate_indices::recurrence::RecurrenceInputs;

mod palmer;
mod pet;

type ParameterArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type ResampleArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type PearsonArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
);
type LogLogisticArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
);
type BetaArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type RunArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

// A recurrence step produced a non-finite value from finite inputs.
//
// Distinct from `PyValueError` so the Python dispatch can raise the
// `InvalidArgumentError` the pure-Python driver raises, without inspecting a
// message to tell the two apart.
create_exception!(_native, NonFiniteResultError, PyValueError);

// A calibration stage could not produce a usable value.
//
// The message is the Python one; the Palmer dispatch raises the
// `ConvergenceError` the pure-Python path raises.
create_exception!(_native, NoConvergenceError, PyValueError);

fn climate_error(error: climate_indices::ClimateError) -> PyErr {
    let message = error.to_string();
    match error {
        climate_indices::ClimateError::NonFinite { .. } => NonFiniteResultError::new_err(message),
        climate_indices::ClimateError::NoConvergence { .. } => NoConvergenceError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// Copy a boolean or integer input, rejecting the layouts rust-numpy cannot
/// view safely: an unaligned or empty array reaches `as_array` as a possibly
/// shifted pointer, the hazard `checked_view` guards against below.
///
/// `element` names the dtype in the error.
fn copy_indexed<T: numpy::Element + Copy, D: Dimension>(
    array: &PyReadonlyArray<'_, T, D>,
    element: &str,
) -> PyResult<Array<T, D>> {
    if !array.is_aligned() || !array.data().is_aligned() {
        return Err(PyValueError::new_err(format!("unaligned {element} array")));
    }
    if array.is_empty() {
        return Array::from_shape_vec(array.dims(), Vec::new())
            .map_err(|error| PyValueError::new_err(error.to_string()));
    }
    Ok(array.as_array().to_owned())
}

fn checked_view<'a, D: Dimension>(
    array: &'a PyReadonlyArray<'_, f64, D>,
) -> PyResult<CowArray<'a, f64, D>> {
    if !array.is_aligned() || !array.data().is_aligned() {
        return Err(PyValueError::new_err("unaligned float64 array"));
    }
    // rust-numpy normalizes negative strides by shifting the data pointer, even
    // on empty axes. Avoid creating a possibly unaligned/out-of-bounds view.
    if array.is_empty() {
        return Array::from_shape_vec(array.dims(), Vec::new())
            .map(CowArray::from)
            .map_err(|error| PyValueError::new_err(error.to_string()));
    }
    Ok(array.as_array().into())
}

fn checked_copy<D: Dimension>(array: &PyReadonlyArray<'_, f64, D>) -> PyResult<Array<f64, D>> {
    // Copy before `detach`: another Python thread may mutate caller-owned storage.
    Ok(checked_view(array)?.into_owned())
}

/// `checked_copy` with a standard-layout result.
///
/// `empirical_transform` reuses the values copy as its result buffer and returns a
/// C-ordered array. `into_owned` keeps a contiguous view's layout, so a
/// non-standard input is copied in logical order instead.
fn checked_copy_standard<D: Dimension>(
    array: &PyReadonlyArray<'_, f64, D>,
) -> PyResult<Array<f64, D>> {
    let view = checked_view(array)?;
    if view.is_standard_layout() {
        return Ok(view.into_owned());
    }
    Array::from_shape_vec(view.raw_dim(), view.iter().copied().collect())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// A validity mask.
fn checked_copy_flags<D: Dimension>(
    array: &PyReadonlyArray<'_, bool, D>,
) -> PyResult<Array<bool, D>> {
    copy_indexed(array, "bool")
}

/// A calendar or gap-count array.
fn checked_copy_counts<D: Dimension>(
    array: &PyReadonlyArray<'_, i64, D>,
) -> PyResult<Array<i64, D>> {
    copy_indexed(array, "int64")
}

/// Compound bootstrap metrics from Python-generated whole-year indices.
#[pyfunction]
fn compound_resample_metrics<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray3<'py, bool>,
    paired_years: PyReadonlyArray2<'py, i64>,
    null_years: PyReadonlyArray3<'py, i64>,
    statistic: &str,
    groupby: &str,
) -> PyResult<ResampleArrays<'py>> {
    use climate_indices::compound::{GroupBy, Statistic};
    let statistic = match statistic {
        "joint_probability" => Statistic::JointProbability,
        "likelihood_multiplication_factor" => Statistic::LikelihoodMultiplicationFactor,
        "conditional_probability" => Statistic::ConditionalProbability,
        _ => return Err(PyValueError::new_err("unknown compound statistic")),
    };
    let groupby = match groupby {
        "month" => GroupBy::Month,
        "pooled" => GroupBy::Pooled,
        _ => return Err(PyValueError::new_err("unknown compound groupby")),
    };
    let rows = checked_copy_flags(&rows)?;
    let paired_years = checked_copy_counts(&paired_years)?;
    let null_years = checked_copy_counts(&null_years)?;
    let (paired, null) = py
        .detach(|| {
            climate_indices::compound::resample_metrics(
                rows.view(),
                paired_years.view(),
                null_years.view(),
                statistic,
                groupby,
            )
        })
        .map_err(climate_error)?;
    Ok((paired.into_pyarray(py), null.into_pyarray(py)))
}

/// Trailing sums of a (steps, cells) block in Spatial Block reduction order.
#[pyfunction]
fn trailing_sum<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    scale: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let values = checked_copy(&values)?;
    if scale == 1 {
        // an identity result: the kernel would clone the input a second time
        return Ok(values.into_pyarray(py));
    }
    py.detach(|| climate_indices::aggregation::trailing_sum(values.view(), scale))
        .map(|sums| sums.into_pyarray(py))
        .map_err(climate_error)
}

/// Gamma shape and scale per column of a (years, columns) calibration block.
#[pyfunction]
fn gamma_parameters<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<ParameterArrays<'py>> {
    let calibration = checked_copy(&calibration)?;
    let (alphas, betas) =
        py.detach(|| climate_indices::gamma::gamma_parameters(calibration.view()));
    Ok((alphas.into_pyarray(py), betas.into_pyarray(py)))
}

/// Zero-inflated gamma CDF of a (years, columns) block, one parameter per column.
#[pyfunction]
fn gamma_probabilities<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    alphas: PyReadonlyArray1<'py, f64>,
    betas: PyReadonlyArray1<'py, f64>,
    probabilities_of_zero: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, alphas, betas, probabilities_of_zero) = (
        checked_copy(&values)?,
        checked_copy(&alphas)?,
        checked_copy(&betas)?,
        checked_copy(&probabilities_of_zero)?,
    );
    py.detach(|| {
        climate_indices::gamma::gamma_probabilities(
            values.view(),
            alphas.view(),
            betas.view(),
            probabilities_of_zero.view(),
        )
    })
    .map(|probabilities| probabilities.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Calibration normals, one per column of a (years, periods*columns) block.
#[pyfunction]
fn pnp_normals<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // np.nansum replaces NaNs in a K-order copy. Preserve its unit-stride year
    // axis even when ndarray's copy of a noncontiguous input is C-ordered.
    let strides = calibration.strides();
    let fortran = strides[0] != 0 && strides[0].unsigned_abs() < strides[1].unsigned_abs();
    let calibration = checked_copy(&calibration)?;
    let calibration = if fortran && calibration.strides()[0] != 1 {
        Array::from_shape_fn(calibration.raw_dim().f(), |index| calibration[index])
    } else {
        calibration
    };
    Ok(py
        .detach(|| climate_indices::pnp::pnp_normals(calibration.view()))
        .into_pyarray(py))
}

/// Percentage of normal, element-wise or per cell of a (time, columns) block.
#[pyfunction]
fn pnp_percentages<'py>(
    py: Python<'py>,
    scale_sums: PyReadonlyArray2<'py, f64>,
    normals: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // A division per element costs about what copying `scale_sums` to release
    // the GIL would, and the copy would add an input-sized buffer: keep the GIL.
    let scale_sums = checked_view(&scale_sums)?;
    let normals = checked_view(&normals)?;
    climate_indices::pnp::pnp_percentages(scale_sums.view(), normals.view())
        .map(|percentages| percentages.into_pyarray(py))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Precipitation Concentration Index of one year of daily rainfall.
#[pyfunction]
fn pci(rainfall: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let rainfall = checked_copy(&rainfall)?;
    climate_indices::pci::pci(rainfall.view())
        .ok_or_else(|| PyValueError::new_err("pci requires a 365- or 366-day year"))
}

/// Left-censored partial L-moments of a (time, cells) block, shaped (3, cells).
#[pyfunction]
fn samlmu_censored<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let values = checked_copy(&values)?;
    py.detach(|| climate_indices::lmoments::censored_lmoments(values.view(), threshold))
        .map(|moments| moments.into_pyarray(py))
        .map_err(climate_error)
}

fn censored_distribution(name: &str) -> PyResult<climate_indices::lmoments::CensoredDistribution> {
    use climate_indices::lmoments::CensoredDistribution;
    match name {
        "gev" => Ok(CensoredDistribution::Gev),
        "glo" => Ok(CensoredDistribution::Glo),
        _ => Err(PyValueError::new_err(format!(
            "Unknown distribution '{name}'; expected one of gev, glo"
        ))),
    }
}

/// Location, scale, and shape per column of a left-censored fit.
type CensoredFitArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Left-censored GEV or GLO fit of a (time, cells) block.
#[pyfunction]
fn fit_censored<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    threshold: f64,
    distribution: &str,
) -> PyResult<CensoredFitArrays<'py>> {
    let distribution = censored_distribution(distribution)?;
    let values = checked_copy(&values)?;
    let fit = py
        .detach(|| climate_indices::lmoments::fit_censored(values.view(), threshold, distribution))
        .map_err(climate_error)?;
    Ok((
        fit.locs.into_pyarray(py),
        fit.scales.into_pyarray(py),
        fit.shapes.into_pyarray(py),
    ))
}

fn zero_inflated_distribution(
    name: &str,
) -> PyResult<climate_indices::zero_inflated::Distribution> {
    use climate_indices::zero_inflated::Distribution;
    match name {
        "pe3" => Ok(Distribution::Pe3),
        "gev" => Ok(Distribution::Gev),
        "glo" => Ok(Distribution::Glo),
        _ => Err(PyValueError::new_err(format!(
            "Unknown distribution '{name}'; expected one of pe3, gev, glo"
        ))),
    }
}

/// Probability of zero, location, scale, and shape, one value per column.
type ZeroInflatedArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Zero-inflated fit of a (time, cells) block of non-negative values.
#[pyfunction]
fn zero_inflated_parameters<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    distribution: &str,
) -> PyResult<ZeroInflatedArrays<'py>> {
    let distribution = zero_inflated_distribution(distribution)?;
    let values = checked_copy(&values)?;
    let fit = py
        .detach(|| {
            climate_indices::zero_inflated::zero_inflated_parameters(values.view(), distribution)
        })
        .map_err(climate_error)?;
    Ok((
        fit.probabilities_of_zero.into_pyarray(py),
        fit.locs.into_pyarray(py),
        fit.scales.into_pyarray(py),
        fit.shapes.into_pyarray(py),
    ))
}

/// Zero-inflated CDF of a (time, cells) block, one parameter set per column.
#[pyfunction]
fn zero_inflated_cdf<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    probabilities_of_zero: PyReadonlyArray1<'py, f64>,
    locs: PyReadonlyArray1<'py, f64>,
    scales: PyReadonlyArray1<'py, f64>,
    shapes: PyReadonlyArray1<'py, f64>,
    distribution: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let distribution = zero_inflated_distribution(distribution)?;
    let (values, probabilities_of_zero, locs, scales, shapes) = (
        checked_copy(&values)?,
        checked_copy(&probabilities_of_zero)?,
        checked_copy(&locs)?,
        checked_copy(&scales)?,
        checked_copy(&shapes)?,
    );
    py.detach(|| {
        climate_indices::zero_inflated::zero_inflated_cdf(
            values.view(),
            probabilities_of_zero.view(),
            locs.view(),
            scales.view(),
            shapes.view(),
            distribution,
        )
    })
    .map(|cdf| cdf.into_pyarray(py))
    .map_err(climate_error)
}

/// Pearson Type III probability of zero, loc, scale, and skew per column of a
/// (years, columns) calibration block, plus which columns could be fitted.
#[pyfunction]
fn pearson_parameters<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<PearsonArrays<'py>> {
    let calibration = checked_copy(&calibration)?;
    let fit = py.detach(|| climate_indices::pearson::pearson_parameters(calibration.view()));
    Ok((
        fit.probabilities_of_zero.into_pyarray(py),
        fit.locs.into_pyarray(py),
        fit.scales.into_pyarray(py),
        fit.skews.into_pyarray(py),
        fit.valid.into_pyarray(py),
    ))
}

/// `scipy.stats.pearson3.cdf` of a (years, columns) block, one parameter set per column.
#[pyfunction]
fn pearson_cdf<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    skews: PyReadonlyArray1<'py, f64>,
    locs: PyReadonlyArray1<'py, f64>,
    scales: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, skews, locs, scales) = (
        checked_copy(&values)?,
        checked_copy(&skews)?,
        checked_copy(&locs)?,
        checked_copy(&scales)?,
    );
    py.detach(|| {
        climate_indices::pearson::pearson_cdf_block(
            values.view(),
            skews.view(),
            locs.view(),
            scales.view(),
        )
    })
    .map(|cdf| cdf.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Gamma KS statistics from copied calibration arrays; warning policy stays in Python.
#[pyfunction]
fn gamma_ks_statistics<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    alphas: PyReadonlyArray1<'py, f64>,
    betas: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (values, alphas, betas) = (
        checked_copy(&values)?,
        checked_copy(&alphas)?,
        checked_copy(&betas)?,
    );
    py.detach(|| {
        climate_indices::gamma::gamma_ks_statistics(values.view(), alphas.view(), betas.view())
    })
    .map(|statistics| statistics.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Pearson KS statistics from copied calibration arrays; warning policy stays in Python.
#[pyfunction]
fn pearson_ks_statistics<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    skews: PyReadonlyArray1<'py, f64>,
    locs: PyReadonlyArray1<'py, f64>,
    scales: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (values, skews, locs, scales) = (
        checked_copy(&values)?,
        checked_copy(&skews)?,
        checked_copy(&locs)?,
        checked_copy(&scales)?,
    );
    py.detach(|| {
        climate_indices::pearson::pearson_ks_statistics(
            values.view(),
            skews.view(),
            locs.view(),
            scales.view(),
        )
    })
    .map(|statistics| statistics.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Generalized logistic loc, scale, and shape per column of a (years, columns)
/// calibration block, plus which columns could be fitted.
#[pyfunction]
fn loglogistic_parameters<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<LogLogisticArrays<'py>> {
    let calibration = checked_copy(&calibration)?;
    let fit =
        py.detach(|| climate_indices::loglogistic::loglogistic_parameters(calibration.view()));
    Ok((
        fit.locs.into_pyarray(py),
        fit.scales.into_pyarray(py),
        fit.shapes.into_pyarray(py),
        fit.valid.into_pyarray(py),
    ))
}

/// Generalized logistic CDF of a (years, columns) block, one parameter set per column.
#[pyfunction]
fn loglogistic_cdf<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    locs: PyReadonlyArray1<'py, f64>,
    scales: PyReadonlyArray1<'py, f64>,
    shapes: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, locs, scales, shapes) = (
        checked_copy(&values)?,
        checked_copy(&locs)?,
        checked_copy(&scales)?,
        checked_copy(&shapes)?,
    );
    py.detach(|| {
        climate_indices::loglogistic::loglogistic_cdf_block(
            values.view(),
            locs.view(),
            scales.view(),
            shapes.view(),
        )
    })
    .map(|cdf| cdf.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Beta shapes alpha and beta, and the masses at 0 and 1, per column of a (years, columns)
/// calibration block.
#[pyfunction]
fn beta_parameters<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<BetaArrays<'py>> {
    let calibration = checked_copy(&calibration)?;
    let fit = py.detach(|| climate_indices::beta::beta_parameters(calibration.view()));
    Ok((
        fit.alphas.into_pyarray(py),
        fit.betas.into_pyarray(py),
        fit.prob_zero.into_pyarray(py),
        fit.prob_one.into_pyarray(py),
    ))
}

/// Beta CDF of a (years, columns) block, one (alpha, beta) per column.
#[pyfunction]
fn beta_cdf<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    alphas: PyReadonlyArray1<'py, f64>,
    betas: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, alphas, betas) = (
        checked_copy(&values)?,
        checked_copy(&alphas)?,
        checked_copy(&betas)?,
    );
    py.detach(|| climate_indices::beta::beta_cdf_block(values.view(), alphas.view(), betas.view()))
        .map(|cdf| cdf.into_pyarray(py))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Generalized extreme-value loc, scale, and shape per column of a (years, columns)
/// calibration block, plus which columns could be fitted.
#[pyfunction]
fn gev_parameters<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
) -> PyResult<LogLogisticArrays<'py>> {
    let calibration = checked_copy(&calibration)?;
    let fit = py.detach(|| climate_indices::gev::gev_parameters(calibration.view()));
    Ok((
        fit.locs.into_pyarray(py),
        fit.scales.into_pyarray(py),
        fit.shapes.into_pyarray(py),
        fit.valid.into_pyarray(py),
    ))
}

/// SEI plotting positions, with an optional in-place inverse normal transform.
#[pyfunction]
fn empirical_transform<'py>(
    py: Python<'py>,
    calibration: PyReadonlyArray2<'py, f64>,
    values: PyReadonlyArray2<'py, f64>,
    normal: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let calibration = checked_copy(&calibration)?;
    // The values copy doubles as the result: the in-place rank overwrites it.
    let mut values = checked_copy_standard(&values)?;
    py.detach(|| {
        climate_indices::empirical::plotting_positions_in_place(
            calibration.view(),
            values.view_mut(),
        )?;
        if normal {
            values.mapv_inplace(climate_indices::special::ndtri);
        }
        Ok(values)
    })
    .map(|result| result.into_pyarray(py))
    .map_err(climate_error)
}

/// `scipy.stats.norm.ppf` applied element-wise to an array of any shape.
#[pyfunction]
fn norm_ppf<'py>(
    py: Python<'py>,
    probabilities: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    elementwise(py, probabilities, climate_indices::special::norm_ppf)
}

/// The Hastings inverse-normal approximation applied element-wise to an array of any shape.
#[pyfunction]
fn hastings_inverse_normal<'py>(
    py: Python<'py>,
    probabilities: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    elementwise(
        py,
        probabilities,
        climate_indices::eddi::hastings_inverse_normal,
    )
}

/// Empirical rank count and Tukey plotting position for one calendar period.
#[pyfunction]
fn tukey_probabilities<'py>(
    py: Python<'py>,
    climatology: PyReadonlyArray2<'py, f64>,
    values: PyReadonlyArray2<'py, f64>,
    pads: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (climatology, values, pads) = (
        checked_copy(&climatology)?,
        checked_copy(&values)?,
        checked_copy(&pads)?,
    );
    py.detach(|| {
        climate_indices::eddi::tukey_probabilities(climatology.view(), values.view(), pads.view())
    })
    .map(|probabilities| probabilities.into_pyarray(py))
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Apply a scalar kernel element-wise, preserving the input's shape.
fn elementwise<'py>(
    py: Python<'py>,
    values: PyReadonlyArrayDyn<'py, f64>,
    kernel: fn(f64) -> f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if !values.is_aligned() || !values.data().is_aligned() {
        return Err(PyValueError::new_err("unaligned float64 array"));
    }
    // Flatten first: rust-numpy's ndarray conversion is limited to 32 dimensions.
    let shape = values.shape().to_vec();
    let flat = values
        .reshape_with_order([values.len()], numpy::npyffi::NPY_ORDER::NPY_CORDER)?
        .readonly();
    let flat = checked_copy(&flat)?;
    py.detach(|| flat.mapv(kernel))
        .into_pyarray(py)
        .reshape(shape)
}

/// The recurrence bookkeeping every recurrence kernel (fire and flood) takes,
/// copied at the boundary.
struct RecurrenceArgs<'py> {
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    in_season: Option<PyReadonlyArray2<'py, bool>>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
}

/// The copied, owned form of [`RecurrenceArgs`], borrowed by the kernel call.
struct RecurrenceArrays {
    weather_valid: Array2<bool>,
    static_valid: Array1<bool>,
    in_season: Option<Array2<bool>>,
    trailing_gap_days: Array1<i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
}

impl<'py> RecurrenceArgs<'py> {
    fn copy(&self) -> PyResult<RecurrenceArrays> {
        Ok(RecurrenceArrays {
            weather_valid: checked_copy_flags(&self.weather_valid)?,
            static_valid: checked_copy_flags(&self.static_valid)?,
            in_season: self
                .in_season
                .as_ref()
                .map(checked_copy_flags)
                .transpose()?,
            trailing_gap_days: checked_copy_counts(&self.trailing_gap_days)?,
            spin_up: self.spin_up,
            nan_policy: self.nan_policy.clone(),
            max_gap_days: self.max_gap_days,
            record: self.record,
        })
    }
}

impl RecurrenceArrays {
    fn inputs(&self) -> PyResult<RecurrenceInputs<'_>> {
        climate_indices::recurrence::recurrence_inputs(
            self.weather_valid.view(),
            self.static_valid.view(),
            self.in_season.as_ref().map(|season| season.view()),
            self.trailing_gap_days.view(),
            self.spin_up,
            &self.nan_policy,
            self.max_gap_days,
        )
        .map_err(climate_error)
    }
}

/// One moisture code's run: its recorded history, final value, and gap counts.
type CodeRunArrays<'py> = (
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

/// A KBDI run: its recorded history, final index and wet spell, and gap counts.
type KbdiRunArrays<'py> = (
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

fn code_run_arrays<'py>(
    py: Python<'py>,
    run: climate_indices::fire::CodeRun,
) -> CodeRunArrays<'py> {
    (
        run.values.map(|values| values.into_pyarray(py)),
        run.code.into_pyarray(py),
        run.trailing_gap_days.map(|gaps| gaps.into_pyarray(py)),
    )
}

/// The Fine Fuel Moisture Code over the whole time axis.
#[pyfunction]
#[pyo3(signature = (temperature_celsius, relative_humidity_percent, wind_speed_kilometers_per_hour, precipitation_mm, initial_ffmc, weather_valid, static_valid, in_season, trailing_gap_days, spin_up, nan_policy, max_gap_days, record))]
#[allow(clippy::too_many_arguments)]
fn ffmc<'py>(
    py: Python<'py>,
    temperature_celsius: PyReadonlyArray2<'py, f64>,
    relative_humidity_percent: PyReadonlyArray2<'py, f64>,
    wind_speed_kilometers_per_hour: PyReadonlyArray2<'py, f64>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    initial_ffmc: PyReadonlyArray1<'py, f64>,
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    in_season: Option<PyReadonlyArray2<'py, bool>>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
) -> PyResult<CodeRunArrays<'py>> {
    let recurrence = RecurrenceArgs {
        weather_valid,
        static_valid,
        in_season,
        trailing_gap_days,
        spin_up,
        nan_policy,
        max_gap_days,
        record,
    }
    .copy()?;
    let temperature_celsius = checked_copy(&temperature_celsius)?;
    let relative_humidity_percent = checked_copy(&relative_humidity_percent)?;
    let wind = checked_copy(&wind_speed_kilometers_per_hour)?;
    let precipitation = checked_copy(&precipitation_mm)?;
    let initial_ffmc = checked_copy(&initial_ffmc)?;
    let inputs = recurrence.inputs()?;
    let run = py
        .detach(|| {
            climate_indices::fire::ffmc(
                temperature_celsius.view(),
                relative_humidity_percent.view(),
                wind.view(),
                precipitation.view(),
                initial_ffmc.view(),
                &inputs,
                recurrence.record,
            )
        })
        .map_err(climate_error)?;
    Ok(code_run_arrays(py, run))
}

/// The Duff Moisture Code over the whole time axis.
#[pyfunction]
#[pyo3(signature = (temperature_celsius, relative_humidity_percent, precipitation_mm, day_length_table, months, day_length_band, initial_dmc, weather_valid, static_valid, in_season, trailing_gap_days, spin_up, nan_policy, max_gap_days, record))]
#[allow(clippy::too_many_arguments)]
fn duff_moisture_code<'py>(
    py: Python<'py>,
    temperature_celsius: PyReadonlyArray2<'py, f64>,
    relative_humidity_percent: PyReadonlyArray2<'py, f64>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    day_length_table: PyReadonlyArray2<'py, f64>,
    months: PyReadonlyArray2<'py, i64>,
    day_length_band: PyReadonlyArray1<'py, i64>,
    initial_dmc: PyReadonlyArray1<'py, f64>,
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    in_season: Option<PyReadonlyArray2<'py, bool>>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
) -> PyResult<CodeRunArrays<'py>> {
    let recurrence = RecurrenceArgs {
        weather_valid,
        static_valid,
        in_season,
        trailing_gap_days,
        spin_up,
        nan_policy,
        max_gap_days,
        record,
    }
    .copy()?;
    let temperature_celsius = checked_copy(&temperature_celsius)?;
    let relative_humidity_percent = checked_copy(&relative_humidity_percent)?;
    let precipitation = checked_copy(&precipitation_mm)?;
    let day_length_table = checked_copy(&day_length_table)?;
    let months = checked_copy_counts(&months)?;
    let day_length_band = checked_copy_counts(&day_length_band)?;
    let day_length = DayLength {
        table: day_length_table.view(),
        band: day_length_band.view(),
        months: months.view(),
    };
    let initial_dmc = checked_copy(&initial_dmc)?;
    let inputs = recurrence.inputs()?;
    let run = py
        .detach(|| {
            climate_indices::fire::dmc(
                temperature_celsius.view(),
                relative_humidity_percent.view(),
                precipitation.view(),
                &day_length,
                initial_dmc.view(),
                &inputs,
                recurrence.record,
            )
        })
        .map_err(climate_error)?;
    Ok(code_run_arrays(py, run))
}

/// The Drought Code over the whole time axis.
#[pyfunction]
#[pyo3(signature = (temperature_celsius, precipitation_mm, day_length_table, months, day_length_band, initial_dc, weather_valid, static_valid, in_season, trailing_gap_days, spin_up, nan_policy, max_gap_days, record))]
#[allow(clippy::too_many_arguments)]
fn drought_code<'py>(
    py: Python<'py>,
    temperature_celsius: PyReadonlyArray2<'py, f64>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    day_length_table: PyReadonlyArray2<'py, f64>,
    months: PyReadonlyArray2<'py, i64>,
    day_length_band: PyReadonlyArray1<'py, i64>,
    initial_dc: PyReadonlyArray1<'py, f64>,
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    in_season: Option<PyReadonlyArray2<'py, bool>>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
) -> PyResult<CodeRunArrays<'py>> {
    let recurrence = RecurrenceArgs {
        weather_valid,
        static_valid,
        in_season,
        trailing_gap_days,
        spin_up,
        nan_policy,
        max_gap_days,
        record,
    }
    .copy()?;
    let temperature_celsius = checked_copy(&temperature_celsius)?;
    let precipitation = checked_copy(&precipitation_mm)?;
    let day_length_table = checked_copy(&day_length_table)?;
    let months = checked_copy_counts(&months)?;
    let day_length_band = checked_copy_counts(&day_length_band)?;
    let day_length = DayLength {
        table: day_length_table.view(),
        band: day_length_band.view(),
        months: months.view(),
    };
    let initial_dc = checked_copy(&initial_dc)?;
    let inputs = recurrence.inputs()?;
    let run = py
        .detach(|| {
            climate_indices::fire::dc(
                temperature_celsius.view(),
                precipitation.view(),
                &day_length,
                initial_dc.view(),
                &inputs,
                recurrence.record,
            )
        })
        .map_err(climate_error)?;
    Ok(code_run_arrays(py, run))
}

/// KBDI over the whole time axis: history, final index and wet spell, gap counts.
#[pyfunction]
#[pyo3(signature = (precipitation_mm, maximum_temperature_celsius, mean_annual_precipitation_mm, initial_kbdi, initial_wet_spell_precipitation, weather_valid, static_valid, in_season, trailing_gap_days, spin_up, nan_policy, max_gap_days, record))]
#[allow(clippy::too_many_arguments)]
fn kbdi<'py>(
    py: Python<'py>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    maximum_temperature_celsius: PyReadonlyArray2<'py, f64>,
    mean_annual_precipitation_mm: PyReadonlyArray1<'py, f64>,
    initial_kbdi: PyReadonlyArray1<'py, f64>,
    initial_wet_spell_precipitation: PyReadonlyArray1<'py, f64>,
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    in_season: Option<PyReadonlyArray2<'py, bool>>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
) -> PyResult<KbdiRunArrays<'py>> {
    let recurrence = RecurrenceArgs {
        weather_valid,
        static_valid,
        in_season,
        trailing_gap_days,
        spin_up,
        nan_policy,
        max_gap_days,
        record,
    }
    .copy()?;
    let precipitation = checked_copy(&precipitation_mm)?;
    let temperature = checked_copy(&maximum_temperature_celsius)?;
    let mean_annual_precipitation = checked_copy(&mean_annual_precipitation_mm)?;
    let initial_kbdi = checked_copy(&initial_kbdi)?;
    let initial_wet_spell_precipitation = checked_copy(&initial_wet_spell_precipitation)?;
    if initial_kbdi.len() != initial_wet_spell_precipitation.len() {
        return Err(PyValueError::new_err(format!(
            "initial_wet_spell_precipitation has {} cells, expected {}",
            initial_wet_spell_precipitation.len(),
            initial_kbdi.len()
        )));
    }
    let initial_state: Vec<KbdiCell> = initial_kbdi
        .iter()
        .zip(&initial_wet_spell_precipitation)
        .map(|(&kbdi, &wet_spell_precipitation)| KbdiCell {
            kbdi,
            wet_spell_precipitation,
        })
        .collect();
    let inputs = recurrence.inputs()?;
    let run = py
        .detach(|| {
            climate_indices::fire::kbdi(
                precipitation.view(),
                temperature.view(),
                mean_annual_precipitation.view(),
                &initial_state,
                &inputs,
                recurrence.record,
            )
        })
        .map_err(climate_error)?;
    Ok((
        run.values.map(|values| values.into_pyarray(py)),
        run.state
            .iter()
            .map(|cell| cell.kbdi)
            .collect::<Array1<f64>>()
            .into_pyarray(py),
        run.state
            .iter()
            .map(|cell| cell.wet_spell_precipitation)
            .collect::<Array1<f64>>()
            .into_pyarray(py),
        run.trailing_gap_days.map(|gaps| gaps.into_pyarray(py)),
    ))
}

/// The Initial Spread Index of a (days, cells) FFMC and km/h wind block.
#[pyfunction]
fn initial_spread_index<'py>(
    py: Python<'py>,
    ffmc: PyReadonlyArray2<'py, f64>,
    wind_speed_kilometers_per_hour: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ffmc = checked_copy(&ffmc)?;
    let wind = checked_copy(&wind_speed_kilometers_per_hour)?;
    py.detach(|| climate_indices::fire::initial_spread_index(ffmc.view(), wind.view()))
        .map(|result| result.into_pyarray(py))
        .map_err(climate_error)
}

/// The Buildup Index of a (days, cells) DMC and DC block.
#[pyfunction]
fn buildup_index<'py>(
    py: Python<'py>,
    dmc: PyReadonlyArray2<'py, f64>,
    dc: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let dmc = checked_copy(&dmc)?;
    let dc = checked_copy(&dc)?;
    py.detach(|| climate_indices::fire::buildup_index(dmc.view(), dc.view()))
        .map(|result| result.into_pyarray(py))
        .map_err(climate_error)
}

/// The Canadian Fire Weather Index of a (days, cells) ISI and BUI block.
#[pyfunction]
fn fwi<'py>(
    py: Python<'py>,
    isi: PyReadonlyArray2<'py, f64>,
    bui: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let isi = checked_copy(&isi)?;
    let bui = checked_copy(&bui)?;
    py.detach(|| climate_indices::fire::fwi(isi.view(), bui.view()))
        .map(|result| result.into_pyarray(py))
        .map_err(climate_error)
}

/// The Daily Severity Rating of a (days, cells) Canadian FWI block.
#[pyfunction]
fn daily_severity_rating<'py>(
    py: Python<'py>,
    fwi: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fwi = checked_copy(&fwi)?;
    Ok(py
        .detach(|| climate_indices::fire::daily_severity_rating(fwi.view()))
        .into_pyarray(py))
}

/// The spring start-up Drought Code after overwintering (Lawson and Armitage, 2008, Eq. 2-4).
#[pyfunction]
fn overwinter_dc<'py>(
    py: Python<'py>,
    final_fall_dc: PyReadonlyArray2<'py, f64>,
    overwinter_precipitation_mm: PyReadonlyArray2<'py, f64>,
    carry_over_fraction: f64,
    wetting_efficiency: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let final_fall_dc = checked_copy(&final_fall_dc)?;
    let precipitation = checked_copy(&overwinter_precipitation_mm)?;
    py.detach(|| {
        climate_indices::fire::overwinter_dc(
            final_fall_dc.view(),
            precipitation.view(),
            carry_over_fraction,
            wetting_efficiency,
        )
    })
    .map(|result| result.into_pyarray(py))
    .map_err(climate_error)
}

/// Daily effective precipitation of a (days, cells) block (Byun and Wilhite, 1999, Eq. 2).
#[pyfunction]
fn effective_precipitation<'py>(
    py: Python<'py>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    duration: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let precipitation = checked_copy(&precipitation_mm)?;
    py.detach(|| climate_indices::flood::effective_precipitation(precipitation.view(), duration))
        .map(|pe| pe.into_pyarray(py))
        .map_err(climate_error)
}

/// Fixed-window EDI of an all-leap (years, columns) block over its calibration rows.
#[pyfunction]
fn edi<'py>(
    py: Python<'py>,
    years: PyReadonlyArray2<'py, f64>,
    calibration_start: usize,
    calibration_end: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let years = checked_copy(&years)?;
    py.detach(|| climate_indices::flood::edi(years.view(), calibration_start..calibration_end))
        .map(|index| index.into_pyarray(py))
        .map_err(climate_error)
}

/// The Flood Index of a (days, cells) PE block against its calibration-year maxima.
#[pyfunction]
fn flood_index<'py>(
    py: Python<'py>,
    pe: PyReadonlyArray2<'py, f64>,
    first_start: usize,
    calibration_years: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pe = checked_copy(&pe)?;
    py.detach(|| climate_indices::flood::flood_index(pe.view(), first_start, calibration_years))
        .map(|index| index.into_pyarray(py))
        .map_err(climate_error)
}

/// The Antecedent Precipitation Index over the whole time axis: history, final API, gap counts.
#[pyfunction]
#[pyo3(signature = (precipitation_mm, k, initial_api, weather_valid, static_valid, trailing_gap_days, spin_up, nan_policy, max_gap_days, record))]
#[allow(clippy::too_many_arguments)]
fn antecedent_precipitation_index<'py>(
    py: Python<'py>,
    precipitation_mm: PyReadonlyArray2<'py, f64>,
    k: f64,
    initial_api: PyReadonlyArray1<'py, f64>,
    weather_valid: PyReadonlyArray2<'py, bool>,
    static_valid: PyReadonlyArray1<'py, bool>,
    trailing_gap_days: PyReadonlyArray1<'py, i64>,
    spin_up: usize,
    nan_policy: String,
    max_gap_days: i64,
    record: bool,
) -> PyResult<CodeRunArrays<'py>> {
    let recurrence = RecurrenceArgs {
        weather_valid,
        static_valid,
        in_season: None,
        trailing_gap_days,
        spin_up,
        nan_policy,
        max_gap_days,
        record,
    }
    .copy()?;
    let precipitation = checked_copy(&precipitation_mm)?;
    let initial_api = checked_copy(&initial_api)?;
    let inputs = recurrence.inputs()?;
    let run = py
        .detach(|| {
            climate_indices::flood::antecedent_precipitation_index(
                precipitation.view(),
                k,
                initial_api.view(),
                &inputs,
                recurrence.record,
            )
        })
        .map_err(climate_error)?;
    Ok((
        run.values.map(|values| values.into_pyarray(py)),
        Array1::from(run.state).into_pyarray(py),
        run.trailing_gap_days.map(|gaps| gaps.into_pyarray(py)),
    ))
}

/// Flat run metrics of a (steps, cells) block, ordered by cell and start.
#[pyfunction]
fn identify_runs<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    threshold: f64,
    direction: &str,
    min_duration: usize,
    max_gap: usize,
) -> PyResult<RunArrays<'py>> {
    use climate_indices::runs::Direction;

    let direction = match direction {
        "below" => Direction::Below,
        "above" => Direction::Above,
        _ => {
            return Err(PyValueError::new_err(
                "direction must be 'below' or 'above'",
            ));
        }
    };
    let values = checked_copy(&values)?;
    let result = py.detach(|| {
        climate_indices::runs::identify_runs(
            values.view(),
            threshold,
            direction,
            min_duration,
            max_gap,
        )
    });
    let indices = |values: Vec<usize>| {
        Array1::from_iter(values.into_iter().map(|value| value as i64)).into_pyarray(py)
    };
    Ok((
        indices(result.cell),
        indices(result.start),
        indices(result.end),
        indices(result.duration),
        Array1::from(result.magnitude).into_pyarray(py),
        Array1::from(result.intensity).into_pyarray(py),
        Array1::from(result.peak_value).into_pyarray(py),
        indices(result.peak_index),
        Array1::from(result.interarrival).into_pyarray(py),
    ))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", climate_indices::VERSION)?;
    m.add(
        "NonFiniteResultError",
        m.py().get_type::<NonFiniteResultError>(),
    )?;
    m.add(
        "NoConvergenceError",
        m.py().get_type::<NoConvergenceError>(),
    )?;
    m.add_function(wrap_pyfunction!(compound_resample_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(trailing_sum, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(pnp_normals, m)?)?;
    m.add_function(wrap_pyfunction!(pnp_percentages, m)?)?;
    m.add_function(wrap_pyfunction!(pci, m)?)?;
    m.add_function(wrap_pyfunction!(samlmu_censored, m)?)?;
    m.add_function(wrap_pyfunction!(fit_censored, m)?)?;
    m.add_function(wrap_pyfunction!(zero_inflated_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(zero_inflated_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(pearson_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(pearson_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(pearson_ks_statistics, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_ks_statistics, m)?)?;
    m.add_function(wrap_pyfunction!(loglogistic_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(loglogistic_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(beta_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(beta_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(gev_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(norm_ppf, m)?)?;
    m.add_function(wrap_pyfunction!(empirical_transform, m)?)?;
    m.add_function(wrap_pyfunction!(tukey_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(hastings_inverse_normal, m)?)?;
    m.add_function(wrap_pyfunction!(ffmc, m)?)?;
    m.add_function(wrap_pyfunction!(duff_moisture_code, m)?)?;
    m.add_function(wrap_pyfunction!(drought_code, m)?)?;
    m.add_function(wrap_pyfunction!(kbdi, m)?)?;
    m.add_function(wrap_pyfunction!(initial_spread_index, m)?)?;
    m.add_function(wrap_pyfunction!(buildup_index, m)?)?;
    m.add_function(wrap_pyfunction!(fwi, m)?)?;
    m.add_function(wrap_pyfunction!(daily_severity_rating, m)?)?;
    m.add_function(wrap_pyfunction!(overwinter_dc, m)?)?;
    m.add_function(wrap_pyfunction!(effective_precipitation, m)?)?;
    m.add_function(wrap_pyfunction!(edi, m)?)?;
    m.add_function(wrap_pyfunction!(flood_index, m)?)?;
    m.add_function(wrap_pyfunction!(antecedent_precipitation_index, m)?)?;
    m.add_function(wrap_pyfunction!(identify_runs, m)?)?;
    pet::register(m)?;
    palmer::register(m)?;
    Ok(())
}
