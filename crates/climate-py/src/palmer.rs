//! Array conversion for the Palmer-family kernels; the algorithms live in `climate-indices`.
//!
//! Every array argument must be a float64 ndarray in the layout the matching
//! kernel documents: monthly arrays `(n_years, 12, n_cells)`, monthly
//! coefficients `(12, n_cells)`. `drought/palmer.py` reshapes to and from these.

use numpy::ndarray::{CowArray, Ix2, Ix3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::prelude::*;

use climate_indices::palmer_pdi::PdiDurationFactors;
use climate_indices::palmer_selfcal::DurationFactors;
use climate_indices::palmer_zindex::CafecInputs;

use crate::{checked_copy, checked_view, climate_error};

type Monthly<'py> = Bound<'py, PyArray3<f64>>;
type Sums<'py> = Bound<'py, PyArray2<f64>>;
type Series<'py> = Bound<'py, PyArray1<f64>>;
type SelfcalArrays<'py> = (
    Series<'py>,
    Series<'py>,
    Series<'py>,
    Series<'py>,
    Series<'py>,
);
type WaterBalanceArrays<'py> = (
    (
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
        Monthly<'py>,
    ),
    (
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
        Sums<'py>,
    ),
);
type IndexArrays<'py, A> = (A, A, A);

/// The Palmer water balance: the nine monthly arrays
/// `(spdat, pldat, prdat, rdat, tldat, etdat, rodat, sssdat, ssudat)` and the
/// nine calibration-period sums
/// `(psum, spsum, petsum, plsum, prsum, rsum, tlsum, etsum, rosum)`.
#[pyfunction]
fn palmer_water_balance<'py>(
    py: Python<'py>,
    precips: PyReadonlyArray3<'py, f64>,
    pet: PyReadonlyArray3<'py, f64>,
    awc: PyReadonlyArray1<'py, f64>,
    calibration_year_initial_idx: usize,
    calibration_year_final_idx: usize,
) -> PyResult<WaterBalanceArrays<'py>> {
    let (precips, pet, awc) = (
        checked_copy(&precips)?,
        checked_copy(&pet)?,
        checked_copy(&awc)?,
    );
    let out = py
        .detach(|| {
            climate_indices::palmer::water_balance(
                precips.view(),
                pet.view(),
                awc.view(),
                calibration_year_initial_idx,
                calibration_year_final_idx,
            )
        })
        .map_err(climate_error)?;
    Ok((
        (
            out.spdat.into_pyarray(py),
            out.pldat.into_pyarray(py),
            out.prdat.into_pyarray(py),
            out.rdat.into_pyarray(py),
            out.tldat.into_pyarray(py),
            out.etdat.into_pyarray(py),
            out.rodat.into_pyarray(py),
            out.sssdat.into_pyarray(py),
            out.ssudat.into_pyarray(py),
        ),
        (
            out.psum.into_pyarray(py),
            out.spsum.into_pyarray(py),
            out.petsum.into_pyarray(py),
            out.plsum.into_pyarray(py),
            out.prsum.into_pyarray(py),
            out.rsum.into_pyarray(py),
            out.tlsum.into_pyarray(py),
            out.etsum.into_pyarray(py),
            out.rosum.into_pyarray(py),
        ),
    ))
}

/// Borrow the CAFEC arrays with the GIL held, as the PNP percentage binding does.
struct CafecArrays<'a> {
    monthly: [CowArray<'a, f64, Ix3>; 5],
    coefficients: [CowArray<'a, f64, Ix2>; 4],
}

impl<'a> CafecArrays<'a> {
    fn view(
        monthly: [&'a PyReadonlyArray3<'_, f64>; 5],
        coefficients: [&'a PyReadonlyArray2<'_, f64>; 4],
    ) -> PyResult<Self> {
        Ok(Self {
            monthly: [
                checked_view(monthly[0])?,
                checked_view(monthly[1])?,
                checked_view(monthly[2])?,
                checked_view(monthly[3])?,
                checked_view(monthly[4])?,
            ],
            coefficients: [
                checked_view(coefficients[0])?,
                checked_view(coefficients[1])?,
                checked_view(coefficients[2])?,
                checked_view(coefficients[3])?,
            ],
        })
    }

    fn inputs(&self) -> CafecInputs<'_> {
        let [precips, pet, prdat, spdat, pldat] = &self.monthly;
        let [alpha, beta, gamma, delta] = &self.coefficients;
        CafecInputs {
            precips: precips.view(),
            pet: pet.view(),
            prdat: prdat.view(),
            spdat: spdat.view(),
            pldat: pldat.view(),
            alpha: alpha.view(),
            beta: beta.view(),
            gamma: gamma.view(),
            delta: delta.view(),
        }
    }
}

/// Monthly mean absolute departure (`dbar`) and raw K-prime factors.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn palmer_k_prime<'py>(
    py: Python<'py>,
    precips: PyReadonlyArray3<'py, f64>,
    pet: PyReadonlyArray3<'py, f64>,
    prdat: PyReadonlyArray3<'py, f64>,
    spdat: PyReadonlyArray3<'py, f64>,
    pldat: PyReadonlyArray3<'py, f64>,
    alpha: PyReadonlyArray2<'py, f64>,
    beta: PyReadonlyArray2<'py, f64>,
    gamma: PyReadonlyArray2<'py, f64>,
    delta: PyReadonlyArray2<'py, f64>,
    trat: PyReadonlyArray2<'py, f64>,
    calibration_year_initial_idx: usize,
    calibration_year_final_idx: usize,
) -> PyResult<(Sums<'py>, Sums<'py>)> {
    let arrays = CafecArrays::view(
        [&precips, &pet, &prdat, &spdat, &pldat],
        [&alpha, &beta, &gamma, &delta],
    )?;
    let trat = checked_view(&trat)?;
    let (dbar, k_prime) = climate_indices::palmer_zindex::k_prime_and_dbar(
        &arrays.inputs(),
        trat.view(),
        calibration_year_initial_idx,
        calibration_year_final_idx,
    )
    .map_err(climate_error)?;
    Ok((dbar.into_pyarray(py), k_prime.into_pyarray(py)))
}

/// The K-weighted Z-index for every month of the record.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn palmer_raw_zindex<'py>(
    py: Python<'py>,
    precips: PyReadonlyArray3<'py, f64>,
    pet: PyReadonlyArray3<'py, f64>,
    prdat: PyReadonlyArray3<'py, f64>,
    spdat: PyReadonlyArray3<'py, f64>,
    pldat: PyReadonlyArray3<'py, f64>,
    alpha: PyReadonlyArray2<'py, f64>,
    beta: PyReadonlyArray2<'py, f64>,
    gamma: PyReadonlyArray2<'py, f64>,
    delta: PyReadonlyArray2<'py, f64>,
    ak: PyReadonlyArray2<'py, f64>,
) -> PyResult<Monthly<'py>> {
    let arrays = CafecArrays::view(
        [&precips, &pet, &prdat, &spdat, &pldat],
        [&alpha, &beta, &gamma, &delta],
    )?;
    let ak = checked_view(&ak)?;
    climate_indices::palmer_zindex::raw_zindex(&arrays.inputs(), ak.view())
        .map(|z| z.into_pyarray(py))
        .map_err(climate_error)
}

/// The `pdi.f` recursion over a `(n_months, n_cells)` Z-index block.
#[pyfunction]
fn palmer_pdi<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    wetm: f64,
    wetb: f64,
    drym: f64,
    dryb: f64,
) -> PyResult<IndexArrays<'py, Sums<'py>>> {
    let z = checked_copy(&z)?;
    let factors = PdiDurationFactors {
        wetm,
        wetb,
        drym,
        dryb,
    };
    let result = py.detach(|| climate_indices::palmer_pdi::calculate(z.view(), factors));
    Ok((
        result.pdsi.into_pyarray(py),
        result.phdi.into_pyarray(py),
        result.pmdi.into_pyarray(py),
    ))
}

/// The self-calibrating recursion over one moisture anomaly series: `(x, x1, x2, x3, probability)`.
#[pyfunction]
fn palmer_selfcal<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, f64>,
    p_dry: f64,
    q_dry: f64,
    p_wet: f64,
    q_wet: f64,
) -> PyResult<SelfcalArrays<'py>> {
    let z = checked_copy(&z)?;
    let factors = DurationFactors {
        p_dry,
        q_dry,
        p_wet,
        q_wet,
    };
    let series =
        py.detach(|| climate_indices::palmer_selfcal::index_from_anomalies(z.view(), &factors));
    Ok((
        series.x.into_pyarray(py),
        series.x1.into_pyarray(py),
        series.x2.into_pyarray(py),
        series.x3.into_pyarray(py),
        series.probability.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(palmer_water_balance, m)?)?;
    m.add_function(wrap_pyfunction!(palmer_k_prime, m)?)?;
    m.add_function(wrap_pyfunction!(palmer_raw_zindex, m)?)?;
    m.add_function(wrap_pyfunction!(palmer_pdi, m)?)?;
    m.add_function(wrap_pyfunction!(palmer_selfcal, m)?)?;
    Ok(())
}
