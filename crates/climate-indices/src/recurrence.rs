//! The daily-recurrence engine behind the fire and flood kernels.
//!
//! A port of the shared day loop in `climate_indices._recurrence`
//! (`run_daily_recurrences` and `_apply_gap_policy`), which is the reference for
//! every semantic here: the ADR-0007 missing-day policy, the ADR-0010 seasonal
//! carry mask, the spin-up offset, and the recorded-history NaNs. State comes in
//! and goes out per cell, so a kernel owns the whole time axis and Python keeps
//! the orchestration around it (validation, calendars, warnings, logging).
//!
//! The Python implementation stays the parity oracle; see `docs/architecture.md`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::ClimateError;

/// How a started recurrence treats a missing observation (ADR-0007).
///
/// Rust callers construct [`RecurrenceInputs`] with this typed policy directly.
/// [`recurrence_inputs`] also accepts policy names for language bindings.
///
/// ```
/// use climate_indices::recurrence::MissingDayPolicy;
///
/// let policy = MissingDayPolicy::Bridge { max_gap_days: 2 };
/// let gap_limit = match policy {
///     MissingDayPolicy::Propagate => 0,
///     MissingDayPolicy::Bridge { max_gap_days } => max_gap_days,
///     _ => panic!("unsupported missing-day policy"),
/// };
/// assert_eq!(gap_limit, 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MissingDayPolicy {
    /// One missing observation poisons the cell for the rest of the run.
    Propagate,
    /// Up to `max_gap_days` consecutive missing days are bridged.
    Bridge {
        /// Maximum consecutive missing days before the cell is poisoned.
        max_gap_days: i64,
    },
}

/// The prepared, time-first inputs one recurrence reads.
#[derive(Debug)]
pub struct RecurrenceInputs<'a> {
    /// `(days, cells)`: whether each day holds an observation for this code.
    pub weather_valid: ArrayView2<'a, bool>,
    /// Per cell: whether the static input (climatology, latitude) is usable.
    /// An unusable cell never starts and is not an elapsed missing day.
    pub static_valid: ArrayView1<'a, bool>,
    /// `(days, cells)`: the days inside the fire season, or `None` when the
    /// recurrence has no seasonal shutdown (ADR-0010).
    pub in_season: Option<ArrayView2<'a, bool>>,
    /// Per cell: the gap count the run starts from, `-1` when never started.
    pub trailing_gap_days: ArrayView1<'a, i64>,
    /// Leading days to compute but omit from the recorded history.
    pub spin_up: usize,
    /// The missing-observation rule for each started cell.
    pub policy: MissingDayPolicy,
}

/// Build the recurrence inputs a kernel reads from its prepared arrays.
///
/// A convenience for the bindings, which receive the pieces separately. Every
/// recurrence kernel, fire and flood alike, builds its inputs here, so the
/// ADR-0007 policy names are parsed in one place.
///
/// # Numerical contract
///
/// This forwards borrowed masks, gap counts, and the spin-up count unchanged.
/// It maps `"propagate"` and `"bridge"` to [`MissingDayPolicy`], forwarding
/// `max_gap_days` only for `"bridge"`; other names return
/// `ClimateError::UnknownNanPolicy`. It validates neither shapes nor gap-count
/// ranges and performs no weather arithmetic or calendar conversion.
/// This state-plumbing helper has no independent numerical error guarantee.
pub fn recurrence_inputs<'a>(
    weather_valid: ArrayView2<'a, bool>,
    static_valid: ArrayView1<'a, bool>,
    in_season: Option<ArrayView2<'a, bool>>,
    trailing_gap_days: ArrayView1<'a, i64>,
    spin_up: usize,
    nan_policy: &str,
    max_gap_days: i64,
) -> Result<RecurrenceInputs<'a>, ClimateError> {
    let policy = match nan_policy {
        "propagate" => MissingDayPolicy::Propagate,
        "bridge" => MissingDayPolicy::Bridge { max_gap_days },
        _ => {
            return Err(ClimateError::UnknownNanPolicy {
                value: nan_policy.to_owned(),
            });
        }
    };
    Ok(RecurrenceInputs {
        weather_valid,
        static_valid,
        in_season,
        trailing_gap_days,
        spin_up,
        policy,
    })
}

/// One recurrence's recorded history and final per-cell bookkeeping.
#[derive(Debug)]
pub struct RecurrenceRun<S> {
    /// `(days.saturating_sub(spin_up), cells)`, or `None` when the caller records no history.
    /// The history has zero rows when `spin_up >= days`.
    pub values: Option<Array2<f64>>,
    /// Final per-cell state.
    pub state: Vec<S>,
    /// Final per-cell gap counts, or `None` when no cell started and no cell was poisoned.
    pub trailing_gap_days: Option<Array1<i64>>,
}

/// One cell's recurrence state and its ADR-0007 bookkeeping.
#[derive(Debug, Clone, Copy)]
struct Cell<S> {
    state: S,
    gap_days: i64,
    started: bool,
    poisoned: bool,
}

/// What one cell sees on one day.
#[derive(Debug, Clone, Copy)]
struct Day {
    static_valid: bool,
    in_season: bool,
    weather_valid: bool,
}

/// Apply the missing-day rules; return whether the cell can advance.
#[inline(always)]
fn prepare<S>(
    policy: MissingDayPolicy,
    cell: &mut Cell<S>,
    today: Day,
    poison: &impl Fn(&mut S),
) -> bool {
    let Day {
        static_valid,
        in_season,
        weather_valid,
    } = today;
    if static_valid && in_season && weather_valid {
        // a valid day is the return point's last day, so any run of gaps closes
        // here, whether or not a missing day poisoned the cell
        cell.gap_days = 0;
        if cell.poisoned {
            return false;
        }
        cell.started = true;
        return true;
    }
    // a cell whose static input is unusable has no recurrence to gap-manage: it
    // never starts, so it is not an elapsed missing day
    if !static_valid || !in_season {
        // an off-season day neither advances the recurrence nor counts as a gap
        return false;
    }
    if cell.started || cell.poisoned {
        let elapsed = cell.gap_days.max(0);
        cell.gap_days = elapsed.saturating_add(1);
        let poisons = match policy {
            MissingDayPolicy::Propagate => true,
            // the elapsed count, not the saturated one, so even the largest allowance runs out
            MissingDayPolicy::Bridge { max_gap_days } => elapsed >= max_gap_days,
        };
        if poisons {
            poison(&mut cell.state);
            cell.poisoned = true;
        }
    }
    false
}

/// Run one daily recurrence over the whole time axis.
///
/// * `initial_state` - one state per cell; a state whose value is NaN is a
///   poisoned cell, exactly like `_initialize_component`.
/// * `record` - whether to allocate and return the daily history.
/// * `value_of` - the code value of a state, the number the history records and
///   the finiteness check reads.
/// * `poison` - turn a state into the poisoned one (value NaN); the Python
///   driver assigns `np.nan` to the code value and leaves the rest of the state.
/// * `step` - advance one active cell by one day. The driver calls it from more
///   than one loop, so mark a costly step `#[inline(always)]`: an outlined step
///   costs the fire codes up to a fifth of their run time.
///
/// Each day calls all missing-day `poison` callbacks before any `step` callback.
/// All step finiteness checks precede the history's `value_of` calls.
/// A step that returns a non-finite value from finite inputs is an error, as in
/// `_advance_component`; the run then returns no state or history at all.
///
/// # Numerical contract
///
/// This forwards copied per-cell state and zero-based `(day, cell)` indices
/// to `step`, and records `value_of` without numerical conversion. Units and
/// the algorithm belong to the callbacks; this driver has no independent
/// numerical error guarantee. Supplied masks and [`MissingDayPolicy`] control
/// advancement, poisoning, and seasonal carry; NaN initial values stay poisoned.
/// It does not infer dates or weather validity. Shape mismatches return
/// `ClimateError::ShapeMismatch`. Non-finite active `value_of` results return
/// `ClimateError::NonFinite` without partial results; other state fields and
/// gap-count ranges are not validated. Spin-up computes but omits leading days
/// from optional `(days.saturating_sub(spin_up), cells)` history. Skipped
/// missing days record NaN; empty input preserves state.
pub fn run<S: Copy>(
    index_type: &'static str,
    initial_state: &[S],
    inputs: &RecurrenceInputs<'_>,
    record: bool,
    value_of: impl Fn(&S) -> f64,
    poison: impl Fn(&mut S),
    mut step: impl FnMut(S, usize, usize) -> S,
) -> Result<RecurrenceRun<S>, ClimateError> {
    let (days, cells) = inputs.weather_valid.dim();
    let expect = |argument: &'static str, length: usize| {
        if length == cells {
            Ok(())
        } else {
            Err(ClimateError::ShapeMismatch {
                argument,
                expected: cells,
                actual: length,
            })
        }
    };
    expect("initial_state", initial_state.len())?;
    expect("static_valid", inputs.static_valid.len())?;
    expect("trailing_gap_days", inputs.trailing_gap_days.len())?;
    if let Some(in_season) = inputs
        .in_season
        .as_ref()
        .filter(|in_season| in_season.dim() != (days, cells))
    {
        return Err(ClimateError::ShapeMismatch {
            argument: "in_season",
            expected: days * cells,
            actual: in_season.len(),
        });
    }

    let mut run: Vec<Cell<S>> = initial_state
        .iter()
        .zip(&inputs.trailing_gap_days)
        .map(|(&state, &gap_days)| Cell {
            state,
            gap_days,
            started: gap_days >= 0,
            poisoned: value_of(&state).is_nan(),
        })
        .collect();
    let static_valid: Vec<bool> = inputs.static_valid.to_vec();
    let recorded_days = days.saturating_sub(inputs.spin_up);
    let mut values = record.then(|| Array2::<f64>::from_elem((recorded_days, cells), f64::NAN));
    let mut history = values
        .as_mut()
        .map(|values| values.as_slice_mut().expect("standard layout"));

    // both loops apply the same per-day rules; the history starts all NaN, so
    // only a day that records the state writes to it
    if let [slot] = run.as_mut_slice() {
        // a single series is one dependency chain, so its state stays in
        // registers; wider runs sweep each day across the cells instead, whose
        // independent chains overlap, reading the time-first inputs by row
        let mut cell = *slot;
        for day in 0..days {
            let today = Day {
                static_valid: static_valid[0],
                in_season: inputs.in_season.as_ref().is_none_or(|mask| mask[[day, 0]]),
                weather_valid: inputs.weather_valid[[day, 0]],
            };
            let active = prepare(inputs.policy, &mut cell, today, &poison);
            if active {
                let updated = step(cell.state, day, 0);
                if !value_of(&updated).is_finite() {
                    return Err(ClimateError::NonFinite { index_type });
                }
                cell.state = updated;
            }
            let carried = today.static_valid && !today.in_season && cell.started;
            if let (Some(record_day), Some(history)) = (
                day.checked_sub(inputs.spin_up)
                    .filter(|_| active || carried),
                history.as_deref_mut(),
            ) {
                history[record_day] = value_of(&cell.state);
            }
        }
        *slot = cell;
    } else {
        let mut active = vec![false; cells];
        for day in 0..days {
            // Row views also accept strided masks without allocating a copy.
            let weather_row = inputs.weather_valid.row(day);
            let season_row = inputs.in_season.as_ref().map(|mask| mask.row(day));
            for (index, cell) in run.iter_mut().enumerate() {
                let today = Day {
                    static_valid: static_valid[index],
                    in_season: season_row.is_none_or(|season| season[index]),
                    weather_valid: weather_row[index],
                };
                active[index] = prepare(inputs.policy, cell, today, &poison);
            }
            // Callbacks can share state, so preserve their per-day phases.
            for (index, cell) in run.iter_mut().enumerate() {
                if active[index] {
                    let updated = step(cell.state, day, index);
                    if !value_of(&updated).is_finite() {
                        return Err(ClimateError::NonFinite { index_type });
                    }
                    cell.state = updated;
                }
            }
            if let (Some(record_day), Some(history)) =
                (day.checked_sub(inputs.spin_up), history.as_deref_mut())
            {
                let row = record_day * cells;
                let history_row = &mut history[row..row + cells];
                for (index, cell) in run.iter().enumerate() {
                    let carried = season_row.is_some_and(|season| !season[index])
                        && static_valid[index]
                        && cell.started;
                    if active[index] || carried {
                        history_row[index] = value_of(&cell.state);
                    }
                }
            }
        }
    }

    let trailing_gap_days = run
        .iter()
        .any(|cell| cell.started || cell.poisoned)
        .then(|| run.iter().map(|cell| cell.gap_days).collect());
    Ok(RecurrenceRun {
        values,
        state: run.iter().map(|cell| cell.state).collect(),
        trailing_gap_days,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Axis, Slice, array};

    /// The three cells' static validity, which outlives every test input.
    const STATIC_VALID: [bool; 3] = [true, true, true];

    /// A three-cell recurrence whose middle cell starts poisoned (a NaN state).
    fn inputs<'a>(weather: &'a Array2<bool>, gaps: &'a Array1<i64>) -> RecurrenceInputs<'a> {
        RecurrenceInputs {
            weather_valid: weather.view(),
            static_valid: ArrayView1::from(&STATIC_VALID),
            in_season: None,
            trailing_gap_days: gaps.view(),
            spin_up: 0,
            policy: MissingDayPolicy::Propagate,
        }
    }

    fn increment(state: f64, _day: usize, _cell: usize) -> f64 {
        state + 1.0
    }

    fn run_increment(
        weather: &Array2<bool>,
        gaps: &Array1<i64>,
        record: bool,
    ) -> Result<RecurrenceRun<f64>, ClimateError> {
        run(
            "test",
            &[0.0, f64::NAN, 0.0],
            &inputs(weather, gaps),
            record,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
    }

    /// One column's entries, with a NaN recorded as None so it can be compared.
    fn column(values: &Array2<f64>, column: usize) -> Vec<Option<f64>> {
        values
            .column(column)
            .iter()
            .map(|value| (!value.is_nan()).then_some(*value))
            .collect()
    }

    /// The values a cell reaches on the days it is active, in order.
    fn advancing(values: &Array2<f64>, cell: usize) -> Vec<f64> {
        column(values, cell).into_iter().flatten().collect()
    }

    #[test]
    fn a_valid_day_advances_starts_and_records_every_cell() {
        let weather = Array2::from_elem((5, 3), true);
        let run = run_increment(&weather, &array![-1, -1, -1], true).unwrap();
        let values = run.values.unwrap();
        assert_eq!(advancing(&values, 0), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(advancing(&values, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        // the middle cell starts from the NaN state it was handed, so it is
        // poisoned and never advances
        assert!(values.column(1).iter().all(|value| value.is_nan()));
        assert_eq!(run.state[0], 5.0);
        assert!(run.state[1].is_nan());
        assert_eq!(run.state[2], 5.0);
        assert_eq!(run.trailing_gap_days.unwrap(), array![0, 0, 0]);
    }

    #[test]
    fn a_missing_day_poisons_a_started_cell_and_records_nan() {
        let mut weather = Array2::from_elem((4, 3), true);
        weather[[2, 0]] = false;
        let run = run_increment(&weather, &array![-1, -1, -1], true).unwrap();
        // cell 0 advances on days 0 and 1, its missing day 2 poisons it, and the
        // last valid day records the carried NaN rather than resuming
        let values = run.values.unwrap();
        assert_eq!(column(&values, 0), vec![Some(1.0), Some(2.0), None, None]);
        assert!(run.state[0].is_nan());
        // a valid day still closes the gap count, as in the Python driver
        assert_eq!(run.trailing_gap_days.unwrap(), array![0, 0, 0]);
    }

    #[test]
    fn a_missing_day_before_any_observation_is_not_an_elapsed_gap() {
        let mut weather = Array2::from_elem((3, 3), true);
        weather[[0, 0]] = false;
        let run = run_increment(&weather, &array![-1, -1, -1], true).unwrap();
        // day 0 never started cell 0, so it stays unstarted and records nothing,
        // and the two valid days then run it from zero
        let values = run.values.unwrap();
        assert_eq!(column(&values, 0), vec![None, Some(1.0), Some(2.0)]);
        assert_eq!(run.trailing_gap_days.unwrap()[0], 0);
    }

    #[test]
    fn the_gap_count_saturates_instead_of_wrapping() {
        let weather = Array2::from_elem((2, 3), false);
        let run = run_increment(&weather, &array![i64::MAX, -1, -1], false).unwrap();
        assert_eq!(run.trailing_gap_days.unwrap()[0], i64::MAX);
    }

    #[test]
    fn the_largest_allowance_still_poisons_past_a_saturated_count() {
        let weather = Array2::from_elem((1, 3), false);
        let bridged = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                policy: MissingDayPolicy::Bridge {
                    max_gap_days: i64::MAX,
                },
                ..inputs(&weather, &array![i64::MAX, i64::MAX - 1, -1])
            },
            false,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap();
        // cell 0's count cannot grow past the allowance, so only its elapsed
        // count can show that it is exceeded; cell 1 lands exactly on it
        assert!(bridged.state[0].is_nan());
        assert_eq!(bridged.state[1], 0.0);
        assert_eq!(
            bridged.trailing_gap_days.unwrap(),
            array![i64::MAX, i64::MAX, -1]
        );
    }

    #[test]
    fn bridging_tolerates_the_allowance_and_poisons_past_it() {
        let mut weather = Array2::from_elem((5, 3), true);
        weather[[1, 0]] = false;
        weather[[1, 1]] = false;
        weather[[2, 1]] = false;
        weather[[3, 1]] = false;
        let bridged = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                policy: MissingDayPolicy::Bridge { max_gap_days: 2 },
                ..inputs(&weather, &array![-1, -1, -1])
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap();
        // cell 0's single missing day is inside the allowance: it records a NaN
        // day and resumes; cell 1's three exceed it and poison the cell
        let values = bridged.values.unwrap();
        assert_eq!(
            column(&values, 0),
            vec![Some(1.0), None, Some(2.0), Some(3.0), Some(4.0)]
        );
        assert!(values.column(1).iter().skip(1).all(|value| value.is_nan()));
        assert!(bridged.state[1].is_nan());
        // the last valid day closes cell 1's gap count, as in the Python driver
        assert_eq!(bridged.trailing_gap_days.unwrap(), array![0, 0, 0]);
    }

    #[test]
    fn an_unusable_static_input_never_starts_the_cell() {
        let weather = Array2::from_elem((3, 3), true);
        let gaps = array![-1, -1, -1];
        let static_valid = array![true, false, true];
        let run = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                static_valid: static_valid.view(),
                ..inputs(&weather, &gaps)
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap();
        let values = run.values.unwrap();
        assert!(values.column(1).iter().all(|value| value.is_nan()));
        assert_eq!(run.state[1], 0.0);
    }

    #[test]
    fn an_off_season_day_carries_the_state_without_gap_managing_it() {
        let weather = Array2::from_elem((4, 3), true);
        // the even days are in season, the odd ones are not
        let in_season = Array2::from_shape_vec(
            (4, 3),
            [
                true, true, true, false, false, false, true, true, true, false, false, false,
            ]
            .to_vec(),
        )
        .unwrap();
        let run = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                in_season: Some(in_season.view()),
                ..inputs(&weather, &array![-1, -1, -1])
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap();
        // an off-season day emits the carried value instead of a gap NaN, and
        // never counts as a missing day
        let values = run.values.unwrap();
        assert_eq!(
            column(&values, 0),
            vec![Some(1.0), Some(1.0), Some(2.0), Some(2.0)]
        );
        assert_eq!(run.trailing_gap_days.unwrap(), array![0, 0, 0]);
    }

    #[test]
    fn spin_up_days_are_computed_but_not_recorded() {
        let weather = Array2::from_elem((4, 3), true);
        let run = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                spin_up: 2,
                ..inputs(&weather, &array![-1, -1, -1])
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap();
        // the two spin-up days advanced the state without being recorded
        let values = run.values.unwrap();
        assert_eq!(column(&values, 0), vec![Some(3.0), Some(4.0)]);
        assert_eq!(run.state[0], 4.0);
    }

    #[test]
    fn recording_can_be_skipped_while_the_state_still_advances() {
        let weather = Array2::from_elem((3, 3), true);
        let run = run_increment(&weather, &array![-1, -1, -1], false).unwrap();
        assert!(run.values.is_none());
        assert_eq!(run.state[0], 3.0);
        assert!(run.state[1].is_nan());
        assert_eq!(run.state[2], 3.0);
    }

    #[test]
    fn a_nan_state_the_caller_resumed_stays_poisoned() {
        // a NaN value with a started gap count is the state of a cell whose gap
        // the caller did not close, and it never advances
        let weather = Array2::from_elem((2, 3), true);
        let run = run_increment(&weather, &array![-1, 5, -1], true).unwrap();
        let values = run.values.unwrap();
        assert!(values.column(1).iter().all(|value| value.is_nan()));
        assert!(run.state[1].is_nan());
    }

    #[test]
    fn a_non_finite_step_result_is_an_error() {
        let weather = Array2::from_elem((2, 3), true);
        let error = run(
            "kbdi",
            &[0.0, 0.0, 0.0],
            &inputs(&weather, &array![-1, -1, -1]),
            true,
            |state| *state,
            |state| *state = f64::NAN,
            |_state, _day, _cell| f64::INFINITY,
        )
        .unwrap_err();
        assert_eq!(error, ClimateError::NonFinite { index_type: "kbdi" });
    }

    #[test]
    fn a_non_finite_step_result_is_an_error_in_a_single_cell_run() {
        let weather = Array2::from_elem((2, 1), true);
        let error = run(
            "kbdi",
            &[0.0],
            &RecurrenceInputs {
                static_valid: array![true].view(),
                ..inputs(&weather, &array![-1])
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            |_state, _day, _cell| f64::NAN,
        )
        .unwrap_err();
        assert_eq!(error, ClimateError::NonFinite { index_type: "kbdi" });
    }

    #[test]
    fn callbacks_keep_missing_step_and_history_phase_order() {
        for policy in [
            MissingDayPolicy::Propagate,
            MissingDayPolicy::Bridge { max_gap_days: 0 },
        ] {
            for record in [false, true] {
                let events = std::cell::RefCell::new(Vec::new());
                let weather = array![[true, false, true]];
                let result = run(
                    "test",
                    &[(0, 0.0), (1, 1.0), (2, 2.0)],
                    &RecurrenceInputs {
                        policy,
                        ..inputs(&weather, &array![0, 0, 0])
                    },
                    record,
                    |&(cell, value)| {
                        events.borrow_mut().push(("value", cell));
                        value
                    },
                    |(cell, value)| {
                        events.borrow_mut().push(("poison", *cell));
                        *value = f64::NAN;
                    },
                    |(cell, value), day, index| {
                        assert_eq!((day, index), (0, cell));
                        events.borrow_mut().push(("step", cell));
                        let poisoned = events
                            .borrow()
                            .iter()
                            .filter(|&&(event, _)| event == "poison")
                            .count();
                        (cell, value + poisoned as f64)
                    },
                )
                .unwrap();
                assert_eq!(result.state[0].1, 1.0);
                assert!(result.state[1].1.is_nan());
                assert_eq!(result.state[2].1, 3.0);
                let mut expected = vec![
                    ("value", 0),
                    ("value", 1),
                    ("value", 2),
                    ("poison", 1),
                    ("step", 0),
                    ("value", 0),
                    ("step", 2),
                    ("value", 2),
                ];
                if record {
                    expected.extend([("value", 0), ("value", 2)]);
                    let values = result.values.unwrap();
                    assert_eq!(column(&values, 0), vec![Some(1.0)]);
                    assert_eq!(column(&values, 2), vec![Some(3.0)]);
                } else {
                    assert!(result.values.is_none());
                }
                assert_eq!(*events.borrow(), expected);
            }
        }
    }

    #[test]
    fn strided_masks_match_contiguous_masks() {
        let weather = Array2::from_shape_fn((12, 6), |(day, cell)| (day + cell) % 4 != 0);
        let season = Array2::from_shape_fn((12, 6), |(day, cell)| (day + cell) % 5 != 0);
        for columns in [Slice::new(0, None, 2), Slice::from(2..3)] {
            let mut weather_view = weather.slice_axis(Axis(1), columns);
            let mut season_view = season.slice_axis(Axis(1), columns);
            weather_view.invert_axis(Axis(0));
            season_view.invert_axis(Axis(0));
            assert!(!weather_view.is_standard_layout());
            assert!(!season_view.is_standard_layout());
            let contiguous_weather = weather_view.to_owned();
            let contiguous_season = season_view.to_owned();
            let cells = weather_view.ncols();
            let initial = vec![0.0; cells];
            let static_valid = Array1::from_elem(cells, true);
            let gaps = Array1::from_elem(cells, 0);
            for record in [false, true] {
                let run_masks = |weather_valid, in_season| {
                    run(
                        "test",
                        &initial,
                        &RecurrenceInputs {
                            weather_valid,
                            static_valid: static_valid.view(),
                            in_season: Some(in_season),
                            trailing_gap_days: gaps.view(),
                            spin_up: 2,
                            policy: MissingDayPolicy::Bridge { max_gap_days: 1 },
                        },
                        record,
                        |state| *state,
                        |state| *state = f64::NAN,
                        |state, day, cell| state + (day * cells + cell + 1) as f64,
                    )
                    .unwrap()
                };
                let strided = run_masks(weather_view, season_view);
                let contiguous = run_masks(contiguous_weather.view(), contiguous_season.view());
                assert_eq!(strided.trailing_gap_days, contiguous.trailing_gap_days);
                for cell in 0..cells {
                    assert_eq!(
                        strided.state[cell].to_bits(),
                        contiguous.state[cell].to_bits()
                    );
                    if record {
                        assert_eq!(
                            column(strided.values.as_ref().unwrap(), cell),
                            column(contiguous.values.as_ref().unwrap(), cell)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_single_cell_run_matches_its_column_of_a_wider_run() {
        // a single cell runs in its own loop, so every rule must match the one
        // the wider run applies: missing days inside and past a one-day bridge,
        // an off-season stretch, spin-up, an unusable cell, a poisoned start, and
        // resumed gap counts
        let (days, cells) = (12, 6);
        let weather = Array2::from_shape_fn((days, cells), |(day, cell)| {
            (day + cell) % 4 != 0 && !(cell == 4 && (5..8).contains(&day))
        });
        let in_season = Array2::from_shape_fn((days, cells), |(day, cell)| {
            cell % 2 == 1 || !(3..6).contains(&day)
        });
        let static_valid = array![true, true, true, false, true, true];
        let gaps = array![-1, -1, 2, -1, -1, 0];
        let initial = [0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0];
        let run_cells = |cells: std::ops::Range<usize>| {
            let columns = Slice::from(cells.clone());
            run(
                "test",
                &initial[cells.clone()],
                &RecurrenceInputs {
                    weather_valid: weather.slice_axis(Axis(1), columns),
                    static_valid: static_valid.slice_axis(Axis(0), columns),
                    in_season: Some(in_season.slice_axis(Axis(1), columns)),
                    trailing_gap_days: gaps.slice_axis(Axis(0), columns),
                    spin_up: 2,
                    policy: MissingDayPolicy::Bridge { max_gap_days: 1 },
                },
                true,
                |state| *state,
                |state| *state = f64::NAN,
                |state, day, cell| {
                    assert!(day < days);
                    assert!(cell < cells.len());
                    if cells.len() == 1 {
                        assert_eq!(cell, 0);
                    }
                    state + (day * 10 + cells.start + cell + 1) as f64
                },
            )
            .unwrap()
        };
        let wide = run_cells(0..cells);
        let wide_values = wide.values.unwrap();
        let wide_gaps = wide.trailing_gap_days.unwrap();
        for cell in 0..cells {
            let single = run_cells(cell..cell + 1);
            let single_values = single.values.unwrap();
            assert_eq!(column(&single_values, 0), column(&wide_values, cell));
            assert_eq!(
                single.state[0].to_bits(),
                wide.state[cell].to_bits(),
                "cell {cell}"
            );
            // a cell that never starts reports no gap counts of its own
            let single_gap = single.trailing_gap_days.map_or(gaps[cell], |gaps| gaps[0]);
            assert_eq!(single_gap, wide_gaps[cell], "cell {cell}");
        }
        // the scenario reaches every outcome: cell 0 advances to 32 by day 2 and
        // carries it through off-season days 3 to 5, a missing day records a gap
        // NaN, and cell 4's two in-season missing days exceed the allowance
        assert_eq!(column(&wide_values, 0)[..4], [Some(32.0); 4]);
        assert!(wide_values.iter().any(|value| value.is_nan()));
        assert!(wide.state[4].is_nan());
    }

    #[test]
    fn a_parameter_of_the_wrong_length_is_rejected() {
        let weather = Array2::from_elem((2, 3), true);
        let error = run(
            "test",
            &[0.0, 0.0],
            &inputs(&weather, &array![-1, -1, -1]),
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap_err();
        assert_eq!(
            error,
            ClimateError::ShapeMismatch {
                argument: "initial_state",
                expected: 3,
                actual: 2
            }
        );
    }

    #[test]
    fn a_seasonal_mask_of_the_wrong_shape_is_rejected() {
        let weather = Array2::from_elem((2, 3), true);
        let in_season = Array2::from_elem((3, 3), true);
        let error = run(
            "test",
            &[0.0, 0.0, 0.0],
            &RecurrenceInputs {
                in_season: Some(in_season.view()),
                ..inputs(&weather, &array![-1, -1, -1])
            },
            true,
            |state| *state,
            |state| *state = f64::NAN,
            increment,
        )
        .unwrap_err();
        assert_eq!(
            error,
            ClimateError::ShapeMismatch {
                argument: "in_season",
                expected: 6,
                actual: 9
            }
        );
    }

    #[test]
    fn the_two_missing_day_policy_names_are_parsed() {
        let weather = Array2::from_elem((1, 1), true);
        let build = |nan_policy: &str| {
            recurrence_inputs(
                weather.view(),
                array![true].view(),
                None,
                array![-1].view(),
                0,
                nan_policy,
                4,
            )
            .map(|inputs| inputs.policy)
        };
        assert_eq!(build("propagate"), Ok(MissingDayPolicy::Propagate));
        assert_eq!(
            build("bridge"),
            Ok(MissingDayPolicy::Bridge { max_gap_days: 4 })
        );
    }

    #[test]
    fn an_unknown_missing_day_policy_is_rejected() {
        let weather = Array2::from_elem((1, 1), true);
        let error = recurrence_inputs(
            weather.view(),
            array![true].view(),
            None,
            array![-1].view(),
            0,
            "skipped",
            0,
        )
        .unwrap_err();
        assert_eq!(
            error,
            ClimateError::UnknownNanPolicy {
                value: "skipped".to_owned()
            }
        );
    }
}
