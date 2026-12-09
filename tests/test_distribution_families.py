"""Tests for the private distribution family table (#1832)."""

import numpy as np
import pytest

from climate_indices import _distributions, compute
from climate_indices.vocabulary import Distribution


@pytest.mark.parametrize("member", [Distribution.normal, Distribution.t_location_scale])
def test_a_family_without_a_table_entry_cannot_build_a_fit(member: Distribution) -> None:
    """A SPAI-only member used to fall through to the log-logistic transform instead of failing."""
    parameters = {"loc": np.zeros(12), "scale": np.ones(12), "shape": np.zeros(12)}

    with pytest.raises(ValueError, match="Unsupported distribution"):
        compute.FittedDistribution(member, parameters, compute.Periodicity.monthly)


def test_parameter_keys_keep_their_canonical_order() -> None:
    """``suitability``'s xarray output order and the Pearson unpacking follow this order, so it is pinned."""
    assert compute._PARAMETER_KEYS == {
        "gamma": ("alpha", "beta", "prob_zero"),
        "pearson": ("prob_zero", "loc", "scale", "skew"),
        "loglogistic": ("loc", "scale", "shape"),
        "gev": ("loc", "scale", "shape"),
        "beta": ("alpha", "beta", "prob_zero", "prob_one"),
    }


@pytest.mark.parametrize("malformed", ["gamma", object(), [], Distribution.normal])
def test_the_table_rejects_a_malformed_or_unlisted_distribution(malformed: object) -> None:
    """A string, an unhashable value and a member with no entry all get the documented ValueError."""
    with pytest.raises(ValueError, match="Unsupported distribution"):
        _distributions.family(malformed)
