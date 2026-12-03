import math
from contextlib import nullcontext

import pytest
import torch
from ml4gw.distributions import Sine, UniformChirpDistance
from torch.distributions import Uniform

from amplfi.train.prior import AmplfiPrior


CHIRP_MASS_MIN, CHIRP_MASS_MAX = 1, 3
CHIRP_DISTANCE_MIN, CHIRP_DISTANCE_MAX = 10, 500
REFERENCE_CHIRP_MASS = 1.4
LOG_UNIFORM_DENSITY = -math.log(CHIRP_MASS_MAX - CHIRP_MASS_MIN) - math.log(
    CHIRP_DISTANCE_MAX - CHIRP_DISTANCE_MIN
)


def joint_chirp_mass_prior():
    return UniformChirpDistance(
        Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX, validate_args=True),
        minimum=CHIRP_DISTANCE_MIN,
        maximum=CHIRP_DISTANCE_MAX,
        reference_chirp_mass=REFERENCE_CHIRP_MASS,
    )


def joint_log_prob(samples):
    relative_mass = samples["chirp_mass"] / REFERENCE_CHIRP_MASS
    return LOG_UNIFORM_DENSITY - (5 / 6) * torch.log(relative_mass)


def independent_log_prob(samples):
    return torch.full_like(samples["chirp_mass"], LOG_UNIFORM_DENSITY)


@pytest.fixture(
    params=[
        pytest.param(
            (
                {"chirp_mass": joint_chirp_mass_prior()},
                joint_log_prob,
                nullcontext(),
            ),
            id="joint",
        ),
        pytest.param(
            (
                {
                    "chirp_mass": Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX),
                    "distance": Uniform(
                        CHIRP_DISTANCE_MIN, CHIRP_DISTANCE_MAX
                    ),
                },
                independent_log_prob,
                nullcontext(),
            ),
            id="independent",
        ),
        pytest.param(
            (
                {
                    "chirp_mass": joint_chirp_mass_prior(),
                    "distance": Uniform(
                        CHIRP_DISTANCE_MIN, CHIRP_DISTANCE_MAX
                    ),
                },
                None,
                pytest.raises(
                    ValueError,
                    match="UniformChirpDistance already supplies 'distance'",
                ),
            ),
            id="joint_with_distance",
        ),
    ]
)
def mass_and_distance_prior(request):
    return request.param


def test_prior_sampling_and_log_prob(mass_and_distance_prior):
    """Joint and independent priors return both keys and the right density.

    A separate distance prior alongside UniformChirpDistance raises.
    """
    distributions, expected_log_prob, maybe_raises = mass_and_distance_prior
    n = 4
    with maybe_raises:
        prior = AmplfiPrior(distributions)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            samples = prior(n)

        assert samples.keys() == {"chirp_mass", "distance"}
        assert samples["chirp_mass"].shape == samples["distance"].shape == (n,)

        log_prob = prior.log_prob(samples)
        assert torch.isfinite(log_prob).all()
        torch.testing.assert_close(log_prob, expected_log_prob(samples))


@pytest.fixture(
    params=[
        pytest.param(
            (
                {
                    "chirp_mass": Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX),
                    "distance": Uniform(
                        CHIRP_DISTANCE_MIN, CHIRP_DISTANCE_MAX
                    ),
                    "inclination": Sine(),
                },
                {
                    "chirp_mass": torch.tensor([1.5, 2.5]),
                    "distance": torch.tensor([100.0, 200.0]),
                },
                torch.full((2,), LOG_UNIFORM_DENSITY),
                nullcontext(),
            ),
            id="unsampled_prior_skipped",
        ),
        pytest.param(
            (
                {"chirp_mass": Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX)},
                {
                    "chirp_mass": torch.tensor([1.5]),
                    "unknown": torch.tensor([0.0]),
                },
                None,
                pytest.raises(KeyError, match="unknown"),
            ),
            id="unknown_sample_key",
        ),
        pytest.param(
            (
                {"chirp_mass": joint_chirp_mass_prior()},
                {"chirp_mass": torch.tensor([1.5])},
                None,
                pytest.raises(ValueError, match="requires both"),
            ),
            id="joint_missing_distance",
        ),
        pytest.param(
            (
                {"chirp_mass": joint_chirp_mass_prior()},
                {"distance": torch.tensor([100.0])},
                None,
                pytest.raises(ValueError, match="requires both"),
            ),
            id="joint_missing_chirp_mass",
        ),
        pytest.param(
            (
                {"chirp_mass": joint_chirp_mass_prior()},
                {
                    "chirp_mass": torch.tensor([CHIRP_MASS_MAX + 0.5]),
                    "distance": torch.tensor([100.0]),
                },
                torch.tensor([-torch.inf]),
                nullcontext(),
            ),
            id="joint_mass_outside_support",
        ),
    ]
)
def prior_log_prob_special_case(request):
    return request.param


def test_prior_log_prob_special_cases(prior_log_prob_special_case):
    """Check sample keys and score out-of-support joint masses as -inf."""
    distributions, samples, expected, maybe_raises = (
        prior_log_prob_special_case
    )
    with maybe_raises:
        prior = AmplfiPrior(distributions)
        torch.testing.assert_close(prior.log_prob(samples), expected)
