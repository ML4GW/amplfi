import math
from contextlib import nullcontext

import pytest
import torch
from ml4gw.distributions import Sine, UniformChirpDistance
from torch.distributions import Uniform

from amplfi.train.prior import AmplfiPrior


LOG_UNIFORM_DENSITY = -math.log(3 - 1) - math.log(500 - 10)


def joint_log_prob(samples):
    relative_mass = samples["chirp_mass"] / 1.4
    return LOG_UNIFORM_DENSITY - (5 / 6) * torch.log(relative_mass)


def independent_log_prob(samples):
    return torch.full_like(samples["chirp_mass"], LOG_UNIFORM_DENSITY)


@pytest.fixture(
    params=[
        pytest.param(
            (
                {
                    "chirp_mass": UniformChirpDistance(
                        Uniform(1, 3),
                        minimum=10,
                        maximum=500,
                        reference_chirp_mass=1.4,
                    )
                },
                joint_log_prob,
                nullcontext(),
            ),
            id="joint",
        ),
        pytest.param(
            (
                {"chirp_mass": Uniform(1, 3), "distance": Uniform(10, 500)},
                independent_log_prob,
                nullcontext(),
            ),
            id="independent",
        ),
        pytest.param(
            (
                {
                    "chirp_mass": UniformChirpDistance(Uniform(1, 3), 10, 500),
                    "distance": Uniform(10, 500),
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
    distributions, expected_log_prob, expectation = mass_and_distance_prior
    n = 4
    with expectation:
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
                    "chirp_mass": Uniform(1, 3),
                    "distance": Uniform(10, 500),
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
                {"chirp_mass": Uniform(1, 3)},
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
                {"chirp_mass": UniformChirpDistance(Uniform(1, 3), 10, 500)},
                {"chirp_mass": torch.tensor([1.5])},
                None,
                pytest.raises(ValueError, match="requires both"),
            ),
            id="joint_missing_distance",
        ),
        pytest.param(
            (
                {"chirp_mass": UniformChirpDistance(Uniform(1, 3), 10, 500)},
                {"distance": torch.tensor([100.0])},
                None,
                pytest.raises(ValueError, match="requires both"),
            ),
            id="joint_missing_chirp_mass",
        ),
    ]
)
def prior_log_prob_special_case(request):
    return request.param


def test_prior_log_prob_special_cases(prior_log_prob_special_case):
    """Skip unsampled priors and reject unknown keys or partial joint pairs."""
    distributions, samples, expected, expectation = prior_log_prob_special_case
    with expectation:
        prior = AmplfiPrior(distributions)
        torch.testing.assert_close(prior.log_prob(samples), expected)
