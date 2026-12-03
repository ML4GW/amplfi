import math

import pytest
import torch
from ml4gw.distributions import UniformChirpDistance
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
            ),
            id="joint",
        ),
        pytest.param(
            (
                {"chirp_mass": Uniform(1, 3), "distance": Uniform(10, 500)},
                independent_log_prob,
            ),
            id="independent",
        ),
    ]
)
def mass_and_distance_prior(request):
    distributions, expected_log_prob = request.param
    return AmplfiPrior(distributions), expected_log_prob


def test_prior_sampling_and_log_prob(mass_and_distance_prior):
    prior, expected_log_prob = mass_and_distance_prior
    n = 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        samples = prior(n)

    assert samples.keys() == {"chirp_mass", "distance"}
    assert samples["chirp_mass"].shape == samples["distance"].shape == (n,)

    log_prob = prior.log_prob(samples)
    assert torch.isfinite(log_prob).all()
    torch.testing.assert_close(log_prob, expected_log_prob(samples))
