from types import SimpleNamespace
from unittest.mock import Mock

import bilby
import numpy as np
import pandas as pd
import pytest
import torch
from bilby.core import prior as bilby_prior
from torch.distributions import Uniform

from amplfi.train.prior import AmplfiPrior
from amplfi.utils.result import AmplfiResult


CHIRP_MASS_MIN, CHIRP_MASS_MAX = 1, 3
DISTANCE_MIN, DISTANCE_MAX = 10, 500
SEED = 42
NUM_SAMPLES = 32


@pytest.fixture
def training_prior():
    return AmplfiPrior(
        {
            "chirp_mass": Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX),
            "distance": Uniform(DISTANCE_MIN, DISTANCE_MAX),
        }
    )


@pytest.fixture
def posterior_result(training_prior):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        samples = training_prior(NUM_SAMPLES)
    posterior = pd.DataFrame(samples)
    posterior["log_prior"] = training_prior.log_prob(samples).numpy()
    return AmplfiResult(posterior=posterior)


def unchanged_weights(chirp_mass):
    return np.ones_like(chirp_mass)


def linear_mass_weights(chirp_mass):
    # Ratio of the index-1 power-law PDF to the uniform PDF on the same bounds.
    return 2 * chirp_mass / (CHIRP_MASS_MIN + CHIRP_MASS_MAX)


@pytest.fixture(
    params=[
        pytest.param(
            (
                {
                    "chirp_mass": bilby_prior.Uniform(
                        CHIRP_MASS_MIN, CHIRP_MASS_MAX
                    ),
                    "distance": bilby_prior.Uniform(
                        DISTANCE_MIN, DISTANCE_MAX
                    ),
                },
                unchanged_weights,
            ),
            id="same_as_training",
        ),
        pytest.param(
            (
                {
                    "chirp_mass": bilby_prior.PowerLaw(
                        alpha=1, minimum=CHIRP_MASS_MIN, maximum=CHIRP_MASS_MAX
                    ),
                    "distance": bilby_prior.Uniform(
                        DISTANCE_MIN, DISTANCE_MAX
                    ),
                },
                linear_mass_weights,
            ),
            id="reweighted",
        ),
    ]
)
def target_prior_case(request):
    priors, expected_weights = request.param
    return bilby_prior.PriorDict(priors), expected_weights


def test_reweight_to_prior(posterior_result, target_prior_case, monkeypatch):
    """Keep unit weights for the same prior; favor higher masses otherwise."""
    target, expected_weights = target_prior_case
    rejection_sample = Mock(wraps=bilby.core.result.rejection_sample)
    monkeypatch.setattr(
        bilby.core.result, "rejection_sample", rejection_sample
    )
    monkeypatch.setattr(
        bilby.core.result,
        "random",
        SimpleNamespace(rng=np.random.default_rng(SEED)),
    )
    original = posterior_result.posterior.copy()

    reweighted = posterior_result.reweight_to_prior(target)

    rejection_sample.assert_called_once()
    _, actual_weights = rejection_sample.call_args.args
    weights = expected_weights(original["chirp_mass"].to_numpy())
    np.testing.assert_allclose(actual_weights, weights, rtol=1e-6)
    thresholds = np.random.default_rng(SEED).uniform(
        0, weights.max(), len(weights)
    )
    expected = original.loc[weights > thresholds].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        reweighted.posterior, expected, check_dtype=False
    )
    pd.testing.assert_frame_equal(posterior_result.posterior, original)
