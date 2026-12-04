import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from ml4gw.distributions import UniformChirpDistance
from torch.distributions import Uniform

from amplfi.train.models.flow import FlowModel
from amplfi.train.prior import AmplfiPrior


CHIRP_MASS_MIN, CHIRP_MASS_MAX = 1, 3
CHIRP_DISTANCE_MIN, CHIRP_DISTANCE_MAX = 10, 500
REFERENCE_CHIRP_MASS = 1.4


@pytest.fixture
def chirp_distance_prior():
    distribution = UniformChirpDistance(
        Uniform(CHIRP_MASS_MIN, CHIRP_MASS_MAX),
        minimum=CHIRP_DISTANCE_MIN,
        maximum=CHIRP_DISTANCE_MAX,
        reference_chirp_mass=REFERENCE_CHIRP_MASS,
    )
    return AmplfiPrior({"chirp_mass": distribution})


@pytest.fixture
def flow_valid_case(tmp_path, monkeypatch, chirp_distance_prior):
    """A fixture with valid posterior sample keys compatible with
    UniformChirpDistance prior."""
    # Sample columns: chirp_mass, luminosity distance, phi.
    samples = torch.tensor(
        [
            # In support.
            [1.4, 100.0, 0.25],
            # Luminosity distance exceeds the limit at this mass.
            [1.0, 450.0, 0.50],
            # Zero chirp mass.
            [0.0, 100.0, 0.50],
            # Negative chirp mass.
            [-1.0, 100.0, 0.50],
            # In support.
            [2.0, 250.0, 0.75],
        ]
    )
    # Distinct stub scores label each row and catch misaligned filtering.
    flow_log_prob = -torch.arange(1.0, len(samples) + 1)
    arch = SimpleNamespace(
        sample=Mock(return_value=samples[:, None, :] / 2),
        log_prob=Mock(return_value=flow_log_prob[:, None]),
    )
    model = FlowModel(
        arch=arch,
        inference_params=["chirp_mass", "distance", "phi"],
        learning_rate=1e-3,
        pct_start=0.1,
        train_outdir=tmp_path,
        filter_params=True,
        samples_per_event=len(samples),
    )
    monkeypatch.setattr(model, "scale", lambda values, reverse: values * 2)
    model.trainer = SimpleNamespace(
        datamodule=SimpleNamespace(
            waveform_sampler=SimpleNamespace(
                training_prior=chirp_distance_prior
            ),
            dec=Uniform(0, 1),
            psi=Uniform(0, 1),
            phi=Uniform(0, 1),
        )
    )

    keep = [0, 4]
    expected_samples = samples[keep]
    log_prior = (
        -math.log(CHIRP_MASS_MAX - CHIRP_MASS_MIN)
        - math.log(CHIRP_DISTANCE_MAX - CHIRP_DISTANCE_MIN)
        - (5 / 6) * torch.log(expected_samples[:, 0] / REFERENCE_CHIRP_MASS)
    )
    expected = torch.column_stack(
        (expected_samples, flow_log_prob[keep], log_prior)
    )
    return model, expected


@pytest.fixture
def flow_invalid_case(tmp_path, chirp_distance_prior):
    """Similar to the above but with missing distance samples,
    which should raise an error when filtering."""
    model = FlowModel(
        arch=Mock(),
        inference_params=["chirp_mass", "phi"],
        learning_rate=1e-3,
        pct_start=0.1,
        train_outdir=tmp_path,
    )
    model.trainer = SimpleNamespace(
        datamodule=SimpleNamespace(
            waveform_sampler=SimpleNamespace(
                training_prior=chirp_distance_prior
            ),
            dec=Uniform(0, 1),
            psi=Uniform(0, 1),
            phi=Uniform(0, 1),
        )
    )
    return model


def test_flow_model_joint_prior_filtering(flow_valid_case):
    """Keep scores aligned after filtering."""
    model, expected = flow_valid_case
    model.on_test_epoch_start()
    result, _ = model.analyze_event(strain=None, asds=None)
    columns = model.inference_params + ["log_prob", "log_prior"]
    actual = torch.tensor(result.posterior[columns].to_numpy())
    torch.testing.assert_close(actual, expected)


def test_flow_model_joint_prior_missing_distance(flow_invalid_case):
    with pytest.raises(ValueError, match="distance.*in inference_params"):
        flow_invalid_case.on_fit_start()
        flow_invalid_case.on_test_epoch_start()
