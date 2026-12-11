from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch.utilities.seed import isolate_rng
from ml4gw.distributions import UniformChirpDistance
from ml4gw.waveforms import TaylorF2
from torch.distributions import Uniform

from amplfi.train.conversion import aligned_to_lalsimulation_parameters
from amplfi.train.data.datasets import FlowDataset
from amplfi.train.data.waveforms.generator.cbc import CBCGenerator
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
def make_flow_dataset(
    tmp_path, monkeypatch, create_mock_data, chirp_distance_prior
):
    sample_rate = 512
    duration = 8
    seed = 42
    create_mock_data(tmp_path, sample_rate, duration)

    training_prior = AmplfiPrior(
        {
            **chirp_distance_prior.priors,
            "mass_ratio": Uniform(0.5, 1.0),
            "chi1": Uniform(-0.05, 0.05),
            "chi2": Uniform(-0.05, 0.05),
            "phic": Uniform(0.0, 2 * torch.pi),
            "inclination": Uniform(0.0, torch.pi),
        },
        conversion_function=aligned_to_lalsimulation_parameters,
    )
    monkeypatch.setenv("PL_GLOBAL_SEED", str(seed))
    monkeypatch.setenv("PL_SEED_WORKERS", "0")

    def make(rank=0):
        sampler = CBCGenerator(
            approximant=TaylorF2(),
            f_min=60,
            f_ref=60,
            right_pad=0.1,
            training_prior=training_prior,
            inference_params=["chirp_mass", "distance"],
            num_val_waveforms=3,
            num_test_waveforms=0,
            num_fit_params=8,
            sample_rate=sample_rate,
            kernel_length=1,
            fduration=1,
        )
        data = FlowDataset(
            data_dir=str(tmp_path),
            waveform_sampler=sampler,
            inference_params=[*sampler.inference_params, "dec", "psi", "phi"],
            ifos=["H1", "L1"],
            dec=Uniform(-1.0, 1.0),
            psi=Uniform(0.0, torch.pi),
            phi=Uniform(0.0, 2 * torch.pi),
            highpass=20,
            sample_rate=sample_rate,
            kernel_length=sampler.kernel_length,
            fduration=sampler.fduration,
            psd_length=4,
            batch_size=3,
            batches_per_epoch=1,
            min_valid_duration=duration,
            max_num_workers=0,
            seed=seed,
        )
        data.trainer = SimpleNamespace(
            world_size=2,
            global_rank=rank,
            accelerator=None,
            device_ids=[0, 1],
            lightning_module=SimpleNamespace(device=torch.device("cpu")),
            training=False,
            validating=False,
            testing=False,
        )
        monkeypatch.setattr(data, "get_world_size_and_rank", lambda: (2, rank))
        return data

    with isolate_rng():
        yield make
