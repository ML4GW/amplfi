import logging
from functools import partial
from itertools import combinations
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from amplfi.train.data.datasets import (
    FlowDataset,
    ParameterTestingDataset,
    RawStrainTestingDataset,
    SimilarityDataset,
    StrainTestingDataset,
)
from amplfi.train.data.datasets.base import AmplfiDataset


@pytest.fixture
def analysis_input():
    sample_rate = 256
    rng = torch.Generator().manual_seed(287)
    strain = torch.randn(2, 2, 6 * sample_rate, generator=rng) * 1e-22
    times = torch.arange(2 * sample_rate) / sample_rate
    phase = 2 * torch.pi * (25 * times + 8 * times.square())
    envelope = 5e-22 * torch.exp(-((times - 1.5) / 0.2).square())
    return (
        strain,
        (envelope * phase.cos())[None],
        (envelope * phase.sin())[None],
    )


@pytest.fixture
def dataset(analysis_input):
    _, cross, plus = analysis_input
    angles = tuple(torch.tensor([value]) for value in (0.3, 0.2, 0.5))
    dataset = SimpleNamespace(
        _logger=logging.getLogger(__name__),
        device=torch.device("cpu"),
        trainer=SimpleNamespace(training=True, testing=False),
        hparams=SimpleNamespace(
            kernel_length=1.5,
            fduration=0.5,
            fftlength=1,
            sample_rate=256,
            highpass=25,
            ifos=["H1", "L1"],
            inference_params=["dec"],
        ),
        fit_scaler=lambda: None,
        scale=lambda parameters: parameters,
        transform=lambda parameters: parameters,
        sample_extrinsic=lambda _: angles,
        waveform_sampler=SimpleNamespace(sample=lambda _: (cross, plus, {})),
        augmentor=lambda waveform: -waveform,
        test_parameters=pd.DataFrame(
            dict(zip(("dec", "psi", "phi"), angles, strict=True))
        ),
    )
    AmplfiDataset.build_transforms(dataset, "fit")
    return dataset


@pytest.fixture
def batches(analysis_input, dataset):
    strain, cross, plus = analysis_input
    gps = torch.tensor(
        [1_000_000_000.25, 1_000_000_001.25], dtype=torch.float64
    )
    parameters = torch.from_numpy(dataset.test_parameters.to_numpy(copy=True))
    return {
        "training": [strain[:1].clone()],
        "strain": (strain[:1], torch.tensor([[0.3]])),
        "parameters": ([cross, plus, parameters], [strain[:1]]),
        "raw_pair": ([strain], gps),
        "raw_single": ([strain[:1]], gps[:1]),
    }


def one_view(view):
    return (view,)


def check_snr(extras):
    snr = extras[-1]
    assert snr.shape == (1,)
    assert torch.isfinite(snr).all()
    assert (snr > 0).all()


def check_no_snr(extras):
    assert extras[-1] is None


def check_gps(expected, extras):
    torch.testing.assert_close(extras[0], expected)


@pytest.fixture(
    params=[
        pytest.param(
            (FlowDataset, "training", False, one_view, 1, ("snr",)), id="flow"
        ),
        pytest.param(
            (SimilarityDataset, "training", False, tuple, 1, ()),
            id="similarity",
        ),
        pytest.param(
            (SimilarityDataset, "training", True, tuple, 1, ()),
            id="similarity-noiseless",
        ),
        pytest.param(
            (StrainTestingDataset, "strain", False, one_view, 1, ("no_snr",)),
            id="pre-injected",
        ),
        pytest.param(
            (
                ParameterTestingDataset,
                "parameters",
                False,
                one_view,
                1,
                ("snr",),
            ),
            id="parameter-injected",
        ),
        pytest.param(
            (
                RawStrainTestingDataset,
                "raw_pair",
                False,
                one_view,
                2,
                ("gps",),
            ),
            id="raw-pair",
        ),
    ]
)
def preprocessing_case(request, dataset, batches):
    cls, batch_key, noiseless, unpack_views, batch_size, extra_keys = (
        request.param
    )
    dataset.noiseless_view = noiseless
    dataset.trainer.testing = batch_key != "training"
    dataset.trainer.training = not dataset.trainer.testing
    dataset.inject = partial(cls.inject, dataset)
    checks = {
        "snr": check_snr,
        "no_snr": check_no_snr,
        "gps": partial(check_gps, batches["raw_pair"][1]),
    }
    run = partial(cls.on_after_batch_transfer, dataset, batches[batch_key], 0)
    freqs = torch.fft.rfftfreq(384, d=1 / dataset.hparams.sample_rate)
    return (
        run,
        unpack_views,
        (batch_size, 2, 384),
        (1, 2, int((freqs > dataset.hparams.highpass).sum())),
        tuple(checks[key] for key in extra_keys),
    )


def test_estimator_returns_asd_scale(dataset, analysis_input):
    strain, _, _ = analysis_input
    _, asds = dataset.asd_estimator(strain)
    sample_rate = dataset.hparams.sample_rate
    nfft = int(dataset.hparams.fftlength * sample_rate)
    freqs = torch.fft.rfftfreq(nfft, d=1 / sample_rate)
    median_asd = asds[..., freqs > dataset.hparams.highpass].median().item()
    assert 1e-24 < median_asd < 1e-20, (
        f"Unexpected ASD scale: {median_asd:.3e}"
    )


def test_spectral_preprocessing(preprocessing_case):
    run, unpack_views, strain_shape, asd_shape, check_extras = (
        preprocessing_case
    )
    whitened, asds, *extras = run()
    views = unpack_views(whitened)
    for view in views:
        assert view.shape == strain_shape
        assert torch.isfinite(view).all()
    for left, right in combinations(views, 2):
        assert not torch.equal(left, right)

    assert asds.shape == asd_shape
    assert torch.isfinite(asds).all()
    assert (asds > 0).all()

    for check in check_extras:
        check(extras)


@pytest.fixture(
    params=[
        pytest.param((FlowDataset, "training", True), id="flow"),
        pytest.param(
            (RawStrainTestingDataset, "raw_single", False), id="raw-single"
        ),
    ]
)
def interpolation_case(request, dataset, analysis_input, batches):
    cls, batch_key, interpolate_to_analysis = request.param
    dataset.inject = partial(cls.inject, dataset)
    analysis, expected = dataset.asd_estimator(analysis_input[0][:1])
    if interpolate_to_analysis:
        expected = F.interpolate(
            expected, size=(analysis.shape[-1] // 2 + 1,), mode="linear"
        )
    freqs = torch.fft.rfftfreq(384, d=1 / dataset.hparams.sample_rate)
    expected = F.interpolate(expected, size=(len(freqs),), mode="linear")
    check_extras = {
        "training": (),
        "raw_single": (partial(check_gps, batches["raw_single"][1]),),
    }
    return (
        partial(cls.on_after_batch_transfer, dataset, batches[batch_key], 0),
        expected[..., freqs > dataset.hparams.highpass],
        check_extras[batch_key],
    )


def test_model_context_interpolates_asd_directly(interpolation_case):
    run, expected, check_extras = interpolation_case
    _, actual, *extras = run()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
    for check in check_extras:
        check(extras)
