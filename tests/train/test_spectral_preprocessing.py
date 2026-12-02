import logging
from functools import partial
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


def build_dataset(dataset_class, cross, plus, noiseless):
    angles = tuple(torch.tensor([value]) for value in (0.3, 0.2, 0.5))
    dataset = SimpleNamespace(
        _logger=logging.getLogger(__name__),
        device=torch.device("cpu"),
        trainer=SimpleNamespace(
            training=True, testing=dataset_class is not FlowDataset
        ),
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
        noiseless_view=noiseless,
        augmentor=lambda waveform: -waveform,
        test_parameters=pd.DataFrame(
            dict(zip(("dec", "psi", "phi"), angles, strict=True))
        ),
    )
    AmplfiDataset.build_transforms(dataset, "fit")
    if dataset_class in (FlowDataset, SimilarityDataset):
        dataset.inject = partial(dataset_class.inject, dataset)
    return dataset


@pytest.mark.parametrize(
    ("dataset_class", "noiseless"),
    [
        (FlowDataset, False),
        (SimilarityDataset, False),
        (SimilarityDataset, True),
        (StrainTestingDataset, False),
        (ParameterTestingDataset, False),
        (RawStrainTestingDataset, False),
    ],
)
def test_spectral_preprocessing(analysis_input, dataset_class, noiseless):
    strain, cross, plus = analysis_input
    dataset = build_dataset(dataset_class, cross, plus, noiseless)
    if dataset_class is RawStrainTestingDataset:
        gps = torch.tensor(
            [1_000_000_000.25, 1_000_000_001.25], dtype=torch.float64
        )
        batch = ([strain], gps)
    elif dataset_class is ParameterTestingDataset:
        parameters = torch.from_numpy(
            dataset.test_parameters.to_numpy(copy=True)
        )
        batch = ([cross, plus, parameters], [strain[:1]])
    elif dataset_class is StrainTestingDataset:
        batch = (strain[:1], torch.tensor([[0.3]]))
    else:
        batch = [strain[:1]]

    whitened, asds, *extras = dataset_class.on_after_batch_transfer(
        dataset, batch, 0
    )
    views = whitened if dataset_class is SimilarityDataset else (whitened,)
    batch_size = 2 if dataset_class is RawStrainTestingDataset else 1
    for view in views:
        assert view.shape == (batch_size, 2, 384)
        assert torch.isfinite(view).all()
    if dataset_class is SimilarityDataset:
        assert not torch.equal(views[0], views[1])

    freqs = torch.fft.rfftfreq(384, d=1 / 256)
    assert asds.shape == (1, 2, int((freqs > 25).sum()))
    assert torch.isfinite(asds).all()
    assert (asds > 0).all()

    if dataset_class in (FlowDataset, ParameterTestingDataset):
        snr = extras[-1]
        assert snr.shape == (1,)
        assert torch.isfinite(snr).all()
        assert (snr > 0).all()
    elif dataset_class is StrainTestingDataset:
        assert extras[-1] is None
    elif dataset_class is RawStrainTestingDataset:
        torch.testing.assert_close(extras[0], gps)


@pytest.mark.parametrize(
    "dataset_class", [FlowDataset, RawStrainTestingDataset]
)
def test_model_context_interpolates_asd_directly(
    analysis_input, dataset_class
):
    strain, cross, plus = analysis_input
    strain = strain[:1]
    dataset = build_dataset(dataset_class, cross, plus, False)
    analysis, expected = dataset.asd_estimator(strain)
    if dataset_class is FlowDataset:
        batch = [strain.clone()]
        expected = F.interpolate(
            expected, size=(analysis.shape[-1] // 2 + 1,), mode="linear"
        )
    else:
        gps = torch.tensor([1_000_000_000.25], dtype=torch.float64)
        batch = ([strain], gps)

    whitened, actual, *extras = dataset_class.on_after_batch_transfer(
        dataset, batch, 0
    )
    freqs = torch.fft.rfftfreq(whitened.shape[-1], d=1 / 256)
    expected = F.interpolate(expected, size=(len(freqs),), mode="linear")
    expected = expected[..., freqs > dataset.hparams.highpass]
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
    if dataset_class is RawStrainTestingDataset:
        torch.testing.assert_close(extras[0], gps)
