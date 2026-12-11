"""Tests for FlowDataset"""

import torch


def test_train_val_batch_shape(make_flow_dataset):
    """Test tensor shapes for training and validation batches"""
    data = make_flow_dataset()
    data.setup("fit")

    batch_size = data.hparams.batch_size
    num_ts_samples = int(data.hparams.kernel_length * data.hparams.sample_rate)
    num_freq_bins = int((data.frequencies > data.hparams.highpass).sum())

    # training
    data.trainer.training = True
    loader = data.train_dataloader()
    batch = next(iter(loader))
    strain, asds, parameters, snrs = data.on_after_batch_transfer(batch, 0)

    assert strain.shape == (batch_size, data.num_ifos, num_ts_samples)
    assert asds.shape == (batch_size, data.num_ifos, num_freq_bins)
    assert parameters.shape == (batch_size, data.num_params)
    assert snrs.shape == (batch_size,)

    # validation
    data.setup("validate")
    data.trainer.training = False
    data.trainer.validating = True
    loader = data.val_dataloader()
    batch = next(iter(loader))
    strain, asds, parameters, snrs = data.on_after_batch_transfer(batch, 0)
    assert strain.shape == (batch_size, data.num_ifos, num_ts_samples)
    assert asds.shape == (batch_size, data.num_ifos, num_freq_bins)
    assert parameters.shape == (batch_size, data.num_params)
    assert snrs.shape == (batch_size,)


def test_ddp_training_prior_draws_differ_by_rank(make_flow_dataset):
    """Test that different prior samples are drawn in different ranks
    during DDP. We want different ranks to see different training data."""

    def draw(rank):
        data = make_flow_dataset(rank)
        data.setup("fit")
        data.train_dataloader()
        return data.waveform_sampler.training_prior(10)

    rank0, rank1 = draw(0), draw(1)
    assert rank0.keys() == rank1.keys()
    # non aligned spin components are set to zero. Drop them and compare.
    for name in {"s1x", "s1y", "s2x", "s2y"}:
        rank0.pop(name)
        rank1.pop(name)
    for name, samples in rank0.items():
        assert not torch.equal(samples, rank1[name])


def test_ddp_setup_shares_full_validation_data_and_scaler(make_flow_dataset):
    """Test that the standard scaler on different ranks is the same.
    They also have the same waveform polarizations, but get different
    project parameters."""
    rank0 = make_flow_dataset(0)
    rank0.setup("fit")
    rank1 = make_flow_dataset(1)
    rank1.setup("fit")
    # same scaler
    torch.testing.assert_close(
        rank0.scaler.state_dict(), rank1.scaler.state_dict(), rtol=0, atol=0
    )

    # identical polarizations and backgrounds on both ranks
    torch.testing.assert_close(
        rank0.val_waveforms, rank1.val_waveforms, rtol=0, atol=0
    )
    torch.testing.assert_close(
        rank0.val_background, rank1.val_background, rtol=0, atol=0
    )
    # dec, psi, phi projection parameters are injected on the fly
    rank0.trainer.validating = True
    rank1.trainer.validating = True
    batch0 = next(iter(rank0.val_dataloader()))
    batch1 = next(iter(rank1.val_dataloader()))
    strain0, asds0, parameters0, snrs0 = rank0.on_after_batch_transfer(
        batch0, 0
    )
    strain1, asds1, parameters1, snrs1 = rank1.on_after_batch_transfer(
        batch1, 0
    )
    # in this case, inference params are chirp_mass and distance
    # first 2 columns are equal
    assert torch.equal(parameters0[:, :2], parameters1[:, :2])
    # dec, psi, phi are different
    assert not torch.equal(parameters0[:, 2:], parameters1[:, 2:])
    # hence projected strain and snrs are different
    assert not torch.equal(strain0, strain1)
    assert not torch.equal(snrs0, snrs1)
    # asds are the same
    assert torch.equal(asds0, asds1)
