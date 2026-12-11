import torch


def test_train_val_batch_shape(make_flow_dataset):
    data = make_flow_dataset()
    data.setup("fit")

    batch_size = data.hparams.batch_size
    samples = int(data.hparams.kernel_length * data.hparams.sample_rate)
    bins = int((data.frequencies > data.hparams.highpass).sum())
    for training in (True, False):
        data.trainer.training = training
        data.trainer.validating = not training
        loader = data.train_dataloader() if training else data.val_dataloader()
        batch = next(iter(loader))
        strain, asds, parameters, snrs = data.on_after_batch_transfer(batch, 0)

        assert strain.shape == (batch_size, data.num_ifos, samples)
        assert asds.shape == (batch_size, data.num_ifos, bins)
        assert parameters.shape == (batch_size, data.num_params)
        assert snrs.shape == (batch_size,)


def test_ddp_training_prior_draws_differ_by_rank(make_flow_dataset):
    def draw(rank):
        data = make_flow_dataset(rank)
        data.setup("fit")
        data.train_dataloader()
        return data.waveform_sampler.training_prior(10)

    rank0, rank1 = draw(0), draw(1)
    assert rank0.keys() == rank1.keys()
    for name, samples in rank0.items():
        assert samples.shape == rank1[name].shape == (10,)
        if name in {"s1x", "s1y", "s2x", "s2y"}:
            assert torch.equal(samples, torch.zeros_like(samples)), name
            assert torch.equal(rank1[name], samples), name
        else:
            assert not torch.equal(samples, rank1[name]), name


def test_ddp_setup_shares_full_validation_data_and_scaler(make_flow_dataset):
    rank0 = make_flow_dataset(0)
    rank0.setup("fit")
    rank1 = make_flow_dataset(1)
    rank1.setup("fit")

    count = rank0.waveform_sampler.num_val_waveforms
    assert rank0.val_waveforms.shape[:2] == (2, count)
    assert rank0.val_parameters.shape == (count, 2)
    assert len(rank0.val_background) == count
    for name in ("val_waveforms", "val_parameters", "val_background"):
        torch.testing.assert_close(
            getattr(rank0, name), getattr(rank1, name), rtol=0, atol=0
        )
    assert rank0.scaler.built and rank1.scaler.built
    torch.testing.assert_close(
        rank0.scaler.state_dict(), rank1.scaler.state_dict(), rtol=0, atol=0
    )
