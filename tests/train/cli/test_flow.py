import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import pytest
import torch
import yaml
from ml4gw.dataloading import InMemoryDataset
from ml4gw.waveforms import IMRPhenomD
from ml4gw.waveforms.generator import TimeDomainCBCWaveformGenerator

from amplfi.train.data.datasets import FlowDataset
from amplfi.train.data.utils.utils import ZippedDataset
from amplfi.train.data.waveforms.loader import WaveformLoader


def _write_waveform_bank(path, frequency, signals, parameters):
    delta_f = float(frequency[1] - frequency[0])
    with h5py.File(path, "w") as file:
        file.attrs.update(
            f_min=20.0,
            f_max=float(frequency[-1]),
            f_ref=40.0,
            duration=1 / delta_f,
            delta_f=delta_f,
        )
        file["frequency"] = frequency.numpy()
        for i, name in enumerate(("cross", "plus")):
            file.create_dataset(
                f"waveforms/{name}",
                data=signals[:, i].numpy(),
                chunks=(1, len(frequency)),
            )
        for name, values in parameters.items():
            file[f"parameters/{name}"] = values.numpy()


@pytest.fixture
def waveform_bank(tmp_path):
    path = tmp_path / "waveforms.h5"
    frequency = torch.arange(20.0, 240.25, 0.25, dtype=torch.float64)
    signals = (
        torch.randn(
            36,
            2,
            len(frequency),
            dtype=torch.complex128,
            generator=torch.Generator().manual_seed(7),
        )
        * 1e-24
    )
    parameters = {
        "chirp_mass": torch.arange(36, dtype=torch.float32) + 20,
        "mass_ratio": torch.linspace(0.5, 1, 36),
        "mass_1": torch.linspace(35, 74, 36),
        "mass_2": torch.linspace(25, 59, 36),
        "unused": torch.zeros(36),
    }
    _write_waveform_bank(path, frequency, signals, parameters)
    return path, signals, parameters


class TestAmplfiFlowCLI:
    """Integration tests for amplfi-flow-cli command."""

    @pytest.fixture
    def temp_dirs(self):
        """Create temporary directories for data and output."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            data_dir = temp_path / "data"
            out_dir = temp_path / "output"
            data_dir.mkdir()
            out_dir.mkdir()

            # Set required environment variables
            os.environ["AMPLFI_DATADIR"] = str(data_dir)
            os.environ["AMPLFI_OUTDIR"] = str(out_dir)

            yield data_dir, out_dir

            # Clean up environment variables
            if "AMPLFI_DATADIR" in os.environ:
                del os.environ["AMPLFI_DATADIR"]
            if "AMPLFI_OUTDIR" in os.environ:
                del os.environ["AMPLFI_OUTDIR"]

    def test_flow_training_end_to_end(self, temp_dirs, create_mock_data):
        """Test that amplfi-flow-cli runs end-to-end without errors."""
        data_dir, out_dir = temp_dirs

        # Get path to our test config
        config_path = Path(__file__).parent / "config.yaml"

        # Create mock strain data files
        create_mock_data(data_dir)

        # Run the CLI command
        cmd = ["amplfi-flow-cli", "fit", f"--config={config_path}"]

        # Execute the command and capture output
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout for safety
        )

        assert result.returncode == 0, (
            f"CLI failed with stderr: {result.stderr}"
        )
        assert "max_epochs=2` reached" in result.stderr, (
            f"Training did not complete properly. stderr: {result.stderr}"
        )

    @pytest.mark.skipif(
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available(),
        reason="Requires Gloo",
    )
    @pytest.mark.parametrize(
        "file_waveforms", [False, True], ids=["generated", "file"]
    )
    def test_ddp_data(
        self, temp_dirs, create_mock_data, waveform_bank, file_waveforms
    ):
        data_dir, out_dir = temp_dirs
        create_mock_data(data_dir)
        for path in (data_dir / "test" / "background").glob("*.hdf5"):
            shutil.copyfile(
                path,
                data_dir
                / "train"
                / "background"
                / "background-1000000240-120.hdf5",
            )

        script = Path(__file__).resolve()
        root = script.parents[3]
        config_path = script.with_name("config.yaml")
        if file_waveforms:
            config = yaml.safe_load(config_path.read_text())
            loader_path = f"{WaveformLoader.__module__}.WaveformLoader"
            config["data"]["init_args"]["waveform_sampler"] = {
                "class_path": loader_path,
                "init_args": {
                    "waveform_file": str(waveform_bank[0]),
                    "val_frac": 0.25,
                    "chunk_size": 4,
                    "chunks_per_epoch": 3,
                },
            }
            config_path = out_dir / "file-sampler.yaml"
            config_path.write_text(yaml.safe_dump(config))
            sampler_args = []
        else:
            sampler_args = [
                "--data.init_args.waveform_sampler.init_args.num_val_waveforms=9"
            ]
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "fit",
                f"--config={config_path}",
                "--trainer.strategy=ddp",
                "--trainer.devices=2",
                "--trainer.num_sanity_val_steps=0",
                "--data.init_args.max_num_workers=1",
                *sampler_args,
            ],
            cwd=out_dir,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    filter(None, [str(root), os.environ.get("PYTHONPATH")])
                ),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        train0 = sorted(out_dir.glob("train-0-*.txt"))
        train1 = sorted(out_dir.glob("train-1-*.txt"))
        assert len(train0) == len(train1) == 4
        for record0, record1 in zip(train0, train1, strict=True):
            assert all(
                a != b
                for a, b in zip(
                    record0.read_text().split(),
                    record1.read_text().split(),
                    strict=True,
                )
            )
        if file_waveforms:
            sampled = [
                [
                    json.loads(path.read_text())
                    for path in sorted(out_dir.glob(f"bank-{rank}-*.json"))
                ]
                for rank in range(2)
            ]
            assert len(sampled[0]) == len(sampled[1]) == 4
            assert any(
                set(first) != set(second)
                for first, second in zip(*sampled, strict=True)
            )
            for first, second in zip(*sampled, strict=True):
                assert first != second
                for batch in (first, second):
                    assert len(set(batch)) == 4
                    assert all(20 <= value < 47 for value in batch)

        for epoch in range(2):
            records = [
                [
                    json.loads(path.read_text())
                    for path in sorted(
                        out_dir.glob(f"val-{rank}-{epoch}-*.json")
                    )
                ]
                for rank in range(2)
            ]
            for rows in records:
                assert [row["size"] for row in rows] == [4, 4, 1]
            for row0, row1 in zip(*records, strict=True):
                assert row0["inputs"] == row1["inputs"]
                assert row0["strain"] != row1["strain"]
                assert all(
                    a != b
                    for a, b in zip(
                        row0["extrinsics"], row1["extrinsics"], strict=True
                    )
                )
            mean = (
                sum(
                    row["size"] * row["loss"]
                    for rows in records
                    for row in rows
                )
                / 18
            )
            loss0 = (out_dir / f"val-loss-0-{epoch}.txt").read_text()
            loss1 = (out_dir / f"val-loss-1-{epoch}.txt").read_text()
            assert loss0 == loss1
            assert float(loss0) == pytest.approx(mean)


@pytest.mark.parametrize("world_size, rank", [(1, 0), (2, 1)])
def test_training_seed(monkeypatch, world_size, rank):
    from amplfi.train.data.datasets import base

    seed = Mock()
    monkeypatch.setattr(base.pl, "seed_everything", seed)
    monkeypatch.setattr(base, "Hdf5TimeSeriesDataset", Mock())
    monkeypatch.setattr(base.torch.utils.data, "DataLoader", Mock())
    data = SimpleNamespace(
        trainer=SimpleNamespace(
            world_size=world_size, global_rank=rank, accelerator=None
        ),
        _base_seed=42,
        waveform_sampler=Mock(),
        train_fnames=["a.hdf5", "b.hdf5"],
        sample_length=1,
        num_workers=1,
        hparams=SimpleNamespace(
            ifos=["H1"],
            sample_rate=512,
            batch_size=4,
            batches_per_epoch=2,
            num_files_per_batch=1,
        ),
        _logger=Mock(),
    )

    FlowDataset.train_dataloader(data)
    if world_size > 1:
        seed.assert_called_once_with(42 + rank, workers=True)
    else:
        seed.assert_not_called()


def test_single_device_validation_uses_original_rng():
    def inject(*args):
        return (torch.rand(4), None, None, None)

    data = SimpleNamespace(
        trainer=SimpleNamespace(world_size=1, training=False, validating=True),
        hparams=SimpleNamespace(inference_params=["chirp_mass"]),
        inject=inject,
    )
    background = torch.ones(4, 1, 2)
    cross, plus, params = torch.ones(3, 4, 1)
    batch = ([cross, plus, params], [background])
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator().manual_seed(42)
        torch.set_rng_state(generator.get_state())
        expected, *_ = inject(
            background, cross, plus, {"chirp_mass": params[:, 0]}
        )
        expected_state = torch.get_rng_state()
        torch.set_rng_state(generator.get_state())
        actual, *_ = FlowDataset.on_after_batch_transfer(data, batch, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), expected_state)


@pytest.fixture
def file_sampler(waveform_bank):
    return WaveformLoader(
        waveform_file=waveform_bank[0],
        val_frac=0.25,
        chunk_size=8,
        chunks_per_epoch=3,
        sample_rate=512,
        kernel_length=1,
        fduration=1,
        inference_params=["chirp_mass", "mass_ratio", "dec", "psi", "phi"],
    )


def test_file_sampler_loads_full_validation_set(waveform_bank, file_sampler):
    _, signals, parameters = waveform_bank
    cross, plus, params = file_sampler.get_val_waveforms()
    torch.testing.assert_close(
        params, {k: parameters[k][27:] for k in file_sampler.parameter_names}
    )
    expected = file_sampler.to_time_domain(
        signals[27:, 0],
        signals[27:, 1],
        {k: v[27:] for k, v in parameters.items()},
    )
    torch.testing.assert_close((cross, plus), expected)
    assert cross.shape == plus.shape == (9, 1024)
    assert cross.dtype == plus.dtype == torch.float32
    with pytest.raises(NotImplementedError):
        file_sampler.get_test_waveforms()


def test_file_sampler_reads_and_reuses_contiguous_chunks(
    monkeypatch, waveform_bank
):
    _, signals, parameters = waveform_bank
    reads = []
    getitem = h5py.Dataset.__getitem__

    def track_read(dataset, selection):
        reads.append((dataset.name, selection))
        return getitem(dataset, selection)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track_read)
    sampler = WaveformLoader(
        waveform_file=waveform_bank[0],
        val_frac=0.25,
        chunk_size=8,
        chunks_per_epoch=2,
        sample_rate=512,
        kernel_length=1,
        fduration=1,
        inference_params=["chirp_mass", "mass_ratio", "dec"],
    )
    assert all(path == "/frequency" for path, _ in reads)
    reads.clear()
    torch.testing.assert_close(
        sampler.get_fit_parameters(),
        {k: parameters[k][:27] for k in sampler.parameter_names},
    )
    assert reads == [
        (f"/parameters/{k}", slice(None, 27)) for k in sampler.parameter_names
    ]
    reads.clear()
    read_paths = [
        "/waveforms/cross",
        "/waveforms/plus",
        *(f"/parameters/{k}" for k in sampler.waveform_parameter_names),
    ]
    reads_per_chunk = len(read_paths)

    loader = sampler.train_dataloader(4, 4, num_workers=0, pin_memory=False)
    iterator = iter(loader)
    for i in range(4):
        cross, plus, params = next(iterator)
        chunk = i // 3
        selection = reads[reads_per_chunk * chunk][1]
        assert 0 <= selection.start < selection.stop <= 27
        assert selection.stop - selection.start == 8
        assert len(reads) == reads_per_chunk * (chunk + 1)
        assert reads[reads_per_chunk * chunk :] == [
            (path, selection) for path in read_paths
        ]
        indices = params["chirp_mass"].long() - 20
        assert len(indices.unique()) == 4
        assert all(
            selection.start <= index < selection.stop for index in indices
        )
        assert cross.device.type == plus.device.type == "cpu"
        assert torch.equal(cross, signals[indices, 0])
        assert torch.equal(plus, signals[indices, 1])
        torch.testing.assert_close(
            params,
            {
                k: parameters[k][indices]
                for k in sampler.waveform_parameter_names
            },
        )
    with pytest.raises(StopIteration):
        next(iterator)


def test_file_sampler_keeps_epoch_length_with_multiple_workers(file_sampler):
    background = InMemoryDataset(
        torch.zeros(2, 2048),
        kernel_size=1024,
        batch_size=4,
        batches_per_epoch=3,
    )
    waveforms = file_sampler.train_dataloader(
        4, 3, num_workers=2, pin_memory=False
    )
    assert waveforms.chunk_it.persistent_workers
    assert len(list(waveforms.chunk_it)) == file_sampler.chunks_per_epoch
    loader = ZippedDataset(
        torch.utils.data.DataLoader(background, num_workers=2),
        waveforms,
    )
    batches = list(loader)
    assert len(batches) == len(loader) == 3
    for (raw,), (cross, plus, parameters) in batches:
        assert raw.shape == (4, 2, 1024)
        assert cross.shape == plus.shape == (4, 881)
        assert cross.is_complex() and plus.is_complex()
        assert len(set(parameters["chirp_mass"].tolist())) == 4


@pytest.mark.parametrize(
    ("attr", "value", "message"),
    [
        ("f_max", 300.0, r"Nyquist \(256"),
        ("duration", 2.0, "duration must equal"),
        ("delta_f", 0.5, "duration must equal"),
        ("f_max", 250.0, "last bin at or below f_max"),
    ],
)
def test_file_sampler_rejects_invalid_frequency_metadata(
    waveform_bank, attr, value, message
):
    with h5py.File(waveform_bank[0], "r+") as file:
        file.attrs[attr] = value
    with pytest.raises(ValueError, match=message):
        WaveformLoader(
            waveform_file=waveform_bank[0],
            val_frac=0.25,
            chunk_size=8,
            chunks_per_epoch=3,
            sample_rate=512,
            kernel_length=1,
            fduration=1,
            inference_params=[],
        )


def test_file_sampler_rejects_wrong_signal_length(waveform_bank):
    path, signals, _ = waveform_bank
    with h5py.File(path, "r+") as file:
        del file["waveforms/plus"]
        file["waveforms/plus"] = signals[:, 1, :-1].numpy()
    with pytest.raises(ValueError, match="complex datasets of matching shape"):
        WaveformLoader(
            waveform_file=path,
            val_frac=0.25,
            chunk_size=8,
            chunks_per_epoch=3,
            sample_rate=512,
            kernel_length=1,
            fduration=1,
            inference_params=["chirp_mass", "mass_ratio", "dec"],
        )


def test_file_sampler_matches_cbc_conditioning(tmp_path):
    path = tmp_path / "conditioned.h5"
    params = {
        name: torch.full((2,), value, dtype=torch.float64)
        for name, value in {
            "chirp_mass": 21.237,
            "mass_ratio": 2 / 3,
            "mass_1": 30.0,
            "mass_2": 20.0,
            "s1z": 0.0,
            "s2z": 0.0,
            "chi1": 0.0,
            "chi2": 0.0,
            "inclination": 0.3,
            "distance": 100.0,
            "phic": 0.2,
        }.items()
    }
    generator = TimeDomainCBCWaveformGenerator(
        IMRPhenomD(),
        sample_rate=512,
        duration=2,
        f_min=20,
        f_ref=40,
        right_pad=0,
    )
    cross, plus = generator.generate_conditioned_fd_waveform(**params)
    frequency = generator.get_frequencies(256 / (cross.shape[-1] - 1)).double()
    _write_waveform_bank(
        path, frequency, torch.stack([cross, plus], dim=1), params
    )

    sampler = WaveformLoader(
        waveform_file=path,
        val_frac=0.5,
        chunk_size=1,
        chunks_per_epoch=1,
        sample_rate=512,
        kernel_length=1,
        fduration=1,
        right_pad=0.125,
        inference_params=["mass_ratio"],
    )
    generator.right_pad = 0.625
    expected_cross, expected_plus = generator(**params)
    cross, plus, _ = sampler.get_val_waveforms()
    torch.testing.assert_close(
        cross, expected_cross[1:].float(), atol=0, rtol=1e-6
    )
    torch.testing.assert_close(
        plus, expected_plus[1:].float(), atol=0, rtol=1e-6
    )


@pytest.mark.parametrize(
    "chunk_size,chunks_per_epoch,message",
    [(28, 2, "number of training waveforms"), (8, 0, "must be positive")],
)
def test_file_sampler_rejects_invalid_chunk_options(
    waveform_bank, chunk_size, chunks_per_epoch, message
):
    with pytest.raises(ValueError, match=message):
        WaveformLoader(
            waveform_file=waveform_bank[0],
            val_frac=0.25,
            chunk_size=chunk_size,
            chunks_per_epoch=chunks_per_epoch,
            sample_rate=512,
            kernel_length=1,
            fduration=1,
            inference_params=[],
        )


def test_file_sampler_rejects_chunk_smaller_than_batch(file_sampler):
    with pytest.raises(
        ValueError, match="chunk_size=8 must be at least batch_size=9"
    ):
        file_sampler.train_dataloader(9, 3, num_workers=0, pin_memory=False)


def _ddp_probe():
    from amplfi.train.cli.flow import main
    from amplfi.train.models.flow import FlowModel

    def digest(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()

    transfer = FlowDataset.on_after_batch_transfer
    validation_step = FlowModel.validation_step
    validation_end = FlowModel.on_validation_end

    def record(self, batch, dataloader_idx):
        trainer = self.trainer
        if trainer.training:
            if isinstance(self.waveform_sampler, WaveformLoader):
                [background], (_, _, params) = batch
                Path(
                    f"bank-{trainer.global_rank}-{trainer.current_epoch}-"
                    f"{trainer.global_step}.json"
                ).write_text(json.dumps(params["chirp_mass"].tolist()))
            else:
                [background] = batch
            raw = digest(background)
        else:
            [cross, plus, params], [background] = batch
            self.validation_inputs = [
                digest(x) for x in (cross, plus, params, background)
            ]
        output = transfer(self, batch, dataloader_idx)
        if trainer.training:
            strain, _, parameters, _ = output
            Path(
                f"train-{trainer.global_rank}-{trainer.current_epoch}-"
                f"{trainer.global_step}.txt"
            ).write_text(f"{raw} {digest(strain)} {digest(parameters)}")
        return output

    def record_validation(self, batch, batch_idx):
        loss = validation_step(self, batch, batch_idx)
        strain, _, parameters, _ = batch
        split = "sanity" if self.trainer.sanity_checking else "val"
        Path(
            f"{split}-{self.global_rank}-{self.current_epoch}-{batch_idx}.json"
        ).write_text(
            json.dumps(
                {
                    "inputs": self.trainer.datamodule.validation_inputs,
                    "size": len(strain),
                    "strain": digest(strain),
                    "extrinsics": [digest(x) for x in parameters[:, -3:].T],
                    "loss": loss.item(),
                }
            )
        )
        return loss

    def record_validation_end(self):
        validation_end(self)
        if not self.trainer.sanity_checking:
            Path(
                f"val-loss-{self.global_rank}-{self.current_epoch}.txt"
            ).write_text(
                str(self.trainer.callback_metrics["valid_loss"].item())
            )

    FlowDataset.on_after_batch_transfer = record
    FlowModel.validation_step = record_validation
    FlowModel.on_validation_end = record_validation_end
    main(sys.argv[1:])


if __name__ == "__main__":
    _ddp_probe()
