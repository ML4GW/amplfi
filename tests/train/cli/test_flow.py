import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from amplfi.train.data.datasets import FlowDataset
from amplfi.train.data.waveforms.loader import WaveformLoader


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
    def test_ddp_data(self, temp_dirs, create_mock_data):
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
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "fit",
                f"--config={script.with_name('config.yaml')}",
                "--trainer.strategy=ddp",
                "--trainer.devices=2",
                "--trainer.enable_checkpointing=true",
                '--trainer.logger={"class_path":"lightning.pytorch.loggers.CSVLogger",'
                '"init_args":{"save_dir":"."}}',
                '--trainer.callbacks=[{"class_path":'
                '"lightning.pytorch.callbacks.ModelCheckpoint",'
                '"init_args":{"monitor":"valid_loss"}},'
                '{"class_path":"amplfi.train.callbacks.SaveAugmentedBatch"}]',
                "--data.init_args.max_num_workers=1",
                "--data.init_args.waveform_sampler.init_args.num_val_waveforms=9",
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
        rank0 = sorted(out_dir.glob("train-0-*.txt"))
        rank1 = sorted(out_dir.glob("train-1-*.txt"))
        assert len(rank0) == len(rank1) == 4
        for record0, record1 in zip(rank0, rank1, strict=True):
            assert all(
                a != b
                for a, b in zip(
                    record0.read_text().split(),
                    record1.read_text().split(),
                    strict=True,
                )
            )
        assert not list(out_dir.glob("val-batch-1-*.txt"))
        for epoch in range(2):
            batches = sorted(out_dir.glob(f"val-batch-0-{epoch}-*.txt"))
            rows = [record.read_text().split() for record in batches]
            assert [int(size) for size, _ in rows] == [4, 4, 1]
            mean = sum(int(size) * float(loss) for size, loss in rows) / 9
            loss0 = (out_dir / f"val-loss-0-{epoch}.txt").read_text()
            loss1 = (out_dir / f"val-loss-1-{epoch}.txt").read_text()
            assert loss0 == loss1
            assert float(loss0) == pytest.approx(mean)
        assert list(out_dir.rglob("*.ckpt"))
        assert list(out_dir.rglob("val-batch.h5"))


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


def test_file_sampler_loads_all_held_out_waveforms():
    signals = torch.arange(12).reshape(3, 2, 2)
    parameters = {"distance": torch.arange(3)}
    data = SimpleNamespace(
        num_train_waveforms=5,
        load_signals=Mock(return_value=(signals, parameters)),
    )
    cross, plus, params = WaveformLoader.get_val_waveforms(data, 0, 2)
    data.load_signals.assert_called_once_with(5, None)
    assert torch.equal(cross, signals[:, 0])
    assert torch.equal(plus, signals[:, 1])
    assert params is parameters


def _ddp_probe():
    from amplfi.train.cli.flow import main
    from amplfi.train.models.flow import FlowModel

    def digest(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()

    transfer = FlowDataset.on_after_batch_transfer
    validation_step = FlowModel.validation_step
    on_validation_end = FlowModel.on_validation_end

    def record(self, batch, dataloader_idx):
        trainer = self.trainer
        if trainer.training:
            split = "train"
            [background] = batch
        else:
            split = "val"
            _, [background] = batch
        raw = digest(background)
        output = transfer(self, batch, dataloader_idx)
        strain, _, parameters, _ = output
        Path(
            f"{split}-{trainer.global_rank}-{trainer.current_epoch}-"
            f"{trainer.global_step}.txt"
        ).write_text(f"{raw} {digest(strain)} {digest(parameters)}")
        return output

    def record_validation_step(self, batch, batch_idx):
        loss = validation_step(self, batch, batch_idx)
        if not self.trainer.sanity_checking:
            Path(
                f"val-batch-{self.global_rank}-{self.current_epoch}-{batch_idx}.txt"
            ).write_text(f"{len(batch[0])} {loss.item()}")
        return loss

    def record_validation_end(self):
        on_validation_end(self)
        if not self.trainer.sanity_checking:
            Path(
                f"val-loss-{self.global_rank}-{self.current_epoch}.txt"
            ).write_text(
                str(self.trainer.callback_metrics["valid_loss"].item())
            )

    FlowDataset.on_after_batch_transfer = record
    FlowModel.validation_step = record_validation_step
    FlowModel.on_validation_end = record_validation_end
    main(sys.argv[1:])


if __name__ == "__main__":
    _ddp_probe()
