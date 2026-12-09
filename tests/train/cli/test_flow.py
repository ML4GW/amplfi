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
                "--trainer.num_sanity_val_steps=0",
                "--data.init_args.max_num_workers=1",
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
        for rank in range(2):
            for split in ("train", "val"):
                records = sorted(out_dir.glob(f"{split}-{rank}-*.txt"))
                assert len(records) == (4 if split == "train" else 2)
                for record in records:
                    other = record.with_name(
                        record.name.replace(f"-{rank}-", f"-{1 - rank}-", 1)
                    )
                    values = record.read_text().split()
                    other_values = other.read_text().split()
                    if split == "val":
                        assert values == other_values
                    else:
                        assert all(
                            a != b
                            for a, b in zip(values, other_values, strict=True)
                        )
        assert (out_dir / "val-0-0-2.txt").read_text() != (
            out_dir / "val-0-1-4.txt"
        ).read_text()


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


def test_single_device_validation_uses_original_rng():
    data = SimpleNamespace(
        trainer=SimpleNamespace(world_size=1),
        inject=lambda *args: torch.rand(4),
    )
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator().manual_seed(42)
        torch.set_rng_state(generator.get_state())
        expected = data.inject(None, None, None, None)
        expected_state = torch.get_rng_state()
        torch.set_rng_state(generator.get_state())
        actual = FlowDataset._inject_validation(data, None, None, None, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), expected_state)


def _ddp_probe():
    from amplfi.train.cli.flow import main

    def digest(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()

    transfer = FlowDataset.on_after_batch_transfer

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

    FlowDataset.on_after_batch_transfer = record
    main(sys.argv[1:])


if __name__ == "__main__":
    _ddp_probe()
