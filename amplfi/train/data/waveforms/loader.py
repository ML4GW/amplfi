import random
from itertools import islice
from pathlib import Path

import h5py
import torch
from ml4gw.dataloading import InMemoryDataset
from torch.utils.data import IterableDataset, get_worker_info

from .sampler import WaveformSampler


def _read_waveforms(file, selection, parameter_names):
    signals = torch.as_tensor(file["signals"][selection], dtype=torch.float32)
    cross, plus = signals.unbind(dim=1)
    parameters = {
        name: torch.as_tensor(file[name][selection], dtype=torch.float32)
        for name in parameter_names
    }
    return cross, plus, parameters


class FileWaveformTrainingDataset(IterableDataset):
    def __init__(
        self, background, waveform_file, parameter_names, num_waveforms
    ):
        self.background = background
        self.waveform_file = waveform_file
        self.parameter_names = parameter_names
        self.num_waveforms = num_waveforms

    def __len__(self):
        return len(self.background)

    def __iter__(self):
        background = iter(self.background)
        worker = get_worker_info()
        # Unlike the HDF5 background loader, InMemoryDataset isn't sharded.
        if worker is not None and isinstance(self.background, InMemoryDataset):
            batches, remainder = divmod(len(self), worker.num_workers)
            background = islice(background, batches + (worker.id < remainder))

        with h5py.File(self.waveform_file, "r") as file:
            for batch in background:
                indices = sorted(
                    random.sample(range(self.num_waveforms), len(batch))
                )
                yield (
                    batch,
                    _read_waveforms(file, indices, self.parameter_names),
                )


class WaveformLoader(WaveformSampler):
    """
    Read random batches from the training prefix of an HDF5 waveform bank.
    The remaining waveforms at the end of the file are used for validation.

    Args:
        waveform_file:
            HDF5 file with a `signals` dataset shaped (N, 2, samples)
            in cross, plus order and one (N,) dataset per intrinsic
            inference parameter. Each polarization must contain
            int((kernel_length + fduration) * sample_rate) samples.
        val_frac:
            Fraction of waveforms to use for validation
    """

    def __init__(
        self,
        *args,
        waveform_file: Path,
        val_frac: float,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.val_frac = val_frac
        self.waveform_file = waveform_file
        self.parameter_names = [
            name
            for name in self.inference_params
            if name not in ("dec", "psi", "phi")
        ]

        with h5py.File(waveform_file) as f:
            shape = f["signals"].shape
            size = int(self.duration * self.sample_rate)
            if len(shape) != 3 or shape[1:] != (2, size):
                raise ValueError(
                    f"{waveform_file}: expected signals of shape "
                    f"(N, 2, {size}) for injection (cross, plus), got {shape}"
                )
            self.num_waveforms = shape[0]
            for name in self.parameter_names:
                if name not in f or f[name].shape != (self.num_waveforms,):
                    raise ValueError(
                        f"{waveform_file}: expected parameter {name!r} "
                        f"with shape ({self.num_waveforms},)"
                    )

    @property
    def num_val_waveforms(self):
        """Number of validation waveforms loaded on each device"""
        return int(self.val_frac * self.num_waveforms)

    @property
    def num_train_waveforms(self):
        """Total number of training waveforms"""
        return self.num_waveforms - self.num_val_waveforms

    def get_val_waveforms(self):
        """Return the same held-out validation waveforms on every rank."""
        with h5py.File(self.waveform_file, "r") as f:
            return _read_waveforms(
                f, slice(self.num_train_waveforms, None), self.parameter_names
            )

    def get_fit_parameters(self):
        with h5py.File(self.waveform_file, "r") as f:
            return {
                name: torch.as_tensor(
                    f[name][: self.num_train_waveforms], dtype=torch.float32
                )
                for name in self.parameter_names
            }

    def training_dataset(self, background):
        if self.num_train_waveforms < background.batch_size:
            raise ValueError(
                f"Waveform bank has {self.num_train_waveforms} training "
                f"waveforms, fewer than batch_size={background.batch_size}"
            )
        return FileWaveformTrainingDataset(
            background,
            self.waveform_file,
            self.parameter_names,
            self.num_train_waveforms,
        )
