import random
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

from .sampler import WaveformSampler


def _read_waveforms(file, selection, parameter_names):
    signals = torch.as_tensor(file["signals"][selection], dtype=torch.float32)
    cross, plus = signals.unbind(dim=1)
    parameters = {
        name: torch.as_tensor(file[name][selection], dtype=torch.float32)
        for name in parameter_names
    }
    return cross, plus, parameters


class _WaveformDataset(Dataset):
    def __init__(self, waveform_file, parameter_names, num_waveforms):
        self.waveform_file = waveform_file
        self.parameter_names = parameter_names
        self.num_waveforms = num_waveforms
        self._file = None

    def __len__(self):
        return self.num_waveforms

    def __getitem__(self, index):
        cross, plus, parameters = self.__getitems__([index])
        return cross[0], plus[0], {k: v[0] for k, v in parameters.items()}

    def __getitems__(self, indices):
        indices = sorted(indices)
        if indices[0] < 0 or indices[-1] >= self.num_waveforms:
            raise IndexError("Waveform index outside the training split")
        if get_worker_info() is None:
            with h5py.File(self.waveform_file, "r") as file:
                return _read_waveforms(file, indices, self.parameter_names)
        if self._file is None:
            self._file = h5py.File(self.waveform_file, "r")
        return _read_waveforms(self._file, indices, self.parameter_names)


class _RandomWaveformSampler(Sampler):
    def __init__(self, num_waveforms, batch_size, batches_per_epoch):
        self.indices = range(num_waveforms)
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            yield from random.sample(self.indices, self.batch_size)

    def __len__(self):
        return self.batch_size * self.batches_per_epoch


def _already_batched(batch):
    return batch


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

    def train_dataloader(
        self, batch_size, batches_per_epoch, num_workers, pin_memory
    ):
        if self.num_train_waveforms < batch_size:
            raise ValueError(
                f"Waveform bank has {self.num_train_waveforms} training "
                f"waveforms, fewer than batch_size={batch_size}"
            )
        dataset = _WaveformDataset(
            self.waveform_file,
            self.parameter_names,
            self.num_train_waveforms,
        )
        return DataLoader(
            dataset,
            sampler=_RandomWaveformSampler(
                len(dataset), batch_size, batches_per_epoch
            ),
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_already_batched,
        )
