from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .sampler import WaveformSampler


def _read_waveforms(file, selection, parameter_names):
    signals = torch.as_tensor(file["signals"][selection], dtype=torch.float32)
    cross, plus = signals.unbind(dim=1)
    parameters = {
        name: torch.as_tensor(file[name][selection], dtype=torch.float32)
        for name in parameter_names
    }
    return cross, plus, parameters


class Hdf5WaveformLoader(IterableDataset):
    """Read random contiguous chunks from the training prefix of the bank.
    The implementation is taken from
    https://github.com/ML4GW/aframe/blob/main/projects/train/train/data/waveforms/loader.py
    """

    def __init__(
        self,
        waveform_file,
        parameter_names,
        num_waveforms,
        chunk_size,
        chunks_per_epoch,
    ):
        self.waveform_file = waveform_file
        self.parameter_names = parameter_names
        self.num_waveforms = num_waveforms
        self.chunk_size = chunk_size
        self.chunks_per_epoch = chunks_per_epoch

    def __len__(self):
        return self.chunks_per_epoch

    def __iter__(self):
        num_chunks = self.chunks_per_epoch
        worker = get_worker_info()
        if worker is not None:
            num_chunks, remainder = divmod(num_chunks, worker.num_workers)
            num_chunks += worker.id < remainder
        if not num_chunks:
            return

        max_start = self.num_waveforms - self.chunk_size
        with h5py.File(self.waveform_file, "r") as file:
            for _ in range(num_chunks):
                start = np.random.randint(max_start + 1)
                selection = slice(start, start + self.chunk_size)
                yield _read_waveforms(file, selection, self.parameter_names)


class ChunkedWaveformDataset(IterableDataset):
    """Sample multiple training batches from each loaded waveform chunk."""

    def __init__(
        self, chunk_it, batch_size, batches_per_chunk, batches_per_epoch
    ):
        self.chunk_it = chunk_it
        self.batch_size = batch_size
        self.batches_per_chunk = batches_per_chunk
        self.batches_per_epoch = batches_per_epoch

    def __len__(self):
        return min(
            len(self.chunk_it) * self.batches_per_chunk, self.batches_per_epoch
        )

    def __iter__(self):
        remaining = len(self)
        if not remaining:
            return
        for cross, plus, parameters in self.chunk_it:
            for _ in range(min(self.batches_per_chunk, remaining)):
                idx = torch.randperm(len(cross))[: self.batch_size]
                yield (
                    cross[idx],
                    plus[idx],
                    {name: values[idx] for name, values in parameters.items()},
                )
                remaining -= 1
            if not remaining:
                break


class WaveformLoader(WaveformSampler):
    """
    Read waveforms from disk for training and validation.

    Args:
        waveform_file:
            HDF5 file with a `signals` dataset shaped (N, 2, samples)
            in cross, plus order and one (N,) dataset per intrinsic
            inference parameter.
        val_frac:
            Fraction of waveforms to use for validation
        chunk_size:
            Number of consecutive training waveforms read together from disk.
        chunks_per_epoch:
            Number of random chunks available per rank each epoch.
    Notes:
        Each polarization must be (kernel_length + fduration) * sample_rate.
        The waveforms all only loaded when calling the dataloader and not
        during instantiation.
    """

    def __init__(
        self,
        *args,
        waveform_file: Path,
        val_frac: float,
        chunk_size: int,
        chunks_per_epoch: int,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.val_frac = val_frac
        self.waveform_file = waveform_file
        self.chunk_size = chunk_size
        self.chunks_per_epoch = chunks_per_epoch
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

        if not 0 < chunk_size <= self.num_train_waveforms:
            raise ValueError(
                f"chunk_size must be between 1 and {self.num_train_waveforms} "
                f"(the number of training waveforms), got {chunk_size}"
            )
        if chunks_per_epoch <= 0:
            raise ValueError("chunks_per_epoch must be positive")

    @property
    def num_val_waveforms(self):
        """Number of validation waveforms loaded on each device"""
        return int(self.val_frac * self.num_waveforms)

    @property
    def num_train_waveforms(self):
        """Total number of training waveforms"""
        return self.num_waveforms - self.num_val_waveforms

    def get_val_waveforms(self):
        """Return all validation waveforms. This call gives
        an OOM is the dataset is too large for CPU memory.
        """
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
        if self.chunk_size < batch_size:
            raise ValueError(
                f"chunk_size={self.chunk_size} must be at least "
                f"batch_size={batch_size}"
            )
        dataset = Hdf5WaveformLoader(
            self.waveform_file,
            self.parameter_names,
            self.num_train_waveforms,
            self.chunk_size,
            self.chunks_per_epoch,
        )
        chunk_loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        batches_per_chunk = batches_per_epoch // self.chunks_per_epoch + 1
        return ChunkedWaveformDataset(
            chunk_loader, batch_size, batches_per_chunk, batches_per_epoch
        )
