from pathlib import Path

import h5py
import numpy as np
import torch
from ml4gw.waveforms.generator import TimeDomainCBCWaveformGenerator
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .sampler import WaveformSampler


def _read_waveforms(file, selection, parameter_names):
    cross = torch.from_numpy(file["waveforms/cross"][selection])
    plus = torch.from_numpy(file["waveforms/plus"][selection])
    parameters = {
        name: torch.as_tensor(
            file[f"parameters/{name}"][selection], dtype=torch.float32
        )
        for name in parameter_names
    }
    return cross, plus, parameters


class _StoredCBCWaveformConverter(TimeDomainCBCWaveformGenerator):
    def generate_conditioned_fd_waveform(self, **parameters):
        return parameters["cross"], parameters["plus"]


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
            HDF5 file with complex `waveforms/cross` and `waveforms/plus`
            of shape (N, len(frequency)), a one-sided `frequency` grid in
            Hz, and `parameters/<name>` arrays of shape (N,).
            The file must have `f_min`, `f_max`, `f_ref`, `duration`,
            and `delta_f` attributes. Masses used for tapering are in
            solar masses.
        val_frac:
            Fraction of waveforms to use for validation
        chunk_size:
            Number of consecutive training waveforms read together from disk.
        chunks_per_epoch:
            Number of random chunks available per rank each epoch.
        right_pad:
            Time in seconds from coalescence to the right edge of the
            whitened window, as in CBCGenerator.
    Notes:
        Stored spectra use the generator's Fourier normalization with
        coalescence at time zero. Any frequency-domain taper must already
        be present in the file; bins outside the stored grid are zero-filled.
        The converted waveforms have (kernel_length + fduration) *
        sample_rate samples. Waveform rows are not read at instantiation.
    """

    def __init__(
        self,
        *args,
        waveform_file: Path,
        val_frac: float,
        chunk_size: int,
        chunks_per_epoch: int,
        right_pad: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.val_frac = val_frac
        self.waveform_file = waveform_file
        self.chunk_size = chunk_size
        self.chunks_per_epoch = chunks_per_epoch
        self.right_pad = right_pad
        self.parameter_names = [
            name
            for name in self.inference_params
            if name not in ("dec", "psi", "phi")
        ]
        self.waveform_parameter_names = list(
            dict.fromkeys([*self.parameter_names, "mass_1", "mass_2"])
        )

        with h5py.File(waveform_file) as f:
            try:
                f_min, f_max, f_ref, source_duration, self.delta_f = (
                    float(f.attrs[name])
                    for name in (
                        "f_min",
                        "f_max",
                        "f_ref",
                        "duration",
                        "delta_f",
                    )
                )
                frequency = f["frequency"]
                cross, plus = f["waveforms/cross"], f["waveforms/plus"]
                if not isinstance(frequency, h5py.Dataset):
                    raise ValueError("frequency must be a dataset")
                frequency = np.asarray(frequency, dtype=float)
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(
                    f"{waveform_file}: missing or invalid waveform metadata "
                    f"or dataset: {e}"
                ) from e
            self._validate_frequency(
                frequency, f_min, f_max, f_ref, source_duration
            )

            if (
                not isinstance(cross, h5py.Dataset)
                or not isinstance(plus, h5py.Dataset)
                or cross.ndim != 2
                or cross.shape[1] != len(frequency)
                or cross.shape != plus.shape
                or cross.dtype.kind != "c"
                or plus.dtype.kind != "c"
            ):
                raise ValueError(
                    f"{waveform_file}: waveforms/cross and waveforms/plus "
                    "must be complex datasets of matching shape "
                    f"(N, {len(frequency)})"
                )
            self.num_waveforms = cross.shape[0]
            for name in self.waveform_parameter_names:
                path = f"parameters/{name}"
                dataset = f.get(path)
                if not isinstance(dataset, h5py.Dataset) or dataset.shape != (
                    self.num_waveforms,
                ):
                    raise ValueError(
                        f"{waveform_file}: expected dataset {path!r} "
                        f"with shape ({self.num_waveforms},)"
                    )

        if not 0 < chunk_size <= self.num_train_waveforms:
            raise ValueError(
                f"chunk_size must be between 1 and {self.num_train_waveforms} "
                f"(the number of training waveforms), got {chunk_size}"
            )
        if chunks_per_epoch <= 0:
            raise ValueError("chunks_per_epoch must be positive")

        pad = right_pad + self.fduration / 2
        if not 0 <= pad < min(source_duration, self.duration):
            raise ValueError(
                f"{waveform_file}: right_pad + fduration / 2 must place "
                "coalescence inside both the stored and injection windows"
            )
        self.conditioner = _StoredCBCWaveformConverter(
            approximant=None,
            sample_rate=self.sample_rate,
            duration=self.duration,
            f_min=f_min,
            f_ref=f_ref,
            right_pad=pad,
        )

    def _validate_frequency(self, frequency, f_min, f_max, f_ref, duration):
        if (
            not np.isfinite(
                [f_min, f_max, f_ref, duration, self.delta_f]
            ).all()
            or not 0 < f_min < f_max <= self.sample_rate / 2
            or f_ref < 0
            or duration <= 0
            or self.delta_f <= 0
        ):
            raise ValueError(
                f"{self.waveform_file}: require 0 < f_min < f_max <= "
                f"Nyquist ({self.sample_rate / 2} Hz), nonnegative f_ref, "
                "and positive duration and delta_f"
            )
        samples = duration * self.sample_rate
        n_samples = round(samples)
        if (
            not np.isclose(duration * self.delta_f, 1)
            or not np.isclose(samples, n_samples, rtol=0, atol=1e-5)
            or n_samples < 2
            or n_samples % 2
        ):
            raise ValueError(
                f"{self.waveform_file}: duration must equal 1 / delta_f "
                "and give an even sample count at the configured sample_rate"
            )
        if (
            frequency.ndim != 1
            or len(frequency) < 2
            or not np.isfinite(frequency).all()
            or frequency[0] < 0
            or frequency[0] >= f_min + self.delta_f
        ):
            raise ValueError(
                f"{self.waveform_file}: expected a one-sided frequency grid "
                "starting at or below the first bin at f_min"
            )
        first_bin = round(frequency[0] / self.delta_f)
        end_bin = first_bin + len(frequency)
        expected = np.arange(first_bin, end_bin) * self.delta_f
        last_bin_matches = 0 <= f_max - expected[
            -1
        ] < self.delta_f or np.isclose(f_max, expected[-1], rtol=1e-7)
        if (
            end_bin > n_samples // 2 + 1
            or not np.allclose(frequency, expected, rtol=1e-7)
            or not last_bin_matches
        ):
            raise ValueError(
                f"{self.waveform_file}: frequency must follow the delta_f "
                "grid and end at the last bin at or below f_max"
            )
        self.first_bin = first_bin
        self.num_fft_bins = n_samples // 2 + 1

    def to_time_domain(self, cross, plus, parameters):
        if not len(cross):
            empty = cross.real.new_empty((0, self.conditioner.size))
            return empty.float(), empty.float()
        shift = round(self.conditioner.right_pad * self.sample_rate)
        bins = torch.arange(
            self.first_bin,
            self.first_bin + cross.shape[-1],
            device=cross.device,
        )
        delta_f = torch.tensor(
            self.delta_f, dtype=torch.float32, device=cross.device
        )
        phase = torch.exp(
            1j * 2 * torch.pi * delta_f * (shift / self.sample_rate) * bins
        )
        end_bin = self.first_bin + cross.shape[-1]
        pad = (self.first_bin, self.num_fft_bins - end_bin)

        def prepare(spectrum):
            spectrum = torch.nn.functional.pad(
                spectrum * phase.to(spectrum.dtype), pad
            )
            spectrum[..., -1] = 0
            return spectrum

        hc, hp = self.conditioner.to(cross.device)(
            cross=prepare(cross),
            plus=prepare(plus),
            mass_1=parameters["mass_1"],
            mass_2=parameters["mass_2"],
        )
        return hc.float(), hp.float()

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
            cross, plus, parameters = _read_waveforms(
                f,
                slice(self.num_train_waveforms, None),
                self.waveform_parameter_names,
            )
        cross, plus = self.to_time_domain(cross, plus, parameters)
        return (
            cross,
            plus,
            {name: parameters[name] for name in self.parameter_names},
        )

    def get_fit_parameters(self):
        with h5py.File(self.waveform_file, "r") as f:
            return {
                name: torch.as_tensor(
                    f[f"parameters/{name}"][: self.num_train_waveforms],
                    dtype=torch.float32,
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
            self.waveform_parameter_names,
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
