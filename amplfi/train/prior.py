from typing import Callable, Optional

import torch
from ml4gw.distributions import UniformChirpDistance


class AmplfiPrior:
    def __init__(
        self,
        priors: dict[str, torch.distributions.Distribution],
        conversion_function: Optional[Callable] = None,
    ):
        """
        A class for sampling parameters from a prior distribution

        Args:
            priors:
                A dictionary of parameter samplers that take an integer N
                and return a tensor of shape (N, ...) representing
                samples from the prior distribution. UniformChirpDistance
                under 'chirp_mass' also supplies 'distance'.
            conversion_function:
                A callable that takes a dictionary of sampled parameters
                and returns a dictionary of waveform generation parameters
        """
        super().__init__()
        self.priors = priors
        self.conversion_function = conversion_function or (lambda x: x)

        chirp_mass = priors.get("chirp_mass")
        self.chirp_distance = (
            chirp_mass
            if isinstance(chirp_mass, UniformChirpDistance)
            else None
        )
        if any(
            isinstance(prior, UniformChirpDistance) and name != "chirp_mass"
            for name, prior in priors.items()
        ):
            raise ValueError("UniformChirpDistance must be under 'chirp_mass'")
        if self.chirp_distance is not None and "distance" in priors:
            raise ValueError(
                "UniformChirpDistance already supplies 'distance'"
            )

    @property
    def parameter_names(self) -> list[str]:
        names = list(self.priors)
        if self.chirp_distance is not None:
            names.append("distance")
        return names

    def __call__(
        self,
        N: int,
        device: str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """
        Generates random samples from the prior

        Args:
            N: Number of samples to generate
            device: Device to place the samples
        """
        # sample parameters from prior
        parameters = {}
        for name, prior in self.priors.items():
            samples = prior.sample((N,)).to(device)
            if prior is self.chirp_distance:
                parameters["chirp_mass"], parameters["distance"] = (
                    samples.unbind(-1)
                )
            else:
                parameters[name] = samples
        # perform any necessary conversions
        # to from sampled parameters to
        # waveform generation parameters
        parameters = self.conversion_function(parameters)
        return parameters

    def log_prob(self, samples: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate the log probability of samples under the prior

        Args:
            samples:
                Dictionary where key is parameter and
                value is tensor of samples
        """

        if self.chirp_distance is not None and not {
            "chirp_mass",
            "distance",
        }.issubset(samples):
            raise ValueError(
                "UniformChirpDistance requires both 'chirp_mass' "
                "and 'distance'"
            )

        names = self.parameter_names
        for name in samples:
            if name not in names:
                raise KeyError(name)

        first = next(iter(samples.values()))
        log_probs = torch.zeros(len(first), device=first.device)
        for param, prior in self.priors.items():
            if prior is self.chirp_distance:
                pairs = torch.stack(
                    (samples["chirp_mass"], samples["distance"]), dim=-1
                )
                log_probs += self._chirp_distance_log_prob(pairs)
            elif param in samples:
                log_probs += prior.log_prob(samples[param]).to(first.device)
        return log_probs

    def _chirp_distance_log_prob(self, pairs: torch.Tensor) -> torch.Tensor:
        mass, distance = pairs.unbind(-1)
        valid = torch.isfinite(mass) & (mass > 0) & torch.isfinite(distance)
        valid &= self.chirp_distance.chirp_mass.support.check(mass)
        log_probs = torch.full_like(mass, -torch.inf)
        log_probs[valid] = self.chirp_distance.log_prob(pairs[valid])
        return log_probs


class ParameterTransformer(torch.nn.Module):
    """
    Helper class for applying preprocessing
    transformations to inference parameters
    """

    def __init__(self, **transforms: Callable):
        super().__init__()
        self.transforms = transforms

    def forward(
        self,
        parameters: dict[str, torch.Tensor],
    ):
        # transform parameters
        transformed = {k: v(parameters[k]) for k, v in self.transforms.items()}
        # update parameter dict
        parameters.update(transformed)
        return parameters
