"""Train a compact Quant GAN-inspired temporal convolutional model on CPU."""

import numpy as np
import pandas as pd


class QuantGAN:
    """Learn joint log-return sequences on a fixed regular sampling grid."""

    def __init__(self, *, window: int = 24, channels: int = 24, noise: int = 8):
        if window < 4 or min(channels, noise) < 1:
            raise ValueError("Require a window of at least four and positive model dimensions")
        self.window = window
        self.channels = channels
        self.noise = noise
        self._generator = None

    def fit(
        self, returns: pd.DataFrame, *, dt_years: float, epochs: int = 20,
        batch_size: int = 32, seed: int = 42,
    ) -> "QuantGAN":
        """Fit on ordered, regularly sampled, decimal log returns using PyTorch CPU."""
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ImportError("Install the optional 'gan' extra to train QuantGAN") from exc

        values = returns.to_numpy(dtype=float)
        if (
            len(returns) < 2 * self.window or not len(returns.columns)
            or not returns.columns.is_unique or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing or not np.isfinite(values).all()
            or not np.isfinite(dt_years) or dt_years <= 0 or min(epochs, batch_size) < 1
        ):
            raise ValueError("Require ordered finite log returns, two windows, and positive training settings")
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        if (scale <= 1e-12).any():
            raise ValueError("Each GAN training series must have nonzero return variance")
        standardized = (values - mean) / scale
        rng = np.random.default_rng(seed)

        class CausalLayer(nn.Module):
            def __init__(self, input_size, output_size, dilation):
                super().__init__()
                self.padding = 2 * dilation
                self.conv = nn.Conv1d(input_size, output_size, 3, dilation=dilation)

            def forward(self, x):
                return self.conv(nn.functional.pad(x, (self.padding, 0)))

        def network(input_size, output_size):
            layers = []
            for dilation in (1, 2, 4, 8):
                layers.extend([CausalLayer(input_size, self.channels, dilation), nn.LeakyReLU(0.2)])
                input_size = self.channels
            return nn.Sequential(*layers, nn.Conv1d(self.channels, output_size, 1))

        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.manual_seed(seed)
            generator = network(self.noise, values.shape[1]).cpu()
            critic = network(values.shape[1], 1).cpu()
            generator_optimizer = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.9))
            critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.001, betas=(0.5, 0.9))
            loss = nn.BCEWithLogitsLoss()
            burn = 30  # Sum of the left padding of the four causal filters.
            offsets = np.arange(self.window)
            starts = np.arange(len(values) - self.window + 1)
            for _ in range(epochs):
                shuffled = rng.permutation(starts)
                for start in range(0, len(shuffled), batch_size):
                    indices = shuffled[start:start + batch_size]
                    windows = standardized[indices[:, None] + offsets]
                    real = torch.as_tensor(windows, dtype=torch.float32).transpose(1, 2)
                    noise = torch.randn(len(indices), self.noise, self.window + burn)
                    fake = generator(noise)[..., burn:]
                    critic_optimizer.zero_grad()
                    real_logits = critic(real).mean(dim=-1)
                    fake_logits = critic(fake.detach()).mean(dim=-1)
                    (loss(real_logits, torch.ones_like(real_logits)) +
                     loss(fake_logits, torch.zeros_like(fake_logits))).backward()
                    critic_optimizer.step()

                    generator_optimizer.zero_grad()
                    logits = critic(fake).mean(dim=-1)
                    loss(logits, torch.ones_like(logits)).backward()
                    generator_optimizer.step()

        self.columns = tuple(returns.columns)
        self.dt_years = dt_years
        self.mean = mean
        self.scale = scale
        self.correlation = standardized.T @ standardized / len(values)
        self._burn = burn
        self._generator = generator.eval()
        return self

    def sample(self, count: int, steps: int, seed: int = 42) -> np.ndarray:
        """Return generated log returns in (scenario, step, asset) order."""
        if self._generator is None:
            raise ValueError("Fit QuantGAN before sampling")
        if min(count, steps) < 1:
            raise ValueError("Require positive scenario and step counts")

        import torch

        rng = torch.Generator(device="cpu").manual_seed(seed)
        samples = []
        with torch.no_grad():
            for start in range(0, count, 256):
                size = min(count - start, 256)
                noise = torch.randn(size, self.noise, steps + self._burn, generator=rng)
                generated = self._generator(noise)[..., self._burn:].transpose(1, 2).numpy()
                samples.append(generated * self.scale + self.mean)
        return np.concatenate(samples)
