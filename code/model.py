from __future__ import annotations
import math
from typing import Dict, Optional, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def linear_beta_schedule(
    timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2
) -> Tensor:
   
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    return torch.linspace(float(beta_start), float(beta_end), int(timesteps))


def _extract(values: Tensor, t: Tensor, shape: Tuple[int, ...]) -> Tensor:
    
    out = values.to(t.device).gather(0, t.long())
    return out.reshape(t.shape[0], *([1] * (len(shape) - 1)))


class SinusoidalEmbedding(nn.Module):
   
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        if half < 1:
            return t.float().unsqueeze(-1)
        scale = math.log(10000.0) / max(half - 1, 1)
        frequencies = torch.exp(
            -scale * torch.arange(half, device=t.device, dtype=torch.float32)
        )
        angles = t.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class TemporalResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        groups = 8 if hidden_dim % 8 == 0 else 1
        self.norm1 = nn.GroupNorm(groups, hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, hidden_dim)
        self.cond_proj = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.norm2 = nn.GroupNorm(groups, hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor, cond: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(time_emb).unsqueeze(-1) + self.cond_proj(cond)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


class UTSDBackbone(nn.Module):

    def __init__(
        self,
        channels: int,
        hidden_dim: int = 64,
        time_dim: int = 64,
        num_residual_blocks: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = int(channels)
        self.time_embedding = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # The denoiser sees both the noisy residual and the AFE prior.
        self.input_proj = nn.Conv1d(2 * channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                TemporalResidualBlock(hidden_dim, time_dim, dropout=dropout)
                for _ in range(max(1, int(num_residual_blocks)))
            ]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8 if hidden_dim % 8 == 0 else 1, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, channels, kernel_size=1),
        )

    def forward(self, x: Tensor, t: Tensor, condition: Tensor) -> Tensor:
        if x.ndim != 3 or condition.shape != x.shape:
            raise ValueError("x and condition must both have shape [B, L, C]")
        h = torch.cat([x, condition], dim=-1).transpose(1, 2)
        h = self.input_proj(h)
        time_emb = self.time_embedding(t)
        cond = self.input_proj(
            torch.cat([torch.zeros_like(condition), condition], dim=-1).transpose(1, 2)
        )
        for block in self.blocks:
            h = block(h, time_emb, cond)
        return self.output(h).transpose(1, 2)


class AFE(nn.Module):

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        channels: int,
        patch_size: int = 6,
        stride: int = 3,
        embedding_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.channels = int(channels)
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.embedding_dim = int(embedding_dim)
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be positive")

        self.num_patches = max(
            1, (max(self.context_length, self.patch_size) - patch_size) // stride + 1
        )
        self.patch_embed = nn.Linear(patch_size, embedding_dim)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(embedding_dim, embedding_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(embedding_dim, embedding_dim, kernel_size=3, padding=1),
        )
        self.channel_attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.patch_attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.channel_norm = nn.LayerNorm(embedding_dim)
        self.patch_norm = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(self.num_patches * embedding_dim, prediction_length)

    def _patchify(self, x: Tensor) -> Tensor:
        # [B, N, C] -> [B, channels, patches, patch_size].  Padding allows
        # short smoke-test windows while keeping the learned head fixed.
        if x.shape[1] < self.patch_size:
            x = F.pad(x, (0, 0, 0, self.patch_size - x.shape[1]))
        patches = x.unfold(1, self.patch_size, self.stride)
        if patches.shape[1] < self.num_patches:
            missing = self.num_patches - patches.shape[1]
            pad = patches[:, -1:, ...].expand(-1, missing, -1, -1)
            patches = torch.cat([patches, pad], dim=1)
        elif patches.shape[1] > self.num_patches:
            patches = patches[:, : self.num_patches]
        return patches.permute(0, 2, 1, 3).contiguous()

    def forward(self, history: Tensor) -> Tensor:
        if history.ndim != 3 or history.shape[-1] != self.channels:
            raise ValueError(
                f"history must have shape [B, N, {self.channels}], got {tuple(history.shape)}"
            )
        loc = history.mean(dim=1, keepdim=True)
        scale = history.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        normalized = (history - loc) / scale
        patches = self._patchify(normalized)  # [B, C, O, patch]
        bsz, channels, num_patches, _ = patches.shape
        z = self.patch_embed(patches)

        # Temporal convolution over patch positions for each channel.
        z_conv = z.reshape(bsz * channels, num_patches, self.embedding_dim)
        z_conv = self.temporal_conv(z_conv.transpose(1, 2)).transpose(1, 2)
        z = z + z_conv.reshape(bsz, channels, num_patches, self.embedding_dim)

        # Channel-wise attention: one attention problem per patch location.
        channel_tokens = z.permute(0, 2, 1, 3).reshape(
            bsz * num_patches, channels, self.embedding_dim
        )
        channel_out, _ = self.channel_attention(
            channel_tokens, channel_tokens, channel_tokens
        )
        z = self.channel_norm(channel_tokens + channel_out).reshape(
            bsz, num_patches, channels, self.embedding_dim
        ).permute(0, 2, 1, 3)

        # Causal patch attention: one sequence per channel.
        patch_tokens = z.reshape(bsz * channels, num_patches, self.embedding_dim)
        causal_mask = torch.triu(
            torch.ones(num_patches, num_patches, device=history.device, dtype=torch.bool),
            diagonal=1,
        )
        patch_out, _ = self.patch_attention(
            patch_tokens,
            patch_tokens,
            patch_tokens,
            attn_mask=causal_mask,
        )
        z = self.patch_norm(patch_tokens + patch_out).reshape(
            bsz, channels, num_patches, self.embedding_dim
        )

        normalized_mean = self.head(z.reshape(bsz, channels, -1))
        return normalized_mean.transpose(1, 2) * scale[:, :1, :] + loc[:, :1, :]


class DMGPVF(nn.Module):

    def __init__(
        self,
        context_length: int = 24,
        prediction_length: int = 6,
        channels: int = 5,
        patch_size: int = 6,
        stride: int = 3,
        embedding_dim: int = 128,
        num_heads: int = 4,
        hidden_dim: int = 64,
        num_residual_blocks: int = 3,
        diffusion_steps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        dropout: float = 0.1,
        mean_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.channels = int(channels)
        self.diffusion_steps = int(diffusion_steps)
        self.mean_loss_weight = float(mean_loss_weight)
        self.afe = AFE(
            context_length,
            prediction_length,
            channels,
            patch_size,
            stride,
            embedding_dim,
            num_heads,
            dropout,
        )
        self.backbone = UTSDBackbone(
            channels,
            hidden_dim=hidden_dim,
            time_dim=hidden_dim,
            num_residual_blocks=num_residual_blocks,
            dropout=dropout,
        )
        betas = linear_beta_schedule(diffusion_steps, beta_start, beta_end)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", alpha_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1.0 - alpha_bar).sqrt())
        prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        self.register_buffer("alpha_bar_prev", prev)
        posterior_var = betas * (1.0 - prev) / (1.0 - alpha_bar).clamp_min(1e-8)
        self.register_buffer("posterior_variance", posterior_var.clamp_min(1e-20))

    def mean_forecast(self, history: Tensor) -> Tensor:
        return self.afe(history)

    def q_sample(
        self,
        clean_future: Tensor,
        condition: Tensor,
        t: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Paper Eq. (22): add noise around the AFE mean prior."""

        if noise is None:
            noise = torch.randn_like(clean_future)
        if clean_future.shape != condition.shape or clean_future.ndim != 3:
            raise ValueError("clean_future and condition must share [B, M, C] shape")
        c1 = _extract(self.sqrt_alpha_bar, t, clean_future.shape)
        c2 = _extract(self.sqrt_one_minus_alpha_bar, t, clean_future.shape)
        return c1 * clean_future + c2 * condition + c2 * noise

    def _predict_noise(self, noisy: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        # The backbone receives the conditional residual, as in Eq. (27).
        return self.backbone(noisy - condition, t, condition)

    @torch.no_grad()
    def p_sample(
        self,
        noisy: Tensor,
        condition: Tensor,
        t: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """One reverse step, centred on the conditional mean prior."""

        c_t = _extract(self.sqrt_one_minus_alpha_bar, t, noisy.shape)
        sqrt_at = _extract(self.sqrt_alpha_bar, t, noisy.shape)
        eps = self._predict_noise(noisy, condition, t)
        clean = (noisy - c_t * condition - c_t * eps) / sqrt_at.clamp_min(1e-5)

        # Run the usual DDPM posterior on z_t = y_t - c_t * mean, then restore
        # the corresponding mean shift at t-1.
        z_t = noisy - c_t * condition
        beta_t = _extract(self.betas, t, noisy.shape)
        alpha_t = _extract(self.alphas, t, noisy.shape)
        ab_t = _extract(self.alpha_bar, t, noisy.shape)
        ab_prev = _extract(self.alpha_bar_prev, t, noisy.shape)
        coef_clean = beta_t * ab_prev.sqrt() / (1.0 - ab_t).clamp_min(1e-8)
        coef_zt = (1.0 - ab_prev) * alpha_t.sqrt() / (1.0 - ab_t).clamp_min(1e-8)
        mean_z = coef_clean * clean + coef_zt * z_t
        t_is_zero = (t == 0).reshape(-1, *([1] * (noisy.ndim - 1)))
        if noise is None:
            noise = torch.randn_like(noisy)
        variance = _extract(self.posterior_variance, t, noisy.shape).sqrt()
        z_prev = torch.where(t_is_zero, clean, mean_z + variance * noise)
        c_prev = _extract(self.alpha_bar_prev, t, noisy.shape).neg().add(1.0).clamp_min(0).sqrt()
        return z_prev + c_prev * condition

    @torch.no_grad()
    def forecast(self, history: Tensor, num_samples: int = 1) -> Tensor:
        """Generate ``num_samples`` future trajectories: ``[B, S, M, C]``."""

        condition = self.mean_forecast(history)
        batch = history.shape[0]
        condition_rep = condition.repeat_interleave(int(num_samples), dim=0)
        sequence = condition_rep + torch.randn_like(condition_rep)
        for step in reversed(range(self.diffusion_steps)):
            t = torch.full(
                (sequence.shape[0],), step, device=sequence.device, dtype=torch.long
            )
            sequence = self.p_sample(sequence, condition_rep, t)
        return sequence.reshape(batch, int(num_samples), self.prediction_length, self.channels)

    # UTSD names its unconditional generation entry point ``sample``.  Keep
    # the alias here so existing UTSD-oriented notebooks can be reused.
    def sample(self, history: Tensor, num_samples: int = 1) -> Tensor:
        return self.forecast(history, num_samples=num_samples)

    def diffusion_loss(self, history: Tensor, clean_future: Tensor) -> Dict[str, Tensor]:
        """Joint AFE MSE and conditional diffusion noise loss."""

        condition = self.mean_forecast(history)
        t = torch.randint(
            0, self.diffusion_steps, (clean_future.shape[0],), device=clean_future.device
        )
        noise = torch.randn_like(clean_future)
        noisy = self.q_sample(clean_future, condition, t, noise=noise)
        predicted = self._predict_noise(noisy, condition, t)
        diffusion = F.mse_loss(predicted, noise)
        mean = F.mse_loss(condition, clean_future)
        total = diffusion + self.mean_loss_weight * mean
        return {"loss": total, "diffusion_loss": diffusion, "mean_loss": mean, "mean": condition}

    def training_loss(self, history: Tensor, clean_future: Tensor) -> Tensor:
        """Scalar-loss convenience wrapper for ordinary PyTorch loops."""

        return self.diffusion_loss(history, clean_future)["loss"]

    def forward(
        self,
        history: Tensor,
        future: Optional[Tensor] = None,
        num_samples: int = 1,
    ):
        if future is not None:
            return self.diffusion_loss(history, future)
        return self.forecast(history, num_samples=num_samples)


# Explicit aliases make the module convenient for small scripts and notebooks.
DMGPVFModel = DMGPVF
REDMGPVF = DMGPVF


__all__ = [
    "linear_beta_schedule",
    "AFE",
    "UTSDBackbone",
    "DMGPVF",
    "DMGPVFModel",
    "REDMGPVF",
]
