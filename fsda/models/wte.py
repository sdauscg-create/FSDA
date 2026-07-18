import torch
import torch.nn as nn

try:
    from pytorch_wavelets import DWTForward, DWTInverse
except ImportError:
    DWTForward = None
    DWTInverse = None


class WaveletTransformEnhancement(nn.Module):

    def __init__(
        self,
        wavelet='db4',
        level=1,
        mode='symmetric',
        alpha_min=0.0,
        alpha_max=0.5,
        max_iters=40000,
        ramp_iters=None,
    ):
        super().__init__()
        if DWTForward is None or DWTInverse is None:
            raise ImportError(
                'pytorch-wavelets is required for '
                'WaveletTransformEnhancement.')
        if level != 1:
            raise ValueError('FSDA currently supports one DWT level.')
        if max_iters < 2:
            raise ValueError('max_iters must be at least 2.')
        if ramp_iters is None:
            ramp_iters = max_iters
        if ramp_iters < 2 or ramp_iters > max_iters:
            raise ValueError(
                'ramp_iters must be between 2 and max_iters.')
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.max_iters = int(max_iters)
        self.ramp_iters = int(ramp_iters)
        self.dwt = DWTForward(J=level, wave=wavelet, mode=mode)
        self.iwt = DWTInverse(wave=wavelet, mode=mode)

    def alpha_at(self, iteration):
        if isinstance(iteration, torch.Tensor):
            iteration = int(iteration.item())
        progress = min(max(int(iteration), 0), self.ramp_iters - 1)
        progress = progress / float(self.ramp_iters - 1)
        return self.alpha_min + (
            self.alpha_max - self.alpha_min) * progress

    def decompose(self, image):
        return self.dwt(image)

    def reconstruct(self, low, high):
        return self.iwt((low, high))

    def mix_coefficients(self, source, target, alpha):
        source_low, source_high = self.decompose(source)
        target_low, _ = self.decompose(target)
        enhanced_low = (
            (1.0 - alpha) * source_low + alpha * target_low)
        return enhanced_low, source_high

    def forward(
        self,
        source,
        target,
        iteration,
        source_valid_mask=None,
    ):
        if source.shape != target.shape:
            raise ValueError(
                f'Source and target shapes differ: '
                f'{source.shape} vs {target.shape}.')
        height, width = source.shape[-2:]
        alpha = self.alpha_at(iteration)
        enhanced_low, source_high = self.mix_coefficients(
            source, target, alpha)
        enhanced = self.reconstruct(enhanced_low, source_high)
        enhanced = enhanced[..., :height, :width].clamp_(0.0, 1.0)
        if source_valid_mask is not None:
            enhanced = enhanced * source_valid_mask.to(enhanced.dtype)
        return enhanced, alpha
