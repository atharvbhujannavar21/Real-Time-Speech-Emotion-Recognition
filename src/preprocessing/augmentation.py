"""
Data augmentation for SER: SpecAugment and other techniques
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, List


class SpecAugment(nn.Module):
    """
    SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition
    https://arxiv.org/abs/1904.08779
    """
    
    def __init__(
        self,
        freq_mask_param: int = 27,
        time_mask_param: int = 100,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        p: float = 0.5
    ):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.p = p
    
    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Apply SpecAugment to spectrogram
        Args:
            spectrogram: (batch, channels, freq, time) or (freq, time)
        """
        if not self.training or np.random.rand() > self.p:
            return spectrogram
        
        # Handle different input shapes
        if len(spectrogram.shape) == 2:
            spec = spectrogram.clone()
            batch_dim = False
        else:
            spec = spectrogram.clone()
            batch_dim = True
        
        # Apply frequency masking
        for _ in range(self.num_freq_masks):
            spec = self._apply_freq_mask(spec, batch_dim)
        
        # Apply time masking
        for _ in range(self.num_time_masks):
            spec = self._apply_time_mask(spec, batch_dim)
        
        return spec
    
    def _apply_freq_mask(self, spec: torch.Tensor, batch_dim: bool) -> torch.Tensor:
        """Apply frequency masking"""
        if batch_dim:
            freq_dim = spec.shape[-2]
            time_dim = spec.shape[-1]
        else:
            freq_dim = spec.shape[0]
            time_dim = spec.shape[1]
        
        f = np.random.randint(0, self.freq_mask_param)
        f0 = np.random.randint(0, max(1, freq_dim - f))
        
        if batch_dim:
            spec[..., f0:f0+f, :] = 0
        else:
            spec[f0:f0+f, :] = 0
        
        return spec
    
    def _apply_time_mask(self, spec: torch.Tensor, batch_dim: bool) -> torch.Tensor:
        """Apply time masking"""
        if batch_dim:
            freq_dim = spec.shape[-2]
            time_dim = spec.shape[-1]
        else:
            freq_dim = spec.shape[0]
            time_dim = spec.shape[1]
        
        t = np.random.randint(0, self.time_mask_param)
        t0 = np.random.randint(0, max(1, time_dim - t))
        
        if batch_dim:
            spec[..., :, t0:t0+t] = 0
        else:
            spec[:, t0:t0+t] = 0
        
        return spec


class TimeStretch(nn.Module):
    """Time stretching augmentation"""
    
    def __init__(self, rate_range: Tuple[float, float] = (0.8, 1.2), p: float = 0.5, sample_rate: int = 16000):
        super().__init__()
        self.rate_range = rate_range
        self.p = p
        self.sample_rate = sample_rate
    
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply time stretching"""
        if not self.training or np.random.rand() > self.p:
            return audio
        
        rate = np.random.uniform(*self.rate_range)
        
        # Convert to numpy for librosa
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Apply time stretching
        import librosa
        stretched = librosa.effects.time_stretch(audio_np, rate=rate)
        
        # Pad or truncate to original length
        if len(stretched) < len(audio_np):
            stretched = np.pad(stretched, (0, len(audio_np) - len(stretched)))
        else:
            stretched = stretched[:len(audio_np)]
        
        return torch.FloatTensor(stretched) if isinstance(audio, torch.Tensor) else stretched


class PitchShift(nn.Module):
    """Pitch shifting augmentation"""
    
    def __init__(self, n_steps_range: Tuple[int, int] = (-2, 2), p: float = 0.5, sample_rate: int = 16000):
        super().__init__()
        self.n_steps_range = n_steps_range
        self.p = p
        self.sample_rate = sample_rate
    
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply pitch shifting"""
        if not self.training or np.random.rand() > self.p:
            return audio
        
        n_steps = np.random.randint(*self.n_steps_range)
        
        # Convert to numpy for librosa
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Apply pitch shifting
        import librosa
        shifted = librosa.effects.pitch_shift(audio_np, sr=self.sample_rate, n_steps=n_steps)
        
        return torch.FloatTensor(shifted) if isinstance(audio, torch.Tensor) else shifted


class VolumeAugment(nn.Module):
    """Volume/gain augmentation"""
    
    def __init__(self, gain_range: Tuple[float, float] = (0.5, 1.5), p: float = 0.5):
        super().__init__()
        self.gain_range = gain_range
        self.p = p
    
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply volume augmentation"""
        if not self.training or np.random.rand() > self.p:
            return audio
        
        gain = np.random.uniform(*self.gain_range)
        augmented = audio * gain
        
        # Clip to valid range
        augmented = torch.clamp(augmented, -1.0, 1.0)
        
        return augmented

