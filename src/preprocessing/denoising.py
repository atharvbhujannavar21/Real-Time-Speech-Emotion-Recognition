"""
Denoising modules: RNNoise and SNR-adaptive filtering
"""
import numpy as np
import torch
import torch.nn as nn
import librosa
from typing import Optional, Tuple
try:
    import noisereduce as nr
except ImportError:
    print("Warning: noisereduce not installed. Using fallback denoising.")
    nr = None


class RNNoiseDenoiser:
    """
    RNNoise-based denoiser wrapper
    Uses noisereduce library which implements RNNoise-like functionality
    """
    
    def __init__(self, sample_rate: int = 16000, verbose: bool = False):
        self.sample_rate = sample_rate
        self.verbose = verbose
    
    def denoise(self, audio: np.ndarray, stationary: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Apply RNNoise denoising
        Returns:
            denoised_audio: Denoised audio array
            info: Dictionary with denoising information (SNR, method used, etc.)
        """
        info = {
            'method': 'none',
            'snr_estimated': None,
            'denoising_applied': False
        }
        
        if nr is None:
            # Fallback: simple spectral subtraction
            if self.verbose:
                print("  [Denoising] Using spectral subtraction (noisereduce not available)")
            info['method'] = 'spectral_subtraction'
            denoised = self._spectral_subtraction(audio)
            info['denoising_applied'] = True
            return denoised, info
        
        try:
            # Use noisereduce library (implements RNNoise-like algorithm)
            if self.verbose:
                method_str = "stationary" if stationary else "non-stationary"
                print(f"  [Denoising] Applying RNNoise ({method_str})...")
            
            denoised = nr.reduce_noise(
                y=audio,
                sr=self.sample_rate,
                stationary=stationary,
                prop_decrease=0.8
            )
            info['method'] = 'rnnoise'
            info['denoising_applied'] = True
            return denoised, info
        except Exception as e:
            if self.verbose:
                print(f"  [Denoising] RNNoise failed: {e}. Using fallback.")
            info['method'] = 'spectral_subtraction_fallback'
            denoised = self._spectral_subtraction(audio)
            info['denoising_applied'] = True
            return denoised, info
    
    def _spectral_subtraction(self, audio: np.ndarray, alpha: float = 2.0) -> np.ndarray:
        """Simple spectral subtraction as fallback"""
        # Compute STFT
        stft = librosa.stft(audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        # Estimate noise from first few frames
        noise_estimate = np.mean(magnitude[:, :10], axis=1, keepdims=True)
        
        # Spectral subtraction
        enhanced_magnitude = magnitude - alpha * noise_estimate
        enhanced_magnitude = np.maximum(enhanced_magnitude, 0.1 * magnitude)
        
        # Reconstruct signal
        enhanced_stft = enhanced_magnitude * np.exp(1j * phase)
        enhanced_audio = librosa.istft(enhanced_stft, hop_length=512)
        
        return enhanced_audio


class SNRAdaptiveFilter(nn.Module):
    """
    SNR-adaptive filtering for noise robustness
    """
    
    def __init__(self, sample_rate: int = 16000, verbose: bool = False):
        super().__init__()
        self.sample_rate = sample_rate
        self.verbose = verbose
    
    def estimate_snr(self, audio: np.ndarray) -> float:
        """Estimate SNR of audio signal"""
        # Simple energy-based SNR estimation
        # Assume first 10% is noise/silence
        noise_energy = np.mean(audio[:len(audio)//10] ** 2)
        signal_energy = np.mean(audio ** 2)
        
        if noise_energy == 0:
            return 30.0  # Assume high SNR
        
        snr_db = 10 * np.log10(signal_energy / noise_energy)
        return snr_db
    
    def adaptive_filter(self, audio: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Apply SNR-adaptive filtering
        Returns:
            filtered_audio: Filtered audio array
            info: Dictionary with filtering information
        """
        snr = self.estimate_snr(audio)
        info = {
            'snr_estimated': snr,
            'denoising_applied': False,
            'strategy': 'none'
        }
        
        # Apply different strategies based on SNR
        if snr < 0:  # Very noisy
            # Aggressive denoising
            if self.verbose:
                print(f"  [SNR Filter] Very noisy signal (SNR: {snr:.1f} dB). Applying aggressive denoising...")
            denoiser = RNNoiseDenoiser(self.sample_rate, verbose=self.verbose)
            audio, denoise_info = denoiser.denoise(audio, stationary=True)
            info.update(denoise_info)
            info['strategy'] = 'aggressive'
            info['denoising_applied'] = True
        elif snr < 10:  # Noisy
            # Moderate denoising
            if self.verbose:
                print(f"  [SNR Filter] Noisy signal (SNR: {snr:.1f} dB). Applying moderate denoising...")
            denoiser = RNNoiseDenoiser(self.sample_rate, verbose=self.verbose)
            audio, denoise_info = denoiser.denoise(audio, stationary=False)
            info.update(denoise_info)
            info['strategy'] = 'moderate'
            info['denoising_applied'] = True
        else:  # Clean signal
            if self.verbose:
                print(f"  [SNR Filter] Clean signal (SNR: {snr:.1f} dB). No denoising needed.")
            info['strategy'] = 'none'
        
        return audio, info
    
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """PyTorch forward pass"""
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Process each sample in batch
        if len(audio_np.shape) == 1:
            filtered, _ = self.adaptive_filter(audio_np)
            return torch.FloatTensor(filtered)
        else:
            filtered_batch = []
            for sample in audio_np:
                filtered, _ = self.adaptive_filter(sample)
                filtered_batch.append(filtered)
            return torch.FloatTensor(np.array(filtered_batch))


class NoiseGenerator:
    """Generate various noise types for augmentation"""
    
    @staticmethod
    def white_noise(length: int, scale: float = 0.1) -> np.ndarray:
        """Generate white noise"""
        return np.random.normal(0, scale, length)
    
    @staticmethod
    def pink_noise(length: int, scale: float = 0.1) -> np.ndarray:
        """Generate pink noise (1/f noise)"""
        # Simplified pink noise generation
        white = np.random.normal(0, 1, length)
        # Apply 1/f filter approximation
        fft = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(length)
        fft[1:] /= np.sqrt(freqs[1:])
        pink = np.fft.irfft(fft, length)
        return pink * scale / np.std(pink)
    
    @staticmethod
    def brown_noise(length: int, scale: float = 0.1) -> np.ndarray:
        """Generate brown noise (1/f^2 noise)"""
        white = np.random.normal(0, 1, length)
        brown = np.cumsum(white)
        return brown * scale / np.std(brown)
    
    @staticmethod
    def babble_noise(length: int, n_sources: int = 5, scale: float = 0.1) -> np.ndarray:
        """Generate babble noise (multiple speech-like sources)"""
        noise = np.zeros(length)
        for _ in range(n_sources):
            # Generate random frequency components
            freq = np.random.uniform(100, 3000)
            phase = np.random.uniform(0, 2 * np.pi)
            t = np.linspace(0, length / 16000, length)
            noise += np.sin(2 * np.pi * freq * t + phase)
        return noise * scale / np.std(noise)

