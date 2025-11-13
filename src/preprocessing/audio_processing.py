"""
Audio processing utilities for SER
"""
import numpy as np
import librosa
import torch
from typing import Tuple, Optional


class AudioProcessor:
    """Process audio for SER model input"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int = 2048,
        fmin: int = 0,
        fmax: Optional[int] = None
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.fmin = fmin
        self.fmax = fmax or sample_rate // 2
        
    def load_audio(self, file_path: str, duration: Optional[float] = None) -> np.ndarray:
        """Load audio file"""
        audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=duration)
        return audio
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract Mel spectrogram from audio"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax
        )
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return mfcc
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1]"""
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        return audio
    
    def pad_or_truncate(self, audio: np.ndarray, target_length: int) -> np.ndarray:
        """Pad or truncate audio to target length"""
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            padding = target_length - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        return audio
    
    def add_noise(self, audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
        """Add noise to audio at specified SNR level"""
        # Calculate signal and noise power
        signal_power = np.mean(audio ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return audio
        
        # Calculate required noise power for target SNR
        target_noise_power = signal_power / (10 ** (snr_db / 10))
        noise_scale = np.sqrt(target_noise_power / noise_power)
        
        # Ensure noise is same length as audio
        if len(noise) < len(audio):
            noise = np.tile(noise, (len(audio) // len(noise) + 1))[:len(audio)]
        elif len(noise) > len(audio):
            noise = noise[:len(audio)]
        
        noisy_audio = audio + noise_scale * noise
        return noisy_audio
    
    def process_for_model(
        self,
        audio: np.ndarray,
        max_length: Optional[int] = None
    ) -> torch.Tensor:
        """Process audio for model input"""
        # Normalize
        audio = self.normalize_audio(audio)
        
        # Pad or truncate if needed
        if max_length:
            audio = self.pad_or_truncate(audio, max_length)
        
        # Extract mel spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Convert to tensor and add channel dimension
        mel_spec_tensor = torch.FloatTensor(mel_spec).unsqueeze(0)
        
        return mel_spec_tensor

