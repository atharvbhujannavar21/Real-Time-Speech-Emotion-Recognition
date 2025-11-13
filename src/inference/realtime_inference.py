"""
Real-time inference for SER
"""
import torch
import numpy as np
import librosa
from typing import Optional, Dict, List
import time
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models import SERModel, SERModelConfig
from src.preprocessing.audio_processing import AudioProcessor
from src.preprocessing.denoising import RNNoiseDenoiser, SNRAdaptiveFilter


class RealtimeSER:
    """Real-time Speech Emotion Recognition"""
    
    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        sample_rate: int = 16000,
        chunk_duration: float = 2.0,  # seconds
        use_denoising: bool = True,
        emotion_labels: Optional[List[str]] = None,
        verbose_denoising: bool = False
    ):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.use_denoising = use_denoising
        self.verbose_denoising = verbose_denoising
        self.emotion_labels = emotion_labels or [
            'neutral', 'calm', 'happy', 'sad',
            'angry', 'fearful', 'disgust', 'surprised'
        ]
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        print(f"Loading model from {model_path}...")
        
        # Handle import path changes for saved checkpoints
        import sys
        import types
        
        # Create a mock module for the old path if needed
        if 'models' not in sys.modules:
            models_module = types.ModuleType('models')
            models_ser_model = types.ModuleType('models.ser_model')
            models_ser_model.SERModelConfig = SERModelConfig
            models_ser_model.SERModel = SERModel
            models_module.ser_model = models_ser_model
            sys.modules['models'] = models_module
            sys.modules['models.ser_model'] = models_ser_model
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except (ModuleNotFoundError, AttributeError) as e:
            print(f"Warning: Import path issue detected. Attempting to fix...")
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', None)
        if config is None or not isinstance(config, SERModelConfig):
            print("Warning: Config not found in checkpoint, creating new config...")
            config = SERModelConfig(num_classes=len(self.emotion_labels))
        
        self.model = SERModel(config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Audio processing
        self.audio_processor = AudioProcessor(sample_rate=sample_rate)
        
        # Denoising
        if use_denoising:
            self.denoiser = RNNoiseDenoiser(sample_rate=sample_rate, verbose=verbose_denoising)
            self.snr_filter = SNRAdaptiveFilter(sample_rate=sample_rate, verbose=verbose_denoising)
            if verbose_denoising:
                print("  [Info] Denoising enabled")
        else:
            if verbose_denoising:
                print("  [Info] Denoising disabled")
        
        print(f"Model loaded on {self.device}")
    
    def process_audio_chunk(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Process audio chunk and return emotion predictions
        Args:
            audio: Audio array (1D numpy array) - can be any length
        Returns:
            Dictionary with emotion probabilities
        """
        # Normalize audio first
        audio = self.audio_processor.normalize_audio(audio)
        
        # Denoise if enabled
        denoising_info = {}
        if self.use_denoising:
            # Apply SNR-adaptive filtering (which includes denoising if needed)
            audio, denoising_info = self.snr_filter.adaptive_filter(audio)
        
        # Extract features (handles any length audio)
        mel_spec = self.audio_processor.extract_mel_spectrogram(audio)
        mel_spec_tensor = torch.FloatTensor(mel_spec).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(mel_spec_tensor)
            probs = torch.softmax(logits, dim=1)
        
        # Convert to dictionary
        probs_np = probs[0].cpu().numpy()
        predictions = {
            label: float(prob)
            for label, prob in zip(self.emotion_labels, probs_np)
        }
        
        # Store denoising info for potential access
        self.last_denoising_info = denoising_info
        
        return predictions
    
    def predict_from_file(self, file_path: str) -> Dict[str, float]:
        """Predict emotion from audio file"""
        audio = self.audio_processor.load_audio(file_path)
        return self.process_audio_chunk(audio)
    
    def get_top_emotion(self, predictions: Dict[str, float]) -> tuple:
        """Get top predicted emotion"""
        sorted_emotions = sorted(
            predictions.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_emotions[0]


def predict_emotion(
    model_path: str,
    audio_path: str,
    device: Optional[str] = None,
    use_denoising: bool = True,
    verbose_denoising: bool = False
) -> Dict[str, float]:
    """
    Simple function to predict emotion from audio file
    Args:
        model_path: Path to trained model
        audio_path: Path to audio file
        device: Device to use ('cuda' or 'cpu')
        use_denoising: Whether to use denoising
        verbose_denoising: Whether to print denoising information
    Returns:
        Emotion predictions dictionary
    """
    ser = RealtimeSER(
        model_path=model_path,
        device=device,
        use_denoising=use_denoising,
        verbose_denoising=verbose_denoising
    )
    return ser.predict_from_file(audio_path)

